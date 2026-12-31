"""Constrained one-completion OpenCode review. No target checkout or actions."""
import argparse
import concurrent.futures
import hashlib
import http.server
import json
import math
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from prepare import MAX_PROMPT, NoRedirect, require

MODELS = {
    "deepseek": "deepseek/deepseek-v4.1-flash-1214",
    "qwen": "qwen/qwen4-35b-a3b",
    "glm": "z-ai/glm-5.3-flash",
}
REASONING = {MODELS["deepseek"]: {"effort":"medium"}, MODELS["qwen"]: {"effort":"low"}}
MAX_OUTPUT = 8192
MAX_BODY = 128000
MAX_STREAM = 2 * 1024 * 1024
MAX_LINE = 128000
MAX_PRICE = {"prompt": 0.15, "completion": 0.60, "request": 0}
ROUTING = {"data_collection": "deny", "zdr": True, "allow_fallbacks": False,
           "require_parameters": True, "max_price": MAX_PRICE}
BUDGET = 0.015
# Conservative text-byte estimate + 1024-token framing margin. The service's
# tokenization/pricing and existing key limit remain the actual external controls.
ESTIMATE = ((MAX_PROMPT + 1024) * MAX_PRICE["prompt"] + MAX_OUTPUT * MAX_PRICE["completion"]) / 1e6
assert ESTIMATE < BUDGET and 3 * BUDGET < 0.05

def bounded_json(data, limit=MAX_BODY):
    require(len(data) <= limit, "oversize JSON")
    return json.loads(data)

def validate_key(info):
    finite = lambda x: type(x) in (float, int) and math.isfinite(x)
    lim, left = info.get("limit"), info.get("limit_remaining")
    require(finite(lim) and finite(left) and 0.05 <= left <= lim <= 0.50,
            "key budget missing, excessive, or insufficient")
    require(info.get("limit_reset") in (None, "") and info.get("include_byok_in_limit") is True,
            "key reset or BYOK excluded from budget")

def payload_for(model, prompt):
    require(model in MODELS.values(), "unknown model")
    require(0 < len(prompt.encode("utf-8")) <= MAX_PROMPT, "prompt out of bounds")
    # Forward only the exact frozen public prompt, not CLI system/client metadata.
    payload = {"model": model, "messages": [{"role":"user", "content":prompt}],
            "max_tokens": MAX_OUTPUT, "stream": True,
            "provider": ROUTING, "stream_options": {"include_usage": True}}
    if model in REASONING:
        payload["reasoning"] = REASONING[model]
    return payload

def validate_request(body, model, prompt):
    require(isinstance(body, dict) and body.get("model") == model and body.get("stream") is True,
            "wrong model or non-streaming request")
    require(type(body.get("max_tokens")) is int and body["max_tokens"] == MAX_OUTPUT,
            "wrong token bound")
    require(body.get("provider") == ROUTING and not body.get("tools") and not body.get("functions"),
            "routing changed or tools requested")
    messages = body.get("messages")
    require(isinstance(messages, list), "messages missing")
    def message_text(content):
        if isinstance(content, str):
            return content
        if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text"
                                                  and isinstance(p.get("text"), str) for p in content):
            return "".join(p["text"] for p in content)
        return None
    require(any(isinstance(m, dict) and m.get("role") == "user" and message_text(m.get("content")) == prompt
                for m in messages), "frozen prompt mismatch")

def parse_sse(line, stats, text_parts=None):
    if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
        return
    event = bounded_json(line[5:], MAX_LINE)
    require(isinstance(event, dict) and "error" not in event, "upstream error event")
    for choice in event.get("choices", []):
        delta = choice.get("delta") or {}
        require(not delta.get("tool_calls") and not delta.get("function_call"), "unexpected upstream tools")
        content = delta.get("content")
        if text_parts is not None and isinstance(content, str):
            # Keep only answer text, never reasoning or raw upstream payload.
            used = sum(len(x.encode("utf-8")) for x in text_parts)
            if used < 16000:
                text_parts.append(content.encode("utf-8")[:16000-used].decode("utf-8", errors="ignore"))
        reason = choice.get("finish_reason")
        if reason is not None:
            require(reason in ("stop", "length"), "invalid finish reason")
            stats["finish_reason"] = reason
    usage = event.get("usage")
    if usage is not None:
        require(isinstance(usage, dict), "invalid usage")
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = usage.get(field)
            require(type(value) is int and 0 <= value <= MAX_PROMPT + MAX_OUTPUT + 1024, "usage count invalid")
            stats[field] = value
        require(stats["prompt_tokens"] <= MAX_PROMPT + 1024 and stats["completion_tokens"] <= MAX_OUTPUT,
                "token bound exceeded")
        cost = usage.get("cost")
        require(type(cost) in (int, float) and math.isfinite(cost) and 0 <= cost <= BUDGET,
                "cost missing or outside engineering bound")
        stats["cost_usd"] = cost
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
            require(0 <= details["reasoning_tokens"] <= MAX_OUTPUT, "invalid reasoning count")
            stats["reasoning_tokens"] = details["reasoning_tokens"]

def complete(stats):
    return stats.get("finish_reason") == "stop" and "cost_usd" in stats and stats.get("done") is True

class Upstream:
    def __init__(self, key):
        self.key = key
        self.opener = urllib.request.build_opener(NoRedirect)

    def request(self, path, payload=None):
        require(path in ("/key", "/chat/completions"), "unexpected upstream path")
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request("https://openrouter.ai/api/v1" + path, data=data,
                    headers={"Authorization":"Bearer " + self.key, "Content-Type":"application/json",
                             "Accept":"text/event-stream" if data else "application/json"})
        return self.opener.open(request, timeout=100)

    def check(self):
        with self.request("/key") as response:
            validate_key(bounded_json(response.read(8193), 8192)["data"])

    def lines(self, payload, stats=None):
        with self.request("/chat/completions", payload) as response:
            if stats is not None:
                stats.update(http_status=response.status, stage="upstream_stream")
            require(response.status == 200 and response.headers.get_content_type() == "text/event-stream",
                    "unexpected upstream response")
            while True:
                line = response.readline(MAX_LINE + 1)
                if not line:
                    return
                require(len(line) <= MAX_LINE, "oversize SSE line")
                yield line

class MockUpstream:
    def __init__(self, finish_reason='stop'):
        self.finish_reason = finish_reason
    def check(self):
        pass
    def lines(self, payload, stats=None):
        if stats is not None:
            stats.update(http_status=200, stage="upstream_stream")
        require(payload == payload_for(payload["model"], payload["messages"][0]["content"]), "mock payload drift")
        def frame(choices, usage=None):
            content = {"id":"mock-completion", "object":"chat.completion.chunk", "created":1,
                       "model":payload["model"], "choices":choices}
            if usage is not None:
                content["usage"] = usage
            return ("data: " + json.dumps(content) + "\n\n").encode()
        yield frame([{"index":0,"delta":{"role":"assistant","content":"MOCK_REVIEW_OK"},"finish_reason":None}])
        yield frame([{"index":0,"delta":{},"finish_reason":self.finish_reason}])
        yield frame([], {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14, "cost":0})
        yield b"data: [DONE]\n\n"

class Guard:
    def __init__(self, model, prompt, upstream):
        self.model, self.prompt, self.upstream = model, prompt, upstream
        self.used = False
        self.text_parts = []
        self.lock = threading.Lock()
        self.stats = {"model":model, "forwarded":False, "stage":"cli_start", "reasoning":REASONING.get(model), "budget_estimate_usd":ESTIMATE,
                      "engineering_limit_usd":BUDGET, "max_output_tokens":MAX_OUTPUT}
        self.placeholder = "fusion-local-" + secrets.token_hex(16)

    def handler(self):
        guard = self
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def reject(self, code):
                self.send_response(code)
                self.send_header("Content-Type","application/json")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"local review guard refused request"}}')
            def do_GET(self):
                if self.path != "/api/v1/models":
                    return self.reject(404)
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.end_headers()
                self.wfile.write(b'{"data":[]}')
            def do_POST(self):
                if self.path != "/api/v1/chat/completions":
                    return self.reject(404)
                try:
                    require(self.headers.get("Authorization") == "Bearer " + guard.placeholder, "bad local auth")
                    length = int(self.headers["Content-Length"])
                    require(0 < length <= MAX_BODY, "body size")
                    validate_request(bounded_json(self.rfile.read(length)), guard.model, guard.prompt)
                except (KeyError, ValueError, TypeError, RecursionError, UnicodeError):
                    return self.reject(400)
                with guard.lock:
                    if guard.used:
                        return self.reject(403)
                    guard.used = True
                    guard.stats["forwarded"] = True
                started = False
                start = time.monotonic()
                try:
                    total = 0
                    guard.stats["stage"] = "upstream_connect"
                    for line in guard.upstream.lines(payload_for(guard.model, guard.prompt), guard.stats):
                        total += len(line)
                        require(total <= MAX_STREAM and time.monotonic() - start <= 100, "stream bound")
                        if line.strip() == b"data: [DONE]":
                            guard.stats["done"] = True
                        parse_sse(line, guard.stats, guard.text_parts)
                        if not started:
                            self.send_response(200)
                            self.send_header("Content-Type","text/event-stream")
                            self.end_headers()
                            started = True
                        self.wfile.write(line)
                        self.wfile.flush()
                    require(complete(guard.stats), "incomplete upstream usage or response")
                except urllib.error.HTTPError as error:
                    guard.stats.update(http_status=error.code, upstream_failed=True)
                    if not started:
                        self.reject(502)
                    self.close_connection = True
                except Exception:
                    guard.stats["upstream_failed"] = True
                    if not started:
                        self.reject(502)
                    self.close_connection = True
                finally:
                    guard.stats["elapsed_s"] = round(time.monotonic() - start, 3)
        return Handler

def config(model, port):
    return {"$schema":"https://opencode.ai/config.json", "model":"openrouter/" + model,
            "share":"disabled", "update":"disable", "warming":False,
            "compaction":{"auto":False},
            "agents":{"title":{"disabled":True},"summary":{"disabled":True},"plan":{"steps":1}},
            "providers":{"openrouter":{"settings":{"timeout":110000,"baseURL":f"http://127.0.0.1:{port}/api/v1"},
              "body":{"provider":ROUTING,"max_tokens":MAX_OUTPUT},
              "models":{model:{"name":model,"limit":{"context":131072,"output":MAX_OUTPUT}}}}},
            "permissions":[{"action":"*","resource":"*","effect":"deny"}]}

def sanitize(body):
    return re.sub(r"(sk-or-[A-Za-z0-9_-]+|gh[pousr]_[A-Za-z0-9_-]+)", "[redacted]", body)

def extract(events, mock):
    require(isinstance(events, list) and events, "no CLI events")
    require(all(isinstance(e, dict) and e.get("type") not in ("error","tool_use","tool_call") for e in events),
            "CLI error or attempted tools")
    done = [e for e in events if e.get("type") == "step_finish"]
    require(done and done[-1].get("part", {}).get("reason") == "stop", "CLI not complete")
    body = "".join(e.get("part", {}).get("text", "") for e in events if e.get("type") == "text").strip()
    require(0 < len(body.encode("utf-8")) <= 16000, "invalid output length")
    if mock:
        require(body == "MOCK_REVIEW_OK", "mock CLI output mismatch")
    # Artifact only: no workflow output, log command, automatic comment or agent trigger.
    return sanitize(body)

def run(binary, name, prompt, out, mock, key="", mock_length=False):
    model = MODELS[name]
    require(mock or bool(key), "protected key unavailable")
    upstream = MockUpstream("length" if mock_length else "stop") if mock else Upstream(key)
    guard = Guard(model, prompt, upstream)
    out.mkdir(parents=True, exist_ok=False)
    receipt = {"model":model, "mock":mock, "prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),
               "status":"failed", "stats":guard.stats}
    try:
        with tempfile.TemporaryDirectory(prefix="fusion-review-") as tmp:
            root = Path(tmp)
            home = root / "home"
            work = root / "work"
            home.mkdir()
            work.mkdir()
            env = {"PATH":os.environ["PATH"], "HOME":str(home), "OPENROUTER_API_KEY":guard.placeholder}
            for var, name_ in (("XDG_CONFIG_HOME","config"),("XDG_DATA_HOME","data"),("XDG_CACHE_HOME","cache"),("XDG_STATE_HOME","state")):
                env[var] = str(home / name_)
            server = http.server.ThreadingHTTPServer(("127.0.0.1",0), guard.handler())
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            (work / "opencode.json").write_text(json.dumps(config(model,server.server_port)))
            try:
                with (root/"events").open("wb") as stdout, (root/"stderr").open("wb") as stderr:
                    result = subprocess.run([str(binary.resolve()), "run", "--standalone", "--archived",
                              "--agent","plan","--title","Fusion read-only review","--model","openrouter/"+model,
                              "--format","json",prompt], cwd=work, env=env, stdout=stdout, stderr=stderr,
                              timeout=125, check=False)
                if complete(guard.stats) and not guard.stats.get("upstream_failed"):
                    guard.stats["stage"] = "cli_validate"
                require(result.returncode == 0 and guard.used and complete(guard.stats)
                        and not guard.stats.get("upstream_failed"), "CLI or upstream incomplete")
                require((root/"events").stat().st_size <= MAX_STREAM,"CLI events too large")
                events = [json.loads(line) for line in (root/"events").read_text().splitlines() if line.strip()]
                (out/"review.txt").write_text(extract(events,mock), encoding="utf-8")
                receipt["status"] = "complete"
                guard.stats["stage"] = "complete"
            finally:
                server.shutdown()
                server.server_close()
    except Exception as exc:
        receipt["failure_type"] = type(exc).__name__
        partial = sanitize("".join(guard.text_parts)).strip()
        if partial:
            (out/"review.partial.txt").write_text(partial, encoding="utf-8")
            receipt["status"] = "partial"
        raise
    finally:
        (out/"receipt.json").write_text(json.dumps(receipt,sort_keys=True,indent=2),encoding="utf-8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--mock",action="store_true")
    parser.add_argument("--mock-length",action="store_true")
    args = parser.parse_args()
    try:
        require(not args.mock_length or args.mock, "length fixture only available in mock mode")
        require(args.prompt.stat().st_size <= MAX_PROMPT,"prompt size")
        prompt = args.prompt.read_text(encoding="utf-8")
        key = os.environ.pop("OPENROUTER_FUSION_API_KEY", "")
        args.out.mkdir(parents=True, exist_ok=False)
        require(args.mock or bool(key), "protected key unavailable")
        # Reserve all three independent engineering allocations before any call.
        if not args.mock:
            try:
                Upstream(key).check()
            except Exception as error:
                receipt = {"status":"failed", "stage":"key_check", "failure_type":type(error).__name__}
                if isinstance(error, urllib.error.HTTPError):
                    receipt["http_status"] = error.code
                (args.out/"preflight.json").write_text(json.dumps(receipt), encoding="utf-8")
                raise
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(run, args.binary, name, prompt, args.out/name, args.mock, key, args.mock_length):name
                       for name in MODELS}
            failures = []
            for future, name in futures.items():
                try:
                    future.result()
                except Exception:
                    failures.append(name)
        require(not failures, "one or more independent reviews failed")
    except Exception as exc:
        print("Review failed safely (" + type(exc).__name__ + "); see receipt if available",file=sys.stderr)
        sys.exit(1)
