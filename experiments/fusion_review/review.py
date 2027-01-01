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
import socket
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
# Exact model capabilities are documented by OpenRouter and model vendors.
# Disabled reasoning for DeepSeek/Qwen; GLM Flash's minimum effort is low.
# Effort is NOT a hard reasoning-token quota; endpoints may map it differently.
REASONING = {MODELS["deepseek"]: {"effort":"none"}, MODELS["qwen"]: {"effort":"none"},
             MODELS["glm"]: {"effort":"low"}}
DEADLINES = {MODELS["deepseek"]: 300, MODELS["qwen"]: 300, MODELS["glm"]: 360}
CLI_GRACE = 25
KEY_CAP = 0.05
MAX_OUTPUT = 20480
MAX_BODY = 128000
MAX_STREAM = 8 * 1024 * 1024
MAX_LINE = 128000
# Model-specific ceilings in USD / million tokens, based on the public
# OpenRouter strict-ZDR endpoint catalogue (2027-01-02 CET). These are
# enforced upstream selection ceilings, not optimistic average prices.
MAX_PRICE = {
    MODELS["deepseek"]: {"prompt": 0.11, "completion": 0.25, "request": 0},
    MODELS["qwen"]: {"prompt": 0.06, "completion": 0.25, "request": 0},
    MODELS["glm"]: {"prompt": 0.10, "completion": 0.35, "request": 0},
}
BUDGET = 0.015

def routing_for(model):
    require(model in MODELS.values(), "unknown model")
    return {"data_collection": "deny", "zdr": True, "allow_fallbacks": False,
            "require_parameters": True, "max_price": dict(MAX_PRICE[model])}

def estimated_model(model, prompt):
    # Conservative UTF-8 byte upper estimate plus framing margin.
    require(model in MODELS.values(), "unknown model")
    size = len(prompt.encode("utf-8"))
    require(0 < size <= MAX_PROMPT, "prompt out of bounds")
    price = MAX_PRICE[model]
    return ((size + 1024) * price["prompt"] + MAX_OUTPUT * price["completion"]) / 1e6

def estimated_total(prompt):
    return sum(estimated_model(model, prompt) for model in MODELS.values())

ESTIMATE = max(estimated_model(model, "x" * MAX_PROMPT) for model in MODELS.values())
assert ESTIMATE < BUDGET and estimated_total("x" * MAX_PROMPT) < KEY_CAP

class ReviewFailure(ValueError):
    """Fixed diagnostic codes; never copy exception/provider strings."""
    def __init__(self,code):
        super().__init__(code);self.code=code

def failure_code(exc):
    if type(exc) is ReviewFailure:return exc.code
    if isinstance(exc,(TimeoutError,subprocess.TimeoutExpired)):return "timeout"
    if isinstance(exc,urllib.error.URLError):
        return "timeout" if isinstance(exc.reason,TimeoutError) else "transport"
    if isinstance(exc,(BrokenPipeError,ConnectionError,OSError)):return "transport"
    return "validation" if isinstance(exc,(ValueError,TypeError,KeyError)) else "internal"

def incomplete_code(stats):
    if stats.get("finish_reason")=="length":
        return "reasoning_only_length" if not stats.get("answer_bytes") else "answer_length"
    if "cost_usd" not in stats:return "missing_usage"
    if not stats.get("done"):return "missing_done"
    if not stats.get("answer_bytes"):return "empty_answer"
    return "incomplete_finish"

def bounded_json(data, limit=MAX_BODY):
    require(len(data) <= limit, "oversize JSON")
    return json.loads(data)

def validate_key(info,prompt="x"*MAX_PROMPT):
    finite = lambda x: type(x) in (float, int) and math.isfinite(x)
    lim, left = info.get("limit"), info.get("limit_remaining")
    require(finite(lim) and finite(left) and estimated_total(prompt) <= left <= lim <= KEY_CAP,
            "key budget missing, excessive, or insufficient")
    require(info.get("limit_reset") in (None, "") and info.get("include_byok_in_limit") is True,
            "key reset or BYOK excluded from budget")
    return {"limit_usd":lim,"remaining_usd":left,"reserved_estimate_usd":estimated_total(prompt),
            "model_reserves_usd":{name:estimated_model(model,prompt) for name,model in MODELS.items()}}

def payload_for(model, prompt):
    require(model in MODELS.values(), "unknown model")
    require(0 < len(prompt.encode("utf-8")) <= MAX_PROMPT, "prompt out of bounds")
    # Forward only the exact frozen public prompt, not CLI system/client metadata.
    payload = {"model": model, "messages": [{"role":"user", "content":prompt}],
            "max_tokens": MAX_OUTPUT, "stream": True,
            "provider": routing_for(model), "stream_options": {"include_usage": True}}
    payload["reasoning"] = REASONING[model]
    return payload

def validate_request(body, model, prompt):
    require(isinstance(body, dict) and body.get("model") == model and body.get("stream") is True,
            "wrong model or non-streaming request")
    require(type(body.get("max_tokens")) is int and body["max_tokens"] == MAX_OUTPUT,
            "wrong token bound")
    require(body.get("provider") == routing_for(model) and not body.get("tools") and not body.get("functions"),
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
    if not isinstance(event,dict) or "error" in event:raise ReviewFailure("upstream_error_event")
    for choice in event.get("choices", []):
        delta = choice.get("delta") or {}
        require(not delta.get("tool_calls") and not delta.get("function_call"), "unexpected upstream tools")
        content = delta.get("content")
        if isinstance(content,str):
            stats["answer_bytes"]=stats.get("answer_bytes",0)+len(content.encode("utf-8"))
        if text_parts is not None and isinstance(content, str):
            # Keep only answer text, never reasoning or raw upstream payload.
            used = sum(len(x.encode("utf-8")) for x in text_parts)
            if used < 16000:
                text_parts.append(content.encode("utf-8")[:16000-used].decode("utf-8", errors="ignore"))
        reason = choice.get("finish_reason")
        if reason is not None:
            if reason not in ("stop","length"):raise ReviewFailure("invalid_finish_reason")
            stats["finish_reason"] = reason
    usage = event.get("usage")
    if usage is not None:
        require(isinstance(usage, dict), "invalid usage")
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = usage.get(field)
            require(type(value) is int and 0 <= value <= MAX_PROMPT + MAX_OUTPUT + 1024, "usage count invalid")
            stats[field] = value
        require(stats["prompt_tokens"] <= stats.get("max_prompt_tokens",MAX_PROMPT+1024) and stats["completion_tokens"] <= MAX_OUTPUT,
                "token bound exceeded")
        cost = usage.get("cost")
        if not (type(cost) in (int,float) and math.isfinite(cost) and 0<=cost<=stats.get("budget_estimate_usd",BUDGET)):
            if type(cost) in (int,float) and math.isfinite(cost) and cost>=0:
                stats["reported_invalid_cost_usd"]=cost # evidence only; never qualifies as valid usage
            raise ReviewFailure("invalid_usage_cost")
        stats["cost_usd"] = cost
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
            require(0 <= details["reasoning_tokens"] <= MAX_OUTPUT, "invalid reasoning count")
            stats["reasoning_tokens"] = details["reasoning_tokens"]

def complete(stats):
    return stats.get("finish_reason") == "stop" and "cost_usd" in stats and stats.get("done") is True and stats.get("answer_bytes",0)>0

class Upstream:
    def __init__(self, key):
        self.key = key
        self.opener = urllib.request.build_opener(NoRedirect)

    def request(self, path, payload=None,timeout=30):
        require(path in ("/key", "/chat/completions"), "unexpected upstream path")
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request("https://openrouter.ai/api/v1" + path, data=data,
                    headers={"Authorization":"Bearer " + self.key, "Content-Type":"application/json",
                             "Accept":"text/event-stream" if data else "application/json"})
        return self.opener.open(request, timeout=timeout)

    def check(self,prompt):
        with self.request("/key") as response:
            return validate_key(bounded_json(response.read(8193), 8192)["data"],prompt)

    def lines(self, payload, stats=None):
        deadline=time.monotonic()+DEADLINES[payload["model"]]
        with self.request("/chat/completions", payload,timeout=DEADLINES[payload["model"]]) as response:
            if stats is not None:
                stats.update(http_status=response.status, stage="upstream_stream")
            require(response.status == 200 and response.headers.get_content_type() == "text/event-stream",
                    "unexpected upstream response")
            # Closing the underlying socket at an absolute deadline interrupts
            # even a slow-trickle read that never hits urllib's inactivity timeout.
            sock=response.fp.raw._sock
            deadline_fired=threading.Event()
            def stop_socket():
                deadline_fired.set()
                try:sock.shutdown(socket.SHUT_RDWR)
                except OSError:pass
            timer=threading.Timer(max(0,deadline-time.monotonic()),stop_socket)
            timer.daemon=True;timer.start()
            try:
                while True:
                    remaining=deadline-time.monotonic()
                    if remaining<=0:raise ReviewFailure("timeout")
                    try:
                        sock.settimeout(remaining)
                        line=response.readline(MAX_LINE + 1)
                    except OSError:
                        # TLS shutdown can surface as BrokenPipeError or another
                        # OSError instead of socket.timeout. Preserve real earlier
                        # transport failures, but identify our deadline closure.
                        if deadline_fired.is_set() or time.monotonic()>=deadline:
                            raise ReviewFailure("timeout") from None
                        raise
                    if time.monotonic()>=deadline:raise ReviewFailure("timeout")
                    if not line:return
                    if len(line)>MAX_LINE:raise ReviewFailure("oversize_sse_line")
                    yield line
            finally:
                timer.cancel()

class MockUpstream:
    def __init__(self, finish_reason='stop',fixture='normal'):
        self.finish_reason = finish_reason
        self.fixture=fixture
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
        if self.fixture=="reasoning":
            yield frame([{"index":0,"delta":{"role":"assistant","reasoning":"MOCK_PRIVATE_REASONING"},"finish_reason":None}])
            yield frame([{"index":0,"delta":{},"finish_reason":"length"}])
            yield frame([], {"prompt_tokens":10,"completion_tokens":MAX_OUTPUT,"total_tokens":MAX_OUTPUT+10,"cost":0.001,
                             "completion_tokens_details":{"reasoning_tokens":MAX_OUTPUT}})
            yield b"data: [DONE]\n\n"
            return
        yield frame([{"index":0,"delta":{"role":"assistant","content":"MOCK_REVIEW_OK"},"finish_reason":None}])
        if self.fixture=="timeout":
            raise TimeoutError("sensitive mock")
        yield frame([{"index":0,"delta":{},"finish_reason":self.finish_reason}])
        yield frame([], {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14, "cost":0})
        yield b"data: [DONE]\n\n"

class Guard:
    def __init__(self, model, prompt, upstream):
        self.model, self.prompt, self.upstream = model, prompt, upstream
        self.used = False
        self.text_parts = []
        self.lock = threading.Lock()
        self.finished=threading.Event()
        self.stats = {"model":model, "forwarded":False, "stage":"cli_start", "reasoning":REASONING.get(model), "budget_estimate_usd":estimated_model(model,prompt),"max_price_usd_per_million":dict(MAX_PRICE[model]),"max_prompt_tokens":len(prompt.encode("utf-8"))+1024,
                      "engineering_limit_usd":BUDGET, "max_output_tokens":MAX_OUTPUT,"deadline_s":DEADLINES[model],"answer_reserve_target_tokens":4096,"answer_bytes":0,"request_count":0}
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
                    guard.stats["request_count"]=1
                started = False
                start = time.monotonic()
                try:
                    total = 0
                    guard.stats["stage"] = "upstream_connect"
                    for line in guard.upstream.lines(payload_for(guard.model, guard.prompt), guard.stats):
                        total += len(line)
                        if time.monotonic()-start>DEADLINES[guard.model]:raise ReviewFailure("timeout")
                        if total>MAX_STREAM:raise ReviewFailure("stream_size")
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
                    if not complete(guard.stats):raise ReviewFailure(incomplete_code(guard.stats))
                except urllib.error.HTTPError as error:
                    guard.stats.update(http_status=error.code, upstream_failed=True,failure_code="http_error")
                    if not started:
                        self.reject(502)
                    self.close_connection = True
                except Exception as error:
                    guard.stats.update(upstream_failed=True,failure_code=failure_code(error))
                    if not started:
                        self.reject(502)
                    self.close_connection = True
                finally:
                    guard.stats["elapsed_s"] = round(time.monotonic() - start, 3)
                    guard.finished.set()
        return Handler

def config(model, port):
    return {"$schema":"https://opencode.ai/config.json", "model":"openrouter/" + model,
            "share":"disabled", "update":"disable", "warming":False,
            "compaction":{"auto":False},
            "agents":{"title":{"disabled":True},"summary":{"disabled":True},"plan":{"steps":1}},
            "providers":{"openrouter":{"settings":{"timeout":(DEADLINES[model]+10)*1000,"baseURL":f"http://127.0.0.1:{port}/api/v1"},
              "body":{"provider":routing_for(model),"max_tokens":MAX_OUTPUT},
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

def run(binary, name, prompt, out, mock, key="", mock_length=False,fixture="normal"):
    model = MODELS[name]
    require(mock or bool(key), "protected key unavailable")
    upstream = MockUpstream("length" if mock_length else "stop",fixture) if mock else Upstream(key)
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
                              timeout=DEADLINES[model]+CLI_GRACE, check=False)
                if guard.used:guard.finished.wait(2)
                if complete(guard.stats) and not guard.stats.get("upstream_failed"):
                    guard.stats["stage"] = "cli_validate"
                if not (result.returncode == 0 and guard.used and guard.finished.is_set() and complete(guard.stats)
                        and not guard.stats.get("upstream_failed")):
                    raise ReviewFailure(guard.stats.get("failure_code") or ("timeout" if guard.used and not guard.finished.is_set() else "cli_incomplete"))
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
        receipt["failure_code"]=guard.stats.get("failure_code") or failure_code(exc)
        if guard.used and not guard.finished.is_set():
            guard.stats["upstream_failed"]=True
            receipt["failure_code"]="timeout"
        partial = sanitize("".join(guard.text_parts)).strip()
        if partial:
            (out/"review.partial.txt").write_text(partial, encoding="utf-8")
            receipt["status"] = "partial"
        raise
    finally:
        # Freeze the receipt: a blocked daemon HTTP handler must not alter persisted evidence.
        receipt["stats"]=dict(guard.stats)
        (out/"receipt.json").write_text(json.dumps(receipt,sort_keys=True,indent=2),encoding="utf-8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--mock",action="store_true")
    parser.add_argument("--mock-length",action="store_true")
    parser.add_argument("--mock-fixture",choices=("normal","reasoning","timeout","insufficient"),default="normal")
    args = parser.parse_args()
    try:
        require((not args.mock_length and args.mock_fixture=="normal") or args.mock, "length fixture only available in mock mode")
        require(args.prompt.stat().st_size <= MAX_PROMPT,"prompt size")
        prompt = args.prompt.read_text(encoding="utf-8")
        key = os.environ.pop("OPENROUTER_FUSION_API_KEY", "")
        args.out.mkdir(parents=True, exist_ok=False)
        require(args.mock or bool(key), "protected key unavailable")
        # Reserve all three independent engineering allocations before any call.
        try:
            reservation=(validate_key({"limit":KEY_CAP,"limit_remaining":.001 if args.mock_fixture=="insufficient" else .0420696135,
                                       "limit_reset":None,"include_byok_in_limit":True},prompt)
                         if args.mock else Upstream(key).check(prompt))
            (args.out/"preflight.json").write_text(json.dumps({"status":"ready",**reservation}),encoding="utf-8")
        except Exception as error:
            receipt = {"status":"failed", "stage":"key_check", "failure_type":type(error).__name__,
                       "failure_code":"http_error" if isinstance(error,urllib.error.HTTPError) else failure_code(error)}
            if isinstance(error, urllib.error.HTTPError):
                receipt["http_status"] = error.code
            (args.out/"preflight.json").write_text(json.dumps(receipt), encoding="utf-8")
            raise
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(run, args.binary, name, prompt, args.out/name, args.mock, key, args.mock_length,args.mock_fixture):name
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
