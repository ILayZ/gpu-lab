import copy
import http.server
import json
import threading
import ssl
import tempfile
import subprocess
import time
from pathlib import Path
import unittest
import urllib.error
import urllib.request
from unittest.mock import Mock, patch
import prepare as prep
from prepare import *
from review import *

BASE, HEAD = "a"*40, "b"*40
def meta(repo=REPO):
    def side(sha):
        return {"sha":sha, "repo":{"full_name":repo,"id":REPOSITORIES[repo],"private":False},"ref":"main"}
    return {"number":41, "state":"open", "base":side(BASE), "head":side(HEAD), "changed_files":1}
def files():
    return [{"filename":"experiments/qwen4/bench.py","status":"modified",
             "patch":"@@ -1 +1 @@\n-old\n+new", "additions":1,"deletions":1}]
PROMPT="test exact immutable public patch"
MODEL=MODELS["qwen"]
def request_body():
    return payload_for(MODEL,PROMPT)

class PrepTests(unittest.TestCase):
    def test_exact(self):
        p=make_prompt(meta(),files(),"41",BASE,HEAD)
        self.assertIn(BASE,p)
        self.assertIn(HEAD,p)
        self.assertIn(files()[0]["patch"],p)
    def test_binding(self):
        for key,val in (("state","closed"),("number",42),("changed_files",2)):
            m=meta();m[key]=val
            with self.subTest(key=key),self.assertRaises(ValueError):
                make_prompt(m,files(),"41",BASE,HEAD)
        for side in ("base","head"):
            for mutation in ("sha","repo","id","private"):
                m=meta()
                if mutation=="sha":m[side]["sha"]="c"*40
                elif mutation=="repo":m[side]["repo"]["full_name"]="other/repo"
                elif mutation=="id":m[side]["repo"]["id"]=1
                else:m[side]["repo"]["private"]=True
                with self.subTest(side=side,mutation=mutation),self.assertRaises(ValueError):
                    make_prompt(m,files(),"41",BASE,HEAD)
    def test_path_exclusions(self):
        for path in ("../secret.py","experiments/data/secret.py","experiments/.env.py","unknown.py","experiments/foo.bin","experiments/../a.py"):
            f=files();f[0]["filename"]=path
            with self.subTest(path=path),self.assertRaises(ValueError):
                make_prompt(meta(),f,"41",BASE,HEAD)
    def test_no_truncation_or_binary(self):
        for patch in (None,"@@ -1 +1 @@\n-old","binary"):
            f=files();f[0]["patch"]=patch
            with self.subTest(patch=patch),self.assertRaises(ValueError):
                make_prompt(meta(),f,"41",BASE,HEAD)
    def test_oversize_or_secret(self):
        for line in ("a"*MAX_PROMPT,"sk-or-v1-"+"1"*64):
            f=files();f[0]["patch"]="@@ -1 +1 @@\n-old\n+"+line
            with self.assertRaises(ValueError):
                make_prompt(meta(),f,"41",BASE,HEAD)

    def test_game_pilot_exact_binding_and_path_scope(self):
        f=files();f[0]["filename"]="bot/route.py"
        prompt=make_prompt(meta(GAME_PILOT),f,"41",BASE,HEAD,GAME_PILOT)
        self.assertIn("Exact ILayZ/game-pilot PR #41",prompt)
        self.assertIn("synthetic tests do not establish live success",prompt)
        for repo in (REPO,"ILayZ/veritaslab","ilayz/game-pilot","ILayZ/game-pilot/../gpu-lab"):
            with self.subTest(repo=repo),self.assertRaises(ValueError):
                make_prompt(meta(GAME_PILOT),f,"41",BASE,HEAD,repo)
        for path in ("gp42_polygon.py","bot/gp12_candidate.py","docs/GP42_POLYGON.md",
                     ".github/workflows/tests.yml","tests/test_route.py"):
            self.assertTrue(valid_path(path,GAME_PILOT),path)
        for path in ("route.json","docs/routes/route.md","tests/raw.json","bot/private/key.py",
                     "docs/recordings/a.md","bot/results/a.py","docs/session.txt","bot/frame.png",
                     "experiments/bench.py","docs/../bot/route.py","unknown.py"):
            self.assertFalse(valid_path(path,GAME_PILOT),path)
        self.assertFalse(valid_path("bot/route.py",REPO))

    def test_confirmation_identity_and_legacy(self):
        prefix=f"PR 41 base {BASE} head {HEAD} with 3 interns max $0.05"
        for repo in (REPO,GAME_PILOT):
            check_confirmation(repo,"41",BASE,HEAD,f"review {repo} {prefix}")
        check_confirmation(REPO,"41",BASE,HEAD,f"review {prefix}")
        for confirm in (f"review {prefix}",f"review {REPO} {prefix}",
                        f"review {GAME_PILOT.lower()} {prefix}",
                        f"review {GAME_PILOT} {prefix}".replace(BASE,"c"*40),
                        f"review {GAME_PILOT} {prefix}".replace("$0.05","$0.50")):
            with self.subTest(confirm=confirm),self.assertRaises(ValueError):
                check_confirmation(GAME_PILOT,"41",BASE,HEAD,confirm)

    def test_game_pilot_anonymous_public_fetch(self):
        opener=Mock()
        response=Mock()
        response.read.return_value=b'{}'
        opener.open.return_value.__enter__ = Mock(return_value=response)
        opener.open.return_value.__exit__ = Mock(return_value=False)
        with patch.object(prep.urllib.request,"build_opener",return_value=opener):
            prep.fetch(GAME_PILOT,"41","not-a-real-token",files=True)
            req=opener.open.call_args.args[0]
            self.assertEqual(req.full_url,"https://api.github.com/repos/ILayZ/game-pilot/pulls/41/files?per_page=100")
            self.assertFalse(req.has_header("Authorization"))
            prep.fetch(REPO,"41","not-a-real-token")
            req=opener.open.call_args.args[0]
            self.assertEqual(req.get_header("Authorization"),"Bearer not-a-real-token")
            with self.assertRaises(ValueError):
                prep.fetch("other/repo","41","not-a-real-token")
            with self.assertRaises(ValueError):
                prep.fetch(GAME_PILOT,"41/../42","not-a-real-token")
            self.assertEqual(opener.open.call_count,2)

    def test_prepare_game_pilot_moved_or_incomplete_fails_before_output(self):
        confirmation=f"review {GAME_PILOT} PR 41 base {BASE} head {HEAD} with 3 interns max $0.05"
        initial=meta(GAME_PILOT)
        f=files();f[0]["filename"]="bot/route.py"
        def execute(response, target, confirm=confirmation):
            with patch.object(prep,"fetch",side_effect=response) as get:
                prep.prepare(GAME_PILOT,"41",BASE,HEAD,target,"fake",confirm)
                return get
        output=Mock()
        get=execute([initial,f,copy.deepcopy(initial)],output)
        self.assertEqual([x.args[:2] for x in get.call_args_list],[(GAME_PILOT,"41")]*3)
        self.assertIn("Exact ILayZ/game-pilot PR #41",output.write_text.call_args.args[0])
        for bad in ("sha","repo","id","private","changed_files"):
            after=copy.deepcopy(initial)
            if bad=="changed_files":after["changed_files"]=2
            elif bad=="sha":after["head"]["sha"]="c"*40
            elif bad=="repo":after["head"]["repo"]["full_name"]=REPO
            elif bad=="id":after["head"]["repo"]["id"]=REPOSITORIES[REPO]
            else:after["head"]["repo"]["private"]=True
            target=Mock()
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                execute([initial,f,after],target)
            target.write_text.assert_not_called()
        target=Mock()
        invalid=copy.deepcopy(f);invalid[0]["patch"]="@@ -1 +1 @@\n-old"
        with self.assertRaises(ValueError):
            execute([initial,invalid],target)
        target.write_text.assert_not_called()
        target=Mock()
        with patch.object(prep,"fetch") as get:
            with self.assertRaises(ValueError):
                prep.prepare(GAME_PILOT,"41",BASE,HEAD,target,"fake","invalid")
            get.assert_not_called()
        target.write_text.assert_not_called()

    def test_qbt_explicit_partial_review_never_sends_other_files(self):
        m=meta(QBT);m["base"]["ref"]="develop";m["changed_files"]=2
        f=files();f[0]["filename"]="apps/agents/lab_rl_report.py"
        f.append({"filename":"data/private.json","status":"added","patch":"PRIVATE_FINANCIAL_DATA"})
        scope="apps/agents/lab_rl_report.py@2-2"
        p=make_prompt(m,f,"41",BASE,HEAD,QBT,scope)
        self.assertIn("PARTIAL review",p)
        self.assertIn("2: -old",p)
        self.assertIn("patch-line numbers, not source-file line numbers",p)
        self.assertNotIn("+new",p)
        self.assertNotIn("PRIVATE_FINANCIAL_DATA",p)
        self.assertIn("patch lines 2-2 of 3",p)
        for invalid in ("", "data/private.json@1-1", "apps/agents/lab_rl_report.py@4-5",
                        "apps/agents/lab_rl_report.py@3-2", "apps/agents/lab_rl_data.py@1-1",
                        scope+","+scope):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                make_prompt(m,f,"41",BASE,HEAD,QBT,invalid)
        for state,merged in (("open",False),("closed",True)):
            m.update(state=state,merged=merged,merge_commit_sha="c"*40)
            self.assertIn("PARTIAL",make_prompt(m,f,"41",BASE,HEAD,QBT,scope))
        m["merged"]=False
        with self.assertRaises(ValueError):
            make_prompt(m,f,"41",BASE,HEAD,QBT,scope)
        m["state"]="open";m["base"]["ref"]="main"
        with self.assertRaises(ValueError):
            make_prompt(m,f,"41",BASE,HEAD,QBT,scope)

    def test_qbt_requires_exact_scope_and_public_identity(self):
        scope="apps/agents/lab_rl_report.py@1-3"
        confirm=f"review {QBT} PR 41 base {BASE} head {HEAD} scope {scope} with 3 interns max $0.05"
        check_confirmation(QBT,"41",BASE,HEAD,confirm,scope)
        for bad in (confirm.replace(scope,scope.replace("1-3","1-2")),
                    confirm.replace(QBT,GAME_PILOT),confirm.replace("$0.05","$0.50")):
            with self.assertRaises(ValueError):
                check_confirmation(QBT,"41",BASE,HEAD,bad,scope)
        with self.assertRaises(ValueError):
            check_confirmation(QBT,"41",BASE,HEAD,confirm)
        with self.assertRaises(ValueError):
            check_confirmation(GAME_PILOT,"41",BASE,HEAD,confirm,scope)
        m=meta(QBT);m["base"]["ref"]="develop"
        f=files();f[0]["filename"]="apps/agents/lab_rl_report.py"
        for key in ("private","id","full_name"):
            bad=copy.deepcopy(m);bad["head"]["repo"][key]=True if key=="private" else "other"
            with self.assertRaises(ValueError):
                make_prompt(bad,f,"41",BASE,HEAD,QBT,scope)
        f[0]["patch"]="@@ -1 +1 @@\n-old\n+"+"sk-or-v1-"+"1"*64
        with self.assertRaises(ValueError):
            make_prompt(m,f,"41",BASE,HEAD,QBT,scope)

    def test_qbt_rejects_literal_secrets_and_trade_rows_even_outside_excerpt(self):
        m=meta(QBT);m["base"]["ref"]="develop"
        f=files();f[0]["filename"]="apps/agents/tests/test_rx_import.py"
        for line in ('API_KEY = "' + "x"*64 + '"',
                     'access_token: str = "' + "x"*30 + '"',
                     "'client_secret': '" + "x"*24 + "'",
                     'row = "2026-11-02,BTC,0.5123,EUR 41000"'):
            f[0]["patch"]="@@ -1 +1 @@\n-old\n+"+line
            with self.subTest(line_type=line.split()[0]),self.assertRaises(ValueError):
                make_prompt(m,f,"41",BASE,HEAD,QBT,"apps/agents/tests/test_rx_import.py@2-2")
        f[0]["patch"]='@@ -1 +1 @@\n-old\n+key = "market_price"'
        self.assertIn("PARTIAL review",make_prompt(m,f,"41",BASE,HEAD,QBT,
                                                   "apps/agents/tests/test_rx_import.py@1-3"))

    def test_qbt_prepare_anonymous_read_and_recheck(self):
        scope="apps/agents/lab_rl_report.py@1-3"
        m=meta(QBT);m["base"]["ref"]="develop"
        f=files();f[0]["filename"]="apps/agents/lab_rl_report.py"
        confirm=f"review {QBT} PR 41 base {BASE} head {HEAD} scope {scope} with 3 interns max $0.05"
        target=Mock()
        with patch.object(prep,"fetch",side_effect=[m,f,copy.deepcopy(m)]):
            prep.prepare(QBT,"41",BASE,HEAD,target,"fake",confirm,scope)
        self.assertIn("PARTIAL review",target.write_text.call_args.args[0])
        after=copy.deepcopy(m);after["head"]["sha"]="c"*40
        target=Mock()
        with patch.object(prep,"fetch",side_effect=[m,f,after]),self.assertRaises(ValueError):
            prep.prepare(QBT,"41",BASE,HEAD,target,"fake",confirm,scope)
        target.write_text.assert_not_called()
        opener=Mock();response=Mock();response.read.return_value=b'{}'
        opener.open.return_value.__enter__=Mock(return_value=response)
        opener.open.return_value.__exit__=Mock(return_value=False)
        with patch.object(prep.urllib.request,"build_opener",return_value=opener):
            prep.fetch(QBT,"41","not-a-real-token",files=True)
            req=opener.open.call_args.args[0]
            self.assertEqual(req.full_url,"https://api.github.com/repos/ILayZ/QBT/pulls/41/files?per_page=100")
            self.assertFalse(req.has_header("Authorization"))

class GuardTests(unittest.TestCase):
    def test_bound(self):
        self.assertLess(ESTIMATE,BUDGET)
        self.assertLess(BUDGET*3,.05)
        for model in MODELS.values():
            p=payload_for(model,PROMPT)
            self.assertEqual(p["provider"]["data_collection"],"deny")
            self.assertIs(p["provider"]["zdr"],True)
            self.assertIs(p["provider"]["allow_fallbacks"],False)
            self.assertEqual(p["max_tokens"],MAX_OUTPUT)
    def test_model_specific_reserves_and_routing(self):
        prompt = "x" * 11093  # QBT #476's approved frozen prompt size.
        expected = {"deepseek": .00645287, "qwen": .00584702, "glm": .0083797}
        receipt = validate_key({"limit": .05, "limit_remaining": .0420696135,
                                "limit_reset": None, "include_byok_in_limit": True}, prompt)
        for name, model in MODELS.items():
            self.assertAlmostEqual(estimated_model(model, prompt), expected[name])
            self.assertAlmostEqual(receipt["model_reserves_usd"][name], expected[name])
            self.assertEqual(payload_for(model, prompt)["provider"]["max_price"], MAX_PRICE[model])
            self.assertEqual(config(model, 1)["providers"]["openrouter"]["body"]["provider"],
                             routing_for(model))
            self.assertEqual(Guard(model,prompt,MockUpstream()).stats["budget_estimate_usd"],
                             estimated_model(model,prompt))
        self.assertAlmostEqual(receipt["reserved_estimate_usd"], sum(expected.values()))
        with self.assertRaises(ValueError):
            validate_key({"limit":.05, "limit_remaining":sum(expected.values())-.000001,
                          "limit_reset":None,"include_byok_in_limit":True},prompt)
        for model in MODELS.values():
            b=payload_for(model,PROMPT)
            b["provider"]["max_price"]["completion"]=.60
            with self.assertRaises(ValueError):
                validate_request(b,model,PROMPT)
            self.assertNotEqual(MAX_PRICE[model]["completion"],.60)

    def test_model_receipt_enforces_individual_reserve(self):
        for model in MODELS.values():
            guard=Guard(model,PROMPT,MockUpstream())
            event={"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,
                            "cost":guard.stats["budget_estimate_usd"]+.000001}}
            with self.assertRaises(ReviewFailure):
                parse_sse(("data: "+json.dumps(event)).encode(), guard.stats)
            self.assertNotIn("cost_usd",guard.stats)

    def test_request_rejection(self):
        bad=[("model",MODELS["glm"]),("provider",{}),("tools",[{}]),
             ("functions",[{}]),("max_tokens",MAX_OUTPUT+1),("stream",False),
             ("messages",[{"role":"user","content":"different"}])]
        for field,value in bad:
            b=request_body();b[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate_request(b,MODEL,PROMPT)
        validate_request(request_body(),MODEL,PROMPT)
    def test_payload_no_client_metadata(self):
        b=request_body();b["messages"].insert(0,{"role":"system","content":"PRIVATE"})
        b["plugin"]="PRIVATE"
        validate_request(b,MODEL,PROMPT)
        p=payload_for(MODEL,PROMPT)
        self.assertNotIn("PRIVATE",json.dumps(p))
        self.assertNotIn("tools",p)
    def test_key_guard(self):
        i={"limit":.05,"limit_remaining":.046085,"limit_reset":None,"include_byok_in_limit":True}
        self.assertLess(validate_key(i,"x"*7509)["reserved_estimate_usd"],.046085)
        validate_key(i)
        for field,value in (("limit",1),("limit_remaining",.001),("limit_reset","daily"),
                            ("limit_remaining",float("nan")),("include_byok_in_limit",False)):
            b=dict(i);b[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate_key(b)
    def test_reasoning_only_and_timeout_diagnostics(self):
        for fixture,code in (("reasoning","reasoning_only_length"),("timeout","timeout")):
            guard=Guard(MODEL,PROMPT,MockUpstream(fixture=fixture))
            server=http.server.ThreadingHTTPServer(("127.0.0.1",0),guard.handler())
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            req=urllib.request.Request(f"http://127.0.0.1:{server.server_port}/api/v1/chat/completions",
                data=json.dumps(request_body()).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+guard.placeholder})
            try:
                with urllib.request.urlopen(req,timeout=3) as response:response.read()
                self.assertTrue(guard.finished.wait(1))
                self.assertFalse(complete(guard.stats))
                self.assertEqual(guard.stats["failure_code"],code)
                self.assertEqual(guard.stats["request_count"],1)
                self.assertNotIn("MOCK_PRIVATE_REASONING","".join(guard.text_parts))
                if fixture=="reasoning":
                    self.assertEqual(guard.stats["reasoning_tokens"],MAX_OUTPUT)
                    self.assertEqual(guard.stats["cost_usd"],.001)
                    self.assertEqual(guard.text_parts,[])
                else:self.assertEqual(guard.text_parts,["MOCK_REVIEW_OK"])
                with self.assertRaises(urllib.error.HTTPError) as err:urllib.request.urlopen(req,timeout=3)
                self.assertEqual(err.exception.code,403)
                self.assertEqual(guard.stats["request_count"],1)
            finally:server.shutdown();server.server_close()
    def test_tls_stream_deadline_and_early_transport(self):
        # Real local TLS, not a stub that directly raises TimeoutError. Test
        # both HTTP framing styles while an incomplete SSE line is stalled.
        with tempfile.TemporaryDirectory() as tmp:
            cert=Path(tmp)/"cert.pem";key=Path(tmp)/"key.pem"
            subprocess.run(["openssl","req","-x509","-newkey","rsa:2048","-nodes",
                            "-keyout",str(key),"-out",str(cert),"-days","1",
                            "-subj","/CN=localhost","-addext","subjectAltName=IP:127.0.0.1"],
                           check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10)
            server_context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            server_context.load_cert_chain(cert,key)
            client_context=ssl.create_default_context(cafile=str(cert))
            for chunked in (False,True):
                with self.subTest(chunked=chunked):
                    release=threading.Event()
                    class Handler(http.server.BaseHTTPRequestHandler):
                        protocol_version="HTTP/1.1"
                        def log_message(self,*args):pass
                        def do_GET(self):
                            self.send_response(200)
                            self.send_header("Content-Type","text/event-stream")
                            if chunked:self.send_header("Transfer-Encoding","chunked")
                            else:self.send_header("Connection","close")
                            self.end_headers()
                            for content in (b": keep-alive\n\n",b"data: incomplete"):
                                data=(f"{len(content):X}\r\n".encode()+content+b"\r\n") if chunked else content
                                self.wfile.write(data);self.wfile.flush()
                            release.wait(5)
                            self.close_connection=True
                    server=http.server.ThreadingHTTPServer(("127.0.0.1",0),Handler)
                    server.socket=server_context.wrap_socket(server.socket,server_side=True)
                    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
                    upstream=Upstream("mock-only")
                    url=f"https://127.0.0.1:{server.server_port}/"
                    lines=[];start=time.monotonic()
                    try:
                        with patch.dict(DEADLINES,{MODEL:.6}),patch.object(upstream,"request",side_effect=lambda *a,**k:urllib.request.urlopen(url,context=client_context,timeout=2)):
                            with self.assertRaises(ReviewFailure) as error:
                                for line in upstream.lines(request_body()):lines.append(line)
                        self.assertEqual(error.exception.code,"timeout")
                        self.assertIn(b": keep-alive\n",lines)
                        self.assertLess(time.monotonic()-start,2)
                    finally:
                        release.set();server.shutdown();server.server_close()
        # A genuine early OSError is not relabeled by the deadline handler.
        response=Mock();response.status=200
        response.headers.get_content_type.return_value="text/event-stream"
        response.readline.side_effect=BrokenPipeError("early local test")
        response.__enter__=Mock(return_value=response);response.__exit__=Mock(return_value=False)
        upstream=Upstream("mock-only")
        with patch.object(upstream,"request",return_value=response),patch.dict(DEADLINES,{MODEL:5}):
            with self.assertRaises(BrokenPipeError) as error:list(upstream.lines(request_body()))
        self.assertEqual(failure_code(error.exception),"transport")
    def test_usage_must_be_present_with_stop(self):
        s={}
        for line in MockUpstream().lines(request_body()):
            parse_sse(line,s)
            if line.strip()==b"data: [DONE]":s["done"]=True
        self.assertTrue(complete(s))
        del s["cost_usd"]
        self.assertFalse(complete(s))
    def test_overbudget(self):
        def event(**fields):
            return ("data: "+json.dumps({"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,
                                                   "cost":.001,**fields}})).encode()
        for fields in ({"cost":.016},{"cost":None},{"completion_tokens":MAX_OUTPUT+1}):
            with self.assertRaises(ValueError):
                parse_sse(event(**fields),{})
        stats={}
        with self.assertRaises(ReviewFailure):parse_sse(event(cost=.016),stats)
        self.assertEqual(stats["reported_invalid_cost_usd"],.016)
        self.assertNotIn("cost_usd",stats)
        with self.assertRaises(ValueError):
            parse_sse(b'data: {"choices":[{"delta":{"tool_calls":[{}]}}]}',{})
    def test_http_single_call(self):
        guard=Guard(MODEL,PROMPT,MockUpstream())
        server=http.server.ThreadingHTTPServer(("127.0.0.1",0),guard.handler())
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        url=f"http://127.0.0.1:{server.server_port}/api/v1/chat/completions"
        def send(body,token):
            req=urllib.request.Request(url,data=json.dumps(body).encode(),
                 headers={"Content-Type":"application/json","Authorization":"Bearer "+token})
            return urllib.request.urlopen(req,timeout=3)
        try:
            with self.assertRaises(urllib.error.HTTPError) as err:
                send(request_body(),"wrong")
            self.assertEqual(err.exception.code,400)
            self.assertFalse(guard.used)
            with send(request_body(),guard.placeholder) as response:
                self.assertIn(b"MOCK_REVIEW_OK",response.read())
            self.assertTrue(complete(guard.stats))
            self.assertTrue(guard.used)
            with self.assertRaises(urllib.error.HTTPError) as err:
                send(request_body(),guard.placeholder)
            self.assertEqual(err.exception.code,403)
        finally:
            server.shutdown();server.server_close()
    def test_length_partial_answer_and_no_reasoning_capture(self):
        parts,stats=[],{}
        for line in MockUpstream("length").lines(request_body()):
            parse_sse(line,stats,parts)
            if line.strip()==b"data: [DONE]":stats["done"]=True
        self.assertEqual(parts,["MOCK_REVIEW_OK"])
        self.assertEqual(stats["finish_reason"],"length")
        self.assertFalse(complete(stats))
        parse_sse(b'data: {"choices":[{"delta":{"reasoning":"not answer"}}]}',stats,parts)
        self.assertEqual(parts,["MOCK_REVIEW_OK"])
    def test_http_status_safe(self):
        class HttpError:
            def __init__(self,status):self.status=status
            def lines(self,payload,stats):
                raise urllib.error.HTTPError("https://example.invalid",self.status,"sensitive message",{},None)
        for status in (402,404):
            guard=Guard(MODEL,PROMPT,HttpError(status))
            server=http.server.ThreadingHTTPServer(("127.0.0.1",0),guard.handler())
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                url=f"http://127.0.0.1:{server.server_port}/api/v1/chat/completions"
                req=urllib.request.Request(url,data=json.dumps(request_body()).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+guard.placeholder})
                with self.assertRaises(urllib.error.HTTPError):
                    urllib.request.urlopen(req,timeout=3)
                # The handler records these before returning the safe error.
                self.assertEqual(guard.stats["stage"],"upstream_connect")
                self.assertEqual(guard.stats["http_status"],status)
                self.assertTrue(guard.stats["upstream_failed"])
                self.assertNotIn("sensitive message",str(guard.stats))
            finally:
                server.shutdown();server.server_close()
    def test_reasoning_only_documented_models(self):
        self.assertEqual(payload_for(MODELS["deepseek"],PROMPT)["reasoning"],{"effort":"none"})
        self.assertEqual(payload_for(MODELS["qwen"],PROMPT)["reasoning"],{"effort":"none"})
        self.assertEqual(payload_for(MODELS["glm"],PROMPT)["reasoning"],{"effort":"low"})
        self.assertEqual(DEADLINES[MODELS["glm"]],360)
    def test_cli_tool_or_partial_output_refused(self):
        valid=[{"type":"text","part":{"text":"MOCK_REVIEW_OK"}},{"type":"step_finish","part":{"reason":"stop"}}]
        self.assertEqual(extract(valid,True),"MOCK_REVIEW_OK")
        for events in (valid[:1],valid+[{"type":"tool_use"}],valid+[{"type":"error"}]):
            with self.assertRaises(ValueError):
                extract(events,True)

if __name__=="__main__":
    unittest.main()
