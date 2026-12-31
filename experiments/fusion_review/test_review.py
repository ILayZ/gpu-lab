import copy
import http.server
import json
import threading
import unittest
import urllib.error
import urllib.request
from prepare import *
from review import *

BASE, HEAD = "a"*40, "b"*40
def meta():
    def side(sha):
        return {"sha":sha, "repo":{"full_name":REPO,"private":False},"ref":"main"}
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
            for mutation in ("sha","repo","private"):
                m=meta()
                if mutation=="sha":m[side]["sha"]="c"*40
                elif mutation=="repo":m[side]["repo"]["full_name"]="other/repo"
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
        i={"limit":.49,"limit_remaining":.06,"limit_reset":None,"include_byok_in_limit":True}
        validate_key(i)
        for field,value in (("limit",1),("limit_remaining",.04),("limit_reset","daily"),
                            ("limit_remaining",float("nan")),("include_byok_in_limit",False)):
            b=dict(i);b[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate_key(b)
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
        self.assertEqual(payload_for(MODELS["deepseek"],PROMPT)["reasoning"],{"effort":"medium"})
        self.assertEqual(payload_for(MODELS["qwen"],PROMPT)["reasoning"],{"effort":"low"})
        self.assertNotIn("reasoning",payload_for(MODELS["glm"],PROMPT))
    def test_cli_tool_or_partial_output_refused(self):
        valid=[{"type":"text","part":{"text":"MOCK_REVIEW_OK"}},{"type":"step_finish","part":{"reason":"stop"}}]
        self.assertEqual(extract(valid,True),"MOCK_REVIEW_OK")
        for events in (valid[:1],valid+[{"type":"tool_use"}],valid+[{"type":"error"}]):
            with self.assertRaises(ValueError):
                extract(events,True)

if __name__=="__main__":
    unittest.main()
