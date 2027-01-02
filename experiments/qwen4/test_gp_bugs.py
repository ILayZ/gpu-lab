"""Checks gp_bugs.json without the repositories: every bug is shown by running the code from the prompt."""
import contextlib
import collections
import datetime as dt
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import types
import unittest
import urllib.parse
from unittest.mock import Mock
import bench
import make_gp_bugs as m

DATA=json.loads((m.HERE/'gp_bugs.json').read_text()); TASKS=DATA['tasks']; NAMES={v:k for k,v in DATA['origin'].items()}
NOW=dt.datetime(2027,1,1,tzinfo=dt.timezone.utc)
class HTTPFailure(RuntimeError):
    def __init__(self,status): super().__init__(status); self.status,self.reason=status,None
class ManualDeletion(RuntimeError): pass
class UploadStopped(RuntimeError): pass


def require(ok,text=''):
    if not ok: raise RuntimeError(text)


def raises(call,*args,**kwargs):
    try: call(*args,**kwargs)
    except (RuntimeError,SystemExit): return True
    return False


def shown(name,version):
    task=next(t for t in TASKS if t['id']==NAMES[f'{name}, {version}'])
    code=re.sub(r'(?m)^\d+\| ?','',task['prompt'].split('```\n')[1])
    return task,code


def run(name,version,**around):
    code=shown(name,version)[1]; scope={'__name__':'task','require':require,'math':math,'json':json,'dt':dt,'hashlib':hashlib,'urllib':urllib,'HTTPFailure':HTTPFailure,'ManualDeletion':ManualDeletion,'UploadStopped':UploadStopped,'write_receipt':lambda *a:None,**around}
    exec(code,scope); return types.SimpleNamespace(**scope)


class Clock:
    def __init__(self): self.t=0.0
    def monotonic(self): return self.t
    def sleep(self,s): self.t+=s


# One function per find: does the shown code do the right thing where the bug was?
def slow_volume(v):
    code=run('slow_volume',v); hung={'streams':8} if 'streams' in code.too_slow.__code__.co_varnames else {'still':90}
    return code.too_slow(0,33e9,90,600,**hung) and not code.too_slow(12.3e9,33e9,90,600)

def same_seed(v):
    sent=[]
    def call(path,body,timeout):
        sent.append(body); rows=[{'content':'x'},{'stop':True,'stop_type':'word','timings':{'predicted_n':1}}]
        return contextlib.nullcontext([b'data:'+json.dumps(r).encode() for r in rows])
    text=shown('same_seed',v)[1].replace('def stream(body, max_bytes, seconds):\n    ...','def stream(body, max_bytes, seconds):\n    start=0; first=None; chunks=[]; terminal=None; n=0')
    text=text.replace('def complete(task, mode, repeat):\n    ...','def complete(task, mode, repeat):\n    prompt="p"; evidence={}')
    scope={'call':call,'json':json,'require':require,'time':Clock(),**{k:getattr(bench,k) for k in ('THINK_TOKENS','THINK_END','OUT_TOKENS','CALL_LIMIT_S','MAX_THINK_STREAM','THINK_LIMIT_S')}}
    exec(text,scope)
    for repeat in range(3): scope['complete']({'id':'a'},'think',repeat)
    return len({b['seed'] for b in sent})==3

def late_answer(v):
    clock=Clock()
    def api(key,path,until=None): clock.t+=100 if until is None else min(100,until-clock.t); return {'files':[]}
    return raises(run('late_answer',v,time=clock,api=api,find_owned=lambda *a:{}).wait_ready,'k',{'volume_id':'v'},'a/b')

def wrong_volume(v):
    api=Mock(); clock=Clock(); row={'id':'v','created_at':'T'}
    code=run('wrong_volume',v,api=api,time=clock,canonical_uuid=str,poll_owned=lambda *a:row,require_detached=lambda *a:None,listing=lambda *a:[],valid_time=lambda x:isinstance(x,str),now=lambda:NOW)
    assert code.delete_owned('r','m',{'volume_id':'v','created_at':'T'})=='verified_absent' and api.call_count==1
    return raises(code.delete_owned,'r','m',{'volume_id':'v'}) and api.call_count==1

def no_receipt(v):
    def recorded(result,work): result['cleanup']=work(); return result
    code=run('no_receipt',v,load_receipt=lambda run:None,listing=lambda *a:[],VOLUME_NAME='n',recorded=recorded,delete_owned=Mock())
    return raises(code.cleanup_failed,'r','m','1')

def full_volume(v):
    def wait(folders):
        answer={'files':[{'name':'probe/a','size':5}],'folders':folders}
        code=run('full_volume',v,time=Clock(),api=lambda *a,**k:answer,find_owned=lambda *a:{}); return raises(code.wait_listed,'u','r',{'volume_id':'v'},'probe/a',5)
    assert not wait([])
    return wait(['weights'])

def face_mask(v):
    class Box(tuple):
        def all(self): return all(self)
    def fit(points):
        if len(points)<5: raise RuntimeError('at least 5 points')
        return (0,0),(1,1),0
    square=[(0,0),(9,0),(9,9),(0,9)]; shapes=[square,list(square)]
    cv2=Mock(threshold=lambda *a:(0,'w'),findContours=lambda *a:(shapes,[[[-1,-1,1,-1],[-1,-1,-1,0]]]),contourArea=lambda c:200 if c is shapes[0] else 20,fitEllipse=fit,countNonZero=lambda w:900)
    return not raises(run('face_mask',v,cv2=cv2,np=types.SimpleNamespace(pi=math.pi,isfinite=lambda x:Box(map(math.isfinite,x)))).close_face,types.SimpleNamespace(size=1000))

def looking_presses(v):
    """Only looking, with another window in front: no focus() call. The omitted lines are replaced by stand-ins."""
    text=shown('looking_presses',v)[1]; moved=[]; state={'front':True}
    body=text[text.index('def main():'):].replace('def main():\n    ...','def main():\n    import argparse; a = argparse.ArgumentParser()').replace('    from response_check import','    pass; #')
    class Drive:
        def __init__(self,*a): pass
        def focus(self): moved.append('focus')
        def check(self): require(state['front'])
        def mouse(self,*a): moved.append('mouse' if state['front'] else 'mouse elsewhere')
    def response(grab,act): state['front']=False; act(); return .1
    def turn(drive,i): drive.check(); drive.mouse(1,0)
    window=types.SimpleNamespace(grab=lambda:0,focused=lambda:True); p=types.SimpleNamespace(counts_per_degree=1)
    def go(*extra):
        import sys; old=sys.argv; sys.argv=['x','--route','r',*extra]; moved.clear(); state['front']=True
        scope={'Drive':Drive,'window':window,'p':p,'Path':Path,'time':Clock(),'check_frame':lambda i:[],'response':response,'turn':turn,'TURN':1,'sys':sys,'wait_focus':lambda w:True}
        exec(body,scope)
        with contextlib.redirect_stdout(None):
            try: scope['main']()
            except (SystemExit,RuntimeError): pass
            finally: sys.argv=old
        return list(moved)
    return go()==[] and 'mouse elsewhere' not in go('--control')

def broken_journal(v):
    """classify() with its omitted lines replaced by what they decide for a complete journal."""
    text=shown('broken_journal',v)[1]; head,tail=text.split("reason='invalid_row')\n    ...\n")
    text=head+"reason='invalid_row')\n    end=None; outcome='caught'; elapsed=5; nodes=[]; completed=known_incomplete=False; confirmed=[]\n"+tail
    scope={'math':math,'AttemptResult':lambda *a,**k:k}; exec(text,scope)
    ids=lambda *reports: scope['classify']([{'event':'mission','breakers':n,'ids':i} for n,i in reports],0)['breaker_ids']
    assert ids((1,['breaker_1']),(1,['breaker_1']),(2,['breaker_1','breaker_2']))==['breaker_1','breaker_2']
    return all(ids(r) is None for r in ((1,['breaker_1','breaker_1']),(1.8,['breaker_1']),(1,['breaker_1','x'])))

def price_rise(v):
    code=run('price_rise',v,utc=dt.datetime.fromisoformat); soon={'pending_price':.9,'price_change_effective_at':NOW.isoformat()}
    assert code.check_price({'status':'PENDING','price':None},NOW) is None and code.check_price({'status':'RUNNING','price':.2},NOW)==.2
    return raises(code.check_price,{'status':'PENDING','price':None,**soon},NOW+dt.timedelta(hours=1))

def unproven_image(v):
    pins={'llama_tag':'b1','binaries':{'llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz':'0'}}; here=Mock(); here.__truediv__=lambda s,x:types.SimpleNamespace(read_text=lambda:json.dumps(pins))
    code=run('unproven_image',v,HERE=here,load_module=lambda *a:bench,cache_manifest=lambda:{'total_bytes':0,'objects':[]},TEMPLATE='t',TAG='g',SOURCE_RUN='1',TARGET_MINUTES=60,QWEN_BOOT_MINUTES=8,finite_number=lambda x:type(x) is int,utc=dt.datetime.fromisoformat)
    proof={'mode':'provider_reports_cached_template','image_bytes':6491891139,'node':'n','template':'t','tag':'g','checked_utc':dt.datetime.now(dt.timezone.utc).isoformat()}
    listed=lambda receipt: 'image' in code.cold_manifest({'id':'n'},receipt)['not_applicable']
    assert listed({'image_preflight':proof})
    return not listed({}) and not listed({'image_preflight':proof|{'node':'other'}})

def finished_count(v):
    task={'id':'a','set':'s','rule':'r','expected':[True]}; row={'id':'a','mode':'think',**dict.fromkeys(('format_ok','schema_ok','answer_found','pass','token_limited','thinking_closed'),False),'correct':0,'total':1,'thinking_tokens':5}
    got=run('finished_count',v,TASKS=[task],MODES=('think',),passes=lambda *a:1).summarize([row])[0]
    return got['completed_answers']==0


class RealBugs(unittest.TestCase):
    def test_every_bug_shows_before_the_fix_and_not_after(self):
        for find in m.FINDS:
            check=globals()[find.id]
            with self.subTest(find.id): self.assertEqual((check('before'),check('after')),(False,True))

    def test_every_task_fits_the_benchmark(self):
        self.assertEqual(sorted(NAMES),sorted(f'{f.id}, {v}' for f in m.FINDS for v in ('before','after'))); self.assertEqual([t['id'] for t in TASKS],[f'gp_bug_{n}' for n in range(1,25)])
        for t in TASKS:
            code=t['prompt'].split('```\n')[1]; count=code.count('\n')
            with self.subTest(t['id']):
                self.assertEqual((t['set'],t['labels'],len(t['expected'])),('gp1',list(range(count+1)),1)); self.assertLess(len(t['prompt']),11000)
                self.assertEqual(bench.answer_schema(t),{'type':'array','items':{'enum':t['labels']},'minItems':1,'maxItems':1})
                right=t.get('accept',[0]); self.assertEqual(t['expected'][0],right[0])
                self.assertEqual([n for n in t['labels'] if bench.grade(t,f'[{n}]')['pass']],sorted(right))
                for text in ('[true]','["0"]','[]','[0, 0]','[0.0]'): self.assertFalse(bench.grade(t,text)['answer_found'],text)

    def test_both_versions_get_the_same_words(self):
        for f in m.FINDS:
            texts=[shown(f.id,v)[0]['prompt'].split('```\n') for v in ('before','after')]
            self.assertEqual((texts[0][0],texts[0][2]),(texts[1][0],texts[1][2])); self.assertIn(f.purpose,texts[0][0])
            self.assertNotEqual(texts[0][1],texts[1][1]); self.assertEqual('accept' in shown(f.id,'after')[0],False)
            for text in texts: self.assertNotIn(f.why,''.join(text)); self.assertNotIn('#',text[1])  # a comment would tell

    def test_the_accepted_lines_are_few(self):
        for t in TASKS:
            if 'accept' in t: self.assertLessEqual(len(t['accept']),4); self.assertLessEqual(len(t['accept'])/(len(t['labels'])-1),.35,t['id'])

    def test_order_gives_nothing_away(self):
        kinds=['accept' in t for t in TASKS]; self.assertEqual(sum(kinds),12); self.assertLess(max(len(list(g)) for _,g in itertools.groupby(kinds)),6)
        self.assertEqual({r['id'] for r in DATA['finds']},{f.id for f in m.FINDS}); self.assertEqual(collections.Counter(len(r) for r in DATA['finds']),{5:12})


if __name__=='__main__': unittest.main()
