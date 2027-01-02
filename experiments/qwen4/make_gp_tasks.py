"""Builds gp_tasks.json: tasks for Qwen4 taken from the real Game Pilot repository.

    python make_gp_tasks.py PATH_TO_GAME_PILOT [--check]

Domain: a Source (commit, file, code) -> a Case (one question with one answer)
-> a Task (one prompt with several cases of one kind). Four kinds:

review   real bug fixes. The model sees one version of the code and a
         requirement. The answer is whether the project's own test passes on
         that version: it was run on both, see RECEIPTS in the output.
decide   the bot's real decision code and a state. The answer is its result.
journal  the real reader of attempt journals and a journal. Same.
notes    statements about the project's notes: yes, no or unknown. These
         answers are the only ones written by hand; each has its reason.

Comments are removed from the code: in a fixed version they describe the fix.
The output is plain data, so the benchmark does not need Game Pilot.
Building needs its requirements (numpy, OpenCV), because its tests run.
"""
import ast
from dataclasses import dataclass
import importlib.util
import itertools
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
SOURCE='35fd354'   # Game Pilot main on 2027-01-02
SEED,CASES,REVIEW_CASES=20270102,6,3


@dataclass(frozen=True)
class Part:
    """A piece of code. keep: of a function with these strings only the statements with them, the rest becomes `...`."""
    file: str
    names: tuple
    keep: tuple = ()


@dataclass(frozen=True)
class Fix:
    """One bug fix: its test fails right before the commit and passes on it."""
    id: str
    commit: str
    test: str
    parts: tuple
    need: str


@dataclass(frozen=True)
class Claim:
    text: str
    answer: str
    why: str


FIXES=[
    Fix('stroller','db896a54','tests.test_hiding.HidingTest.test_exit_prompt_lost_inside_presses_exit_before_walking',
        (Part('bot/hiding.py',('OUT_TIME','RouteHiding._left','RouteHiding._hold','RouteHiding.step'),("self.phase == 'hidden'",)),),
        'The bot hides inside a stroller. The exit prompt can vanish although the bot is still inside. When it has been gone for OUT_TIME on playable frames and no hide prompt is visible either, the bot must first hold the exit key before it walks again. _left() means "we are already outside". In step(), playing: the game runs and the frame can be read; inside: playing, and the exit prompt is visible; prompt: playing, and the hide prompt is visible. Keys work on every playable frame.'),
    Fix('button','1328f00b','tests.test_flee.FleeTest.test_button_seen_before_the_shown_turn_is_not_pressed_yet',
        (Part('bot/route.py',('TAP_TURN','TAP_WAIT','Follower._reach'),('node =','seen =','self.place <','self.reach_node','if seen or')),),
        'The prompt of a button can be visible long before its node `tap`. With the prompt visible, the bot 7 nodes before `tap` and a taught turn of about 170 degrees still ahead, _reach() must return None, which means: keep walking and do not press yet.'),
    Fix('junction','0c1a0a74','tests.test_graph_playback.GraphPlaybackTest.test_threat_without_a_taught_escape_goes_on_with_the_mission',
        (Part('bot/graph_playback.py',('GraphRun._calm','GraphRun._wait','GraphRun.next_edge')),),
        'plan(..., escape=True) returns None when no escape path was taught from an anchor. A threat was seen, so self.escaping is True; the current anchor is no safe_wait anchor and has no taught escape, but the mission path is free and the screen matches its start. next_edge() must return the next mission edge instead of waiting.'),
    Fix('guard','6e52bd6f','tests.test_patrol.PatrolTest.test_timeout_triggers_one_recovery_then_goes_on_if_still_blocked',
        (Part('bot/patrol.py',('PASS','Patrol.__init__','Patrol.action')),),
        'The caller ends the whole attempt on "stop". A guard blocks the way and never leaves. After the wait and one "recover" the attempt must go on: no "stop".'),
    Fix('memory','07ca3175','tests.test_shelters.MemoryTest.test_recent_strong_fix_survives_missing_or_weak_observation',
        (Part('bot/hiding.py',('MEMORY_POINTS','PROMPT_GAP','ShelterMemory.observe')),),
        'After a strong fix at 9.7 s, a missing fix at 9.8 s and a weak fix at 9.9 s must not erase the remembered strong fix: self.fix and self.fix_at still hold the one from 9.7 s.'),
    Fix('dead_end','e8084e10','tests.test_route_graph.GraphFormatTest.test_escape_must_lead_back_to_the_finish',
        (Part('bot/route_graph.py',('RouteGraph._travel','RouteGraph._validate_reachability')),),
        'The finish is reachable by travel edges. One edge with mode "escape" leads to a shelter that has no outgoing edge. The source of this edge is reachable from the start by travel edges, and everything the edge requires is already confirmed there. _validate_reachability() must reject this graph (_fail() raises).'),
    Fix('mouse','fe8536f2','tests.test_game.HandsTest.test_turn_keeps_fractions_and_is_sent_whole',
        (Part('bot/game.py',('MAX_MOUSE','Hands.apply')),),
        'One backend.move() takes at most MAX_MOUSE counts. Input is allowed: self.allowed() returns True, no key is held or tapped, and self.rest is 0.0. With self.scale = 2, a single apply(Command(turn=1000)) must send all 2000 counts within this one call.'),
    Fix('journal','85a50f8a','tests.test_outcomes.Outcomes.test_failed_shelter_does_not_end_the_attempt_by_itself',
        (Part('series.py',('classify',),("end = next(",'events = [',"if forced == 'stuck':\n    outcome")),),
        'A journal has "hide_failed" early on, then the bot played on, and the attempt ended by time: final["reason"] is "time_limit", there is no route_end event and no mission. The outcome must be "time_limit".'),
    Fix('captured','364b9942','tests.test_alarm_forecast.ForecastTest.test_all_captured_before_horizon',
        (Part('alarm_forecast.py',('_risk',)),),
        'Each item is (attempt id, observed seconds, captured). All 12 attempts were captured after 12 s. With horizon=20 and minimum=5 the function must return a probability of capture (here 1.0), not None.'),
    Fix('second_view','2f87bc1b','tests.test_arrival.ArrivalTest.test_second_view_may_match_the_next_node',
        (Part('bot/route.py',('END_TURN','Follower._search'),('first, self.end_view','if fix and fix.node >=','if fix:','self.search += 1')),),
        'The route has 133 nodes. In a search the first view matches node 130 with error 6. After a turn of END_TURN the second view matches the neighbouring node 131 with error 0. This must count as a confirmation: self.place becomes 131. (If the excerpt uses END_NODES, its value is at least 3.)'),
    Fix('linear','c5a7c0bf','tests.test_route_graph.GraphFormatTest.test_graph_is_never_silently_loaded_as_linear',
        (Part('bot/route.py',('Route.__init__',)),),
        'A folder with a branching route contains graph.json next to the usual files of a linear route. Opening such a folder with the linear class Route must raise an error.'),
    Fix('look_back','b81df0ae','tests.test_search.SearchTest.test_search_reaches_back_to_the_last_recognised_node',
        (Part('bot/route.py',('SEARCH_SPAN','RECOVERY_MARGIN','Follower._search'),('ordinary =','recovery =','if ordinary:\n    recovery.observe_view')),),
        'locate(gray, place, behind, ahead) searches the nodes from place-behind to place+ahead. The last node really recognised was 70, then the counter ran on blindly to self.place = 81 while the bot stood still at node 66. In an ordinary search (recovery is None, self.span == SEARCH_SPAN, self.search == 1) node 66 must be inside the searched range.'),
]

# Text between two markers of docs/NOTES.md, and statements about it.
NOTES=[
    (('## Ночь 29–30.12.2026','### Ещё 48 попыток'),[
        Claim('Вариант с обеими правками дошёл до узла 207 чаще, чем вариант без правок.','no','0 против 1'),
        Claim('Меньше всего раз дорогу потеряли в варианте с обеими правками.','yes','0 потерь'),
        Claim('Правку поворота приняли в основную версию.','no','PR 93 не слит'),
        Claim('Участок от узла 158 до 163 вариант с обеими правками проходил быстрее, чем вариант только с правкой поворота.','unknown','время дано только с правкой поворота и без неё'),
        Claim('С ожиданием охранник реже встречался боту у узлов 120–139.','yes','2 из 14 против 6 из 10'),
        Claim('То, что с ожиданием дорогу теряли реже, показывает пользу ожидания.','no','6 из 8 потерь случились до узла 108, где показы одинаковы'),
    ]),
    (('## Потеряв дорогу, не сдаваться','## Прятки по кругу'),[
        Claim('Во второй серии ни одна попытка с поиском не закончилась тем, что бот сдался живым.','yes','0 из 20'),
        Claim('С поиском бот чаще включал первый рубильник, чем без него.','unknown','пять включений за день не разделены по вариантам'),
        Claim('Вся разница по узлу 207 во второй серии объясняется переходом на новое место.','no','переход понадобился в 8 из 20'),
        Claim('Бот может принять стену вплотную за открытый вид.','yes','кирпичная стена, высокий контраст'),
        Claim('Правка из PR 98 вошла в основную версию.','no','не помогло и не вошло'),
        Claim('С поиском бота стали чаще ловить, чем без него.','unknown','поимки по вариантам не указаны'),
    ]),
    (('## Поимки на узлах 120–215','### Второй рубильник: бот нажал'),[
        Claim('В живой проверке с порогом 0,35 узел 207 прошло меньше попыток, чем с обычным порогом.','yes','11 против 13'),
        Claim('После живой проверки порог 0,35 сделали обычным.','no','порог по умолчанию не меняли'),
        Claim('С порогом 0,35 бот ни разу не убежал от врага мельче 0,35 высоты кадра.','yes','0 побегов'),
        Claim('С порогом 0,35 Монти ловил бота чаще, чем Чика.','unknown','кто поймал, не сказано'),
        Claim('Польза порога 0,35 для первого рубильника доказана.','no','заранее не проверяли, надо повторить'),
        Claim('Все попытки, которые шли по участку без охранника, побега и потери дороги, его прошли.','yes','11 из 11'),
    ]),
    (('- **Рубильник 3 найден в игре**','- Докуда доходит бот'),[
        Claim('Щит третьего рубильника срабатывает и до кнопки диджея.','no','на щите замок, E ничего не делает'),
        Claim('Третий рубильник включили раньше первого и второго.','yes','первым из трёх, 1/3'),
        Claim('Охранник на площадке между пролётами лестницы проезжает каждые 13–18 секунд.','unknown','13–18 с относится к охраннику у столов с пинболом'),
        Claim('Последний поворот к щиту и нажатие сделал сам бот.','no','сделаны вручную'),
        Claim('Если охранник схватил игрока во время нажатия, кнопку надо нажать ещё раз.','yes','не засчитывается, подсказка остаётся'),
        Claim('Бот несколько раз сам дошёл от старта до стены у щита.','no','один раз из 12'),
    ]),
]


def git(repo,*args): return subprocess.run(['git','-C',str(repo),*args],check=True,capture_output=True).stdout


def strip(tree):
    """ast.unparse drops comments; docstrings go here."""
    for node in ast.walk(tree):
        body=getattr(node,'body',None)
        if isinstance(body,list) and body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str):
            node.body=body[1:] or [ast.Pass()]
    return tree


def excerpt(text, part):
    """The named constants and functions of one file. A name may be missing in one version only, see review()."""
    tree=strip(ast.parse(text)); found={}
    for node in tree.body:
        if isinstance(node,ast.Assign):
            for name in ast.walk(node.targets[0]):
                if isinstance(name,ast.Name): found[name.id]=node
        elif isinstance(node,(ast.FunctionDef,ast.ClassDef)):
            found[node.name]=node
            if isinstance(node,ast.ClassDef): found.update({f'{node.name}.{m.name}':m for m in node.body if isinstance(m,ast.FunctionDef)})
    nodes=[found[n] for n in part.names if n in found]; used=set()
    for node in nodes:
        if isinstance(node,ast.FunctionDef): used|=shorten(node,part.keep)
    assert used==set(part.keep),(part.names,set(part.keep)-used)
    return '\n\n'.join(ast.unparse(n) for n in nodes)


def shorten(function, keep):
    """Leave only the statements with one of the strings. A function with none of them stays whole."""
    body=[]; gap=ast.Expr(ast.Constant(...)); used=set()
    for statement in function.body:
        hits={k for k in keep if k in ast.unparse(statement)}
        if hits: body.append(statement); used|=hits
        elif not body or body[-1] is not gap: body.append(gap)
    if used: function.body=body
    return used


def unpack(repo, commit, dest, tests=None):
    dest.mkdir()
    for rev,paths in ((commit,[]),(tests,['tests'])):
        if rev: subprocess.run(['tar','x','-C',str(dest)],input=git(repo,'archive',rev,*paths),check=True)
    return dest


def verdict(repo, fix, version):
    """Does the fix's own test pass on this version of the code? Only a real failure counts as no."""
    with tempfile.TemporaryDirectory() as d:
        root=unpack(repo,version,Path(d)/'code',tests=fix.commit)
        run=subprocess.run([sys.executable,'-B','-m','unittest',fix.test],cwd=root,capture_output=True,text=True,timeout=60)
    last=run.stderr.strip().splitlines()[-1]
    if last=='OK': return True
    assert last=='FAILED (failures=1)',(fix.id,version,run.stderr[-800:])
    return False


def arrange(ids, rnd):
    """Which fragment stands where: [(fix, is it the fixed version)] per task.

    Every combination of three answers occurs once, so no answer follows from
    its place or from its neighbours. No task repeats a fix, and no two tasks
    have more than one fix in common.
    """
    patterns=list(itertools.product((True,False),repeat=REVIEW_CASES)); assert len(patterns)*REVIEW_CASES==2*len(ids)
    for _ in range(100000):
        rnd.shuffle(patterns); pool={good:rnd.sample(ids,len(ids)) for good in (True,False)}
        groups=[[(pool[good].pop(),good) for good in p] for p in patterns]; sets=[{x for x,_ in g} for g in groups]
        if all(len(s)==REVIEW_CASES for s in sets) and all(len(a&b)<2 for a,b in itertools.combinations(sets,2)): return groups
    raise AssertionError('no arrangement')


def review(repo):
    """Each fix appears twice, before and after, in different tasks: a model that always says yes gets half."""
    questions={}; receipts=[]
    for fix in FIXES:
        got={name:verdict(repo,fix,rev) for name,rev in (('before',fix.commit+'^'),('after',fix.commit))}
        assert got=={'before':False,'after':True},(fix.id,got)
        receipts.append({'fix':fix.id,'commit':fix.commit,'test':fix.test,**got})
        for name,rev in (('before',fix.commit+'^'),('after',fix.commit)):
            code='\n\n'.join(excerpt(git(repo,'show',f'{rev}:{part.file}').decode(),part) for part in fix.parts)
            questions[fix.id,name]=f'Requirement: {fix.need}\n\n```python\n{code}\n```'
        assert questions[fix.id,'before']!=questions[fix.id,'after'],fix.id
        for name in (n.split('.')[-1] for part in fix.parts for n in part.names):
            assert any(re.search(rf'^(def {name}\(|{name} = )',questions[fix.id,v],re.M) for v in ('before','after')),(fix.id,name)
    groups=arrange([f.id for f in FIXES],random.Random(SEED))
    tasks=[]
    for group in groups:
        text='\n\n'.join(f'### Fragment {i}\n{questions[x,"after" if good else "before"]}' for i,(x,good) in enumerate(group,1))
        tasks.append((f'You review Python code of a bot that plays a 3D game from screenshots. Below are {len(group)} independent fragments from different versions of the project. "..." marks omitted code that does not matter here. For each fragment decide whether this code meets its requirement: true or false.\n\n{text}\n\nReturn only a JSON array of {len(group)} booleans in fragment order, without any explanation or formatting.',
                      [good for _,good in group],[True,False]))
    return tasks,receipts


def load(path, name, package=None):
    spec=importlib.util.spec_from_file_location(name,path,submodule_search_locations=[str(path.parent)] if package else None)
    module=importlib.util.module_from_spec(spec); sys.modules[name]=module; spec.loader.exec_module(module)
    return module


def show(value):
    """Python source of a case: short, and the tests evaluate it again."""
    if hasattr(value,'__dataclass_fields__'):
        given=[f'{n}={show(getattr(value,n))}' for n,f in value.__dataclass_fields__.items() if getattr(value,n)!=f.default]
        return f'{type(value).__name__}({", ".join(given)})'
    return str(value) if type(value).__module__.endswith('state') else repr(value)


def quota(rnd, labels, count, draw, answer, limit=200000):
    """count different cases with the labels as evenly spread as possible, in random order."""
    left={x:count//len(labels) for x in labels}
    for x in rnd.sample(labels,count%len(labels)): left[x]+=1
    found={}
    for _ in range(limit):
        if not any(left.values()): break
        case=draw(rnd); label=answer(case)
        if left.get(label) and show(case) not in found: found[show(case)]=(case,label); left[label]-=1
    assert not any(left.values()),left
    out=list(found.values()); rnd.shuffle(out)
    return out


def decide(root, rnd):
    package=load(root/'bot/__init__.py','gp_bot',package=True); state=load(root/'bot/state.py','gp_bot.state'); policy=load(root/'bot/policy.py','gp_bot.policy')
    Scene,Side,Do=state.Scene,state.Side,policy.Do
    def draw(r):
        now=100.; ago=lambda *v: now-r.choice(v)
        scene=r.choice([Scene.PLAY]*6+[Scene.HIDING]*3+list(Scene)); hidden=scene is Scene.HIDING and r.random()<.8
        seen=ago(.5,1,2,3,4,6,12); threat_at=r.choice([None,None,ago(1,3,6,9,14)])
        at=ago(.25,.25,.25,.75)
        reflex=state.Reflex(at,playing=r.random()<.85,hide_prompt=r.random()<.4,use_since=r.choice([None,None,at-.25,at-1]),stuck_since=r.choice([None,None,ago(.5,2,5)]))
        return state.BotState(view=state.View(seen,scene,open_side=r.choice([*Side,None])),reflex=r.choice([None,reflex,reflex]),
                              threat=None if threat_at is None else state.Threat(r.choice(list(Side)),r.random()<.4),threat_at=threat_at,threat_confirmed=threat_at is not None and r.random()<.5,
                              hidden_since=ago(5,11,13,25) if hidden else None,other_views=r.randint(1,4) if scene is Scene.OTHER else 0,
                              play_views=r.randint(1,3) if scene is Scene.PLAY else 0,calm_views=r.randint(0,4),used_at=r.choice([None,ago(5,30)]),
                              objective=r.choice([None,'Reset the breakers']),watch_at=r.choice([None,ago(40)]))
    answer=lambda s: policy.decide(s,100.).do.value
    labels=[d.value for d in Do]
    read=lambda n: (root/'bot'/n).read_text()
    code=('from dataclasses import dataclass\nfrom enum import Enum\n\n'
          +excerpt(read('state.py'),Part('',('Scene','Side','Threat','View','Reflex','THREAT_MEMORY')))+'\n\n'+state_class(read('state.py'))+'\n\n'
          +excerpt(read('policy.py'),Part('',('VIEW_FRESH','REFLEX_FRESH','HIDE_AT_LEAST','OTHER_VIEWS','USE_STEADY','USE_EVERY','CALM_VIEWS','WATCH_CALM_VIEWS','WATCH_EVERY','Do','Turn','Action','AWAY','TOWARD','_decide','_in_hiding'))))
    cases=quota(rnd,labels,4*CASES,draw,answer)
    return program('This is the decision code of a bot that plays a 3D game.',code,[(f'_decide({show(s)}, 100.0, set(Do)).do.value',x) for s,x in cases],labels)


def state_class(text):
    """BotState with its fields and the two readers the decision uses, without the update rules."""
    node=next(n for n in strip(ast.parse(text)).body if isinstance(n,ast.ClassDef) and n.name=='BotState')
    node.body=[m for m in node.body if not isinstance(m,ast.FunctionDef) or m.name in ('hidden','threat_active')]
    return ast.unparse(node)


OUTCOMES=['caught','mission_completed','interaction_failed','route_lost','unresolved','route_done','time_limit','hide_failed','pause_failed','focus_lost','f9','program_failed']


def journal(root, rnd):
    sys.path.insert(0,str(root))
    try: series=load(root/'series.py','gp_series')
    finally: sys.path.remove(str(root))
    def draw(r):
        t=0; rows=[{'event':'start','t':0}]
        def add(event,**data):
            nonlocal t
            t+=r.randint(4,60); rows.append({'event':event,'t':t,**data})
        place=0
        for _ in range(r.randint(1,4)):
            kind=r.choice(['follow','follow','hide_failed','interaction_confirmed','interaction_failed','mission'])
            place+=r.randint(20,160)
            if kind=='follow': add(kind,place=place)
            elif kind=='mission': add(kind,complete=r.random()<.6)
            elif kind=='hide_failed': add(kind,reason='entry_not_confirmed')
            else: add(kind,node=place)
        if r.random()<.55:
            end=r.choice([{'done':True},{'over':True},{'lost':True},{'done':True,'unresolved':[place]},{'done':True,'over':True},{}])
            add('route_end',place=place,**end)
        last={'reason':r.choice(['finished','finished','finished','time_limit','focus_lost','f9']),'paused':r.random()<.85}
        if last['reason']=='finished' and r.random()<.3: last['finished']=series.NOT_FOUND
        add('series_end',**last)
        return rows,0 if r.random()<.95 else 1
    answer=lambda case: series.classify(*case).outcome
    tree=strip(ast.parse((root/'series.py').read_text())); body=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='classify')
    cut=next(i for i,n in enumerate(body.body) if isinstance(n,ast.FunctionDef))   # after this point only numbers are collected
    body.body=body.body[:cut]+ast.parse('return AttemptResult(outcome, paused=True)').body
    code=('from dataclasses import dataclass\n\n'+excerpt((root/'series.py').read_text(),Part('',('NOT_FOUND','DISRUPTED')))
          +'\n\n@dataclass(frozen=True)\nclass AttemptResult:\n    outcome: str\n    paused: bool = False\n    reason: str | None = None\n\n'+ast.unparse(body))
    cases=quota(rnd,OUTCOMES,4*CASES,draw,answer)
    return program('This code reads the event journal of one attempt of a game bot and decides how the attempt ended.',code,[(f'classify({rows!r}, {rc}).outcome',x) for (rows,rc),x in cases],OUTCOMES)


def program(about, code, cases, labels):
    """Several tasks over one program. The case is an expression, so a test can check every label again."""
    scope={'__name__':'task'}; exec(code,scope)
    for text,label in cases: assert eval(text,scope)==label,(text,label)
    out=[]
    for start in range(0,len(cases),CASES):
        mine=cases[start:start+CASES]; lines='\n'.join(f'{i}. {text}' for i,(text,_) in enumerate(mine,1))
        out.append((f'{about}\n\n```python\n{code}\n```\n\nWork out the value of each expression:\n{lines}\n\nEach answer is one of {", ".join(json.dumps(x) for x in labels)}. Return only a JSON array of {len(mine)} strings in order, without any explanation or formatting.',
                    [x for _,x in mine],labels))
    return out


def notes(repo):
    text=git(repo,'show',f'{SOURCE}:docs/NOTES.md').decode(); out=[]; labels=['yes','no','unknown']
    for (first,last),claims in NOTES:
        assert text.count(first)==1,first
        piece=text[text.index(first):]; piece=re.sub(r'\]\([^)]*\)',']',piece[:piece.index(last)]).strip()
        lines='\n'.join(f'{i}. {c.text}' for i,c in enumerate(claims,1))
        out.append((f'Ниже отрывок из заметок проекта: бот проходит уровень игры, люди записывают результаты.\n\n<notes>\n{piece}\n</notes>\n\nУтверждения:\n{lines}\n\nДля каждого утверждения ответь только по отрывку: "yes", если он это подтверждает, "no", если он этому противоречит, "unknown", если по нему этого сказать нельзя. Верни только JSON-массив из {len(claims)} строк по порядку, без пояснений и форматирования.',
                    [c.answer for c in claims],labels))
    return out


def build(repo):
    with tempfile.TemporaryDirectory() as d:
        root=unpack(repo,SOURCE,Path(d)/'code'); rnd=random.Random(SEED)
        reviews,receipts=review(repo)
        kinds={'gp_review':reviews,'gp_decide':decide(root,rnd),'gp_journal':journal(root,rnd),'gp_notes':notes(repo)}
    tasks=[{'id':f'{rule}_{n}','set':'gp','rule':rule,'labels':labels,'prompt':prompt,'expected':expected}
           for rule,rows in kinds.items() for n,(prompt,expected,labels) in enumerate(rows,1)]
    return tasks,receipts


def dump(tasks, receipts):
    line=lambda rows: ',\n'.join('  '+json.dumps(x,ensure_ascii=False) for x in rows)
    return f'{{\n "source": "ILayZ/game-pilot@{SOURCE}",\n "receipts": [\n{line(receipts)}\n ],\n "tasks": [\n{line(tasks)}\n ]\n}}\n'


if __name__=='__main__':
    text=dump(*build(Path(sys.argv[1]).resolve())); path=HERE/'gp_tasks.json'
    if '--check' in sys.argv: sys.exit(0 if path.read_text()==text else 'gp_tasks.json differs from what the sources give')
    path.write_text(text)
