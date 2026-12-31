"""Builds tasks.json. Rule -> Case -> Task; labels come from code, never by hand.

A Rule is its text for the model plus the same decision written as a function.
A Case is one input. A Task is one prompt with several cases of one rule.
Set v1 is the original four prompts, kept word for word for comparison.
"""
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import random
from typing import Callable

HERE=Path(__file__).resolve().parent
SEED,TASKS_PER_RULE,CASES=20261231,4,6
STATES=['A:search','A:confirm','B:committed']


@dataclass(frozen=True)
class Rule:
    id: str
    text: str
    labels: tuple          # every allowed answer
    decide: Callable       # case -> label, the reference
    draw: Callable         # random generator -> case
    show: Callable         # case -> text for the prompt


def confirm(events):
    state,view='A:search',None
    for i,(kind,seen,road) in enumerate(events):
        if state=='B:committed':
            return 'A:search' if kind=='lost' else state
        if kind=='lost': state,view='A:search',None
        elif state=='A:search': state,view='A:confirm',seen
        elif kind=='strong' and seen!=view and road: state='B:committed'
    return state


def draw_confirm(rnd):
    def one():
        kind=rnd.choice(['weak','weak','strong','strong','strong','lost'])
        return (kind,None,None) if kind=='lost' else (kind,rnd.randint(1,2),rnd.random()<.7 if kind=='strong' else None)
    return tuple(one() for _ in range(rnd.randint(2,4)))


def show_confirm(events):
    def one(kind,view,road):
        if kind=='lost': return 'road lost'
        return f'{kind} view{view}'+('' if road is None else ' road visible' if road else ' road hidden')
    return ', then '.join(one(*e) for e in events)


def wait(events):
    for t,kind in events:
        if t>40: return 'search'
        if kind=='reliable': return 'advance'
        if t==40: return 'search'
    return 'waiting'


def draw_wait(rnd):
    times=sorted(rnd.sample([5,12,20,31,39,40,41,55],rnd.randint(1,3)))
    return tuple((t,rnd.choice(['weak','weak','reliable'])) for t in times)


def cohort(case):
    a,b=case
    return (a['id']!=b['id'] and a['speaker']==b['speaker'] and a['hash']!=b['hash'] and a['label']!=b['label']
            and all(x['score'] not in ('NaN','inf') for x in case) and all(x['approved'] for x in case))


def draw_cohort(rnd):
    a=dict(id='r1',speaker='s1',hash='h1',label=rnd.randint(0,1),score=f'0.{rnd.randint(1,9)}',approved=True)
    b=dict(id='r2',speaker='s1',hash='h2',label=1-a['label'],score=f'0.{rnd.randint(1,9)}',approved=True)
    faults=[('id','r1'),('speaker','s2'),('hash','h1'),('label',a['label']),('score',rnd.choice(['NaN','inf'])),('approved',False)]
    for key,value in rnd.sample(faults,rnd.choice([0,0,1,1,2])): b[key]=value
    return tuple(rnd.sample([a,b],2))


def show_cohort(case):
    return ' + '.join(f"record {x['id']} speaker {x['speaker']} hash {x['hash']} label {x['label']} score {x['score']} approved {'yes' if x['approved'] else 'no'}" for x in case)


def paired(case):
    done=[x for x in case if x[1]]
    return (sorted(x[0] for x in done)==['A','B'] and done[0][2]==done[1][2] and not any(x[3] for x in done))


def draw_paired(rnd):
    rows=[('A',True,'h1',False),('B',rnd.random()<.9,'h1' if rnd.random()<.75 else 'h2',rnd.random()<.15)]
    if rnd.random()<.5: rows.append((rnd.choice('AB'),rnd.random()<.3,'h1',rnd.random()<.5))
    rnd.shuffle(rows)
    return tuple(rows)


def node(case):
    gpus,ram,disk,cents,tier=case
    if tier!='secure': return 'tier'
    if cents>35: return 'price'
    if Fraction(ram,gpus)<55: return 'ram'
    if Fraction(disk,gpus)<100: return 'disk'
    return 'ok'


def draw_node(rnd):
    gpus=rnd.choice([1,2,4])
    return (gpus,gpus*rnd.choice([31,54,55,63,70]),gpus*rnd.choice([86,99,100,150,333]),rnd.choice([28,31,35,36,41]),rnd.choice(['secure','secure','secure','spot']))


def hold(case):
    old,now,tenths=case
    return 'straight' if old is not None and (now is None or 10*old>13*now) and tenths<20 else 'turn'


def draw_hold(rnd):
    now=rnd.choice([None,20,30,40,50])
    old=rnd.choice([None,16,26,27,39,40,52,53,65,66,80])
    return old,now,rnd.choice([0,5,12,19,20,24])


RULES=[
 Rule('confirm','A tracker searches area A and may switch to area B. It starts in state A:search. In A:search, any sighting of B, weak or strong, stores its view as the candidate and gives A:confirm. In A:confirm, a strong sighting from a view different from the stored one with the road visible gives B:committed; every other sighting changes nothing. "road lost" in A:confirm deletes the candidate and gives A:search. In B:committed only the very next event matters: if it is "road lost" the state becomes A:search, otherwise B:committed is permanent; all later events are ignored. Each case is an independent event sequence. Give the final state.',
      tuple(STATES),confirm,draw_confirm,show_confirm),
 Rule('wait','After an alert a navigator waits for a reliable observation. Events are listed in time order with the seconds since the alert. The first reliable observation at 4.0 seconds or earlier gives advance, which is final. If no reliable observation has come by 4.0 seconds inclusive, the result is search, which is final: an observation later than 4.0 seconds cannot change it, but it does show that 4.0 seconds have passed. A weak observation is never reliable; a weak one at exactly 4.0 seconds also ends the wait. If the last listed event is earlier than 4.0 seconds and nothing is final, the state is waiting. Give the state after the last event.',
      ('waiting','advance','search'),wait,draw_wait,lambda c:', '.join(f'{t/10} {kind}' for t,kind in c)),
 Rule('cohort','A pair of records is accepted only if all of this holds: the record names differ, the speaker is the same, the hashes differ, the labels are opposite, both scores are finite numbers, and both records are approved.',
      (True,False),cohort,draw_cohort,show_cohort),
 Rule('paired','Each case lists attempts. Ignore attempts that are not completed. The case is included only if, among the completed attempts, there is exactly one of mode A and exactly one of mode B, both have the same hash, and neither was disrupted.',
      (True,False),paired,draw_paired,lambda c:'; '.join(f"mode {m} {'completed' if done else 'not completed'} hash {h} {'disrupted' if d else 'clean'}" for m,done,h,d in c)),
 Rule('node','A job rents exactly one GPU of a computer and gets an equal share of its RAM and disk: the total divided by the number of GPUs. Check in this order and answer with the first failed check: tier must be secure, otherwise "tier"; price must be at most 0.35, otherwise "price"; the RAM share must be at least 55 GB, otherwise "ram"; the disk share must be at least 100 GB, otherwise "disk". If all pass, answer "ok".',
      ('tier','price','ram','disk','ok'),node,draw_node,lambda c:f'{c[0]} GPUs, total RAM {c[1]} GB, total disk {c[2]} GB, price {c[3]/100:.2f}, tier {c[4]}'),
 Rule('hold','A robot decides whether to go straight or turn. It goes straight only if an old landmark is recognised, and either no current landmark is recognised or the old landmark has strictly more than 1.3 times the points of the current one, and it has been going straight for less than 2.0 seconds. Otherwise it turns.',
      ('straight','turn'),hold,draw_hold,lambda c:f"old landmark {'not recognised' if c[0] is None else str(c[0])+' points'}, current landmark {'not recognised' if c[1] is None else str(c[1])+' points'}, going straight for {c[2]/10} s"),
]


def pick(rule, rnd, used):
    """Six new cases with labels as even as possible, in random order."""
    order=rnd.sample(rule.labels,len(rule.labels)); wanted=[order[i%len(order)] for i in range(CASES)]; cases=[]
    for label in wanted:
        for _ in range(100000):
            case=rule.draw(rnd)
            if rule.decide(case)==label and rule.show(case) not in used: break
        else: raise RuntimeError('no new case for '+rule.id)
        used.add(rule.show(case)); cases.append(case)
    rnd.shuffle(cases)
    return cases


def prompt(rule, cases):
    boolean=rule.labels==(True,False)
    answers='true or false' if boolean else 'one of '+', '.join(json.dumps(x) for x in rule.labels)
    lines='\n'.join(f'{i}. {rule.show(c)}' for i,c in enumerate(cases,1))
    return f'{rule.text}\n\nCases:\n{lines}\n\nFor each case the answer is {answers}. Return only a JSON array of {len(cases)} {"booleans" if boolean else "strings"} in case order, without any explanation or formatting.'


def build(first):
    rnd=random.Random(SEED); tasks=[dict(t) for t in first]
    for rule in RULES:
        used=set()
        for n in range(1,TASKS_PER_RULE+1):
            cases=pick(rule,rnd,used)
            tasks.append({'id':f'{rule.id}_{n}','set':'v2','rule':rule.id,'labels':list(rule.labels),'prompt':prompt(rule,cases),'expected':[rule.decide(c) for c in cases]})
    return tasks


def dump(tasks): return '[\n'+',\n'.join(' '+json.dumps(t) for t in tasks)+'\n]\n'


if __name__=='__main__':
    path=HERE/'tasks.json'
    path.write_text(dump(build([t for t in json.loads(path.read_text()) if t['set']=='v1'])))
