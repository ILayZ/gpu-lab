"""Builds gp_review.json from gp_tasks.json: the same code fragments, one per request.

In run 53265501602 two of eight reviews with three fragments each used up the
reasoning limit without an answer. One fragment per request shows whether that
came from the size of the task. Requirements, code and answers stay the same.

    python make_gp_review.py [--check]
"""
import json
from pathlib import Path
import random
import re
import sys

HERE=Path(__file__).resolve().parent
SEED=20270102
HEAD='You review Python code of a bot that plays a 3D game from screenshots. Below is one fragment from some version of the project. "..." marks omitted code that does not matter here. Decide whether this code meets its requirement: true or false.'
TAIL='Return only a JSON array with this one boolean, without any explanation or formatting.'


def fragments(task):
    body=task['prompt'].rsplit('\n\nReturn only a JSON array',1)[0]
    return [x.strip() for x in re.split(r'^### Fragment \d+\n',body,flags=re.M)[1:]]


def build():
    rows=[(text,good,f'{task["id"]}, fragment {n}') for task in json.loads((HERE/'gp_tasks.json').read_text())['tasks'] if task['rule']=='gp_review'
          for n,(text,good) in enumerate(zip(fragments(task),task['expected'],strict=True),1)]
    random.Random(SEED).shuffle(rows)
    tasks=[{'id':f'gp_review_one_{n}','set':'gp1','rule':'gp_review_one','labels':[True,False],'prompt':f'{HEAD}\n\n{text}\n\n{TAIL}','expected':[good]} for n,(text,good,_) in enumerate(rows,1)]
    return {'source':'gp_tasks.json','origin':{t['id']:origin for t,(_,_,origin) in zip(tasks,rows)},'tasks':tasks}


def dump(data):
    tasks=',\n'.join('  '+json.dumps(t,ensure_ascii=False) for t in data['tasks'])
    return f'{{\n "source": {json.dumps(data["source"])},\n "origin": {json.dumps(data["origin"])},\n "tasks": [\n{tasks}\n ]\n}}\n'


if __name__=='__main__':
    path,text=HERE/'gp_review.json',dump(build())
    if '--check' in sys.argv: sys.exit(0 if path.read_text()==text else 'gp_review.json differs from gp_tasks.json')
    path.write_text(text)
