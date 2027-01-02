"""Checks gp_tasks.json without Game Pilot. Code answers are computed again from the prompt itself."""
import collections
import itertools
import json
import re
import unittest
import bench
import make_gp_review as single
import make_gp_tasks as m

DATA=json.loads((m.HERE/'gp_tasks.json').read_text()); TASKS=DATA['tasks']
KINDS={'gp_review':(8,3),'gp_decide':(4,6),'gp_journal':(4,6),'gp_notes':(4,6)}


def fragments(task): return re.split(r'^### Fragment \d+\n',task['prompt'],flags=re.M)[1:]


class GamePilotTasks(unittest.TestCase):
    def of(self,rule): return [t for t in TASKS if t['rule']==rule]

    def test_every_task_fits_the_benchmark(self):
        self.assertEqual([t['id'] for t in TASKS],[f'{k}_{n}' for k,(count,_) in KINDS.items() for n in range(1,count+1)])
        for t in TASKS:
            with self.subTest(t['id']):
                self.assertEqual((t['set'],len(t['expected'])),('gp',KINDS[t['rule']][1])); self.assertLessEqual(set(t['expected']),set(t['labels']))
                self.assertTrue(bench.grade(t,json.dumps(t['expected']))['pass'])
                self.assertEqual(bench.answer_schema(t)['minItems'],len(t['expected']))
                # Counted with the Qwen3 tokenizer: at most 2044 tokens. Context 16384 minus reasoning and answer leaves 3584.
                self.assertLess(len(t['prompt']),11000)
                self.assertNotIn(json.dumps(t['expected']),t['prompt'])

    def test_a_constant_answer_is_no_good(self):
        for rule in KINDS:
            counts=collections.Counter(x for t in self.of(rule) for x in t['expected'])
            self.assertLessEqual(max(counts.values()),sum(counts.values())/2,rule)

    def test_review_answers_do_not_follow_from_their_place(self):
        tasks=self.of('gp_review'); rows=[tuple(t['expected']) for t in tasks]
        self.assertEqual(sorted(rows),sorted(itertools.product((True,False),repeat=3)))  # so each place is half true, and two answers never give the third
        needs=[{f.split('\n')[0] for f in fragments(t)} for t in tasks]
        for a,b in itertools.combinations(needs,2): self.assertLess(len(a&b),2)
        self.assertEqual({len(n) for n in needs},{3})

    def test_program_answers_follow_from_the_shown_code(self):
        for t in self.of('gp_decide')+self.of('gp_journal'):
            code=re.search(r'```python\n(.*?)\n```',t['prompt'],re.S).group(1); scope={'__name__':'task'}; exec(code,scope)
            cases=re.findall(r'^\d+\. (.*)$',t['prompt'].split('each expression:\n')[1],re.M)
            self.assertEqual([eval(c,scope) for c in cases],t['expected'],t['id'])

    def test_each_fix_is_shown_before_and_after(self):
        seen=collections.defaultdict(dict)
        for t in self.of('gp_review'):
            for text,good in zip(fragments(t),t['expected']):
                need,code=text.split('```python\n'); seen[need][good]=code
        self.assertEqual(len(seen),len(m.FIXES))
        for need,versions in seen.items(): self.assertEqual(len(versions),2,need); self.assertNotEqual(versions[True],versions[False])
        self.assertEqual([(r['fix'],r['commit'],r['test'],r['before'],r['after']) for r in DATA['receipts']],[(f.id,f.commit,f.test,False,True) for f in m.FIXES])
        for t in self.of('gp_review'): self.assertNotIn('#',re.sub(r'^### Fragment \d+$','',t['prompt'],flags=re.M))  # a comment would give the fix away

    def test_single_reviews_are_the_same_fragments(self):
        data=json.loads((m.HERE/'gp_review.json').read_text()); self.assertEqual((m.HERE/'gp_review.json').read_text(),single.dump(single.build()))
        known={f'{t["id"]}, fragment {n}':(text,good) for t in self.of('gp_review') for n,(text,good) in enumerate(zip(single.fragments(t),t['expected']),1)}
        self.assertEqual((len(data['tasks']),sorted(data['origin'].values())),(24,sorted(known)))
        for t in data['tasks']:
            text,good=known[data['origin'][t['id']]]; self.assertEqual(t['expected'],[good]); self.assertEqual(t['prompt'],f'{single.HEAD}\n\n{text}\n\n{single.TAIL}')
            self.assertEqual((text.count('Requirement: '),text.count('```')),(1,2)); self.assertTrue(text.endswith('```')); self.assertTrue(bench.grade(t,json.dumps(t['expected']))['pass'])
        self.assertEqual(sum(t['expected'][0] for t in data['tasks']),12)

    def test_notes_answers_are_the_written_ones(self):
        for t,(_,claims) in zip(self.of('gp_notes'),m.NOTES):
            self.assertEqual(t['expected'],[c.answer for c in claims]); self.assertTrue(all(c.why for c in claims))
            self.assertEqual(re.findall(r'^\d+\. (.*)$',t['prompt'].split('Утверждения:\n')[1],re.M),[c.text for c in claims])

    def test_shortening_never_loses_a_part_silently(self):
        text='def f(a):\n    b = 1  # secret\n    c = 2\n    d = 3\n    return d\n'
        self.assertEqual(m.excerpt(text,m.Part('',('f',),('d = 3','return'))),'def f(a):\n    ...\n    d = 3\n    return d')
        with self.assertRaises(AssertionError): m.excerpt(text,m.Part('',('f',),('d = 3','missing')))


if __name__=='__main__': unittest.main()
