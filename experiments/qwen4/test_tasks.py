"""The reference answers are the measuring stick, so they are checked by hand here."""
import hashlib
import json
import unittest
import make_tasks as m

TASKS=json.loads((m.HERE/'tasks.json').read_text())
YES,NO=True,False


class Tasks(unittest.TestCase):
    def test_file_is_exactly_what_the_rules_give(self):
        self.assertEqual((m.HERE/'tasks.json').read_text(),m.dump(m.build([t for t in TASKS if t['set']=='v1'])))

    def test_v1_prompts_and_labels_are_unchanged(self):
        v1=json.dumps([[t['id'],t['prompt'],t['expected']] for t in TASKS if t['set']=='v1'])
        self.assertEqual(hashlib.sha256(v1.encode()).hexdigest(),'2b80f4556fce666185fb8dd3530ca86dacc4d7ba0d10054c7f6167adca5d619a')

    def test_labels_are_spread_and_cases_do_not_repeat(self):
        for rule in m.RULES:
            mine=[t for t in TASKS if t['rule']==rule.id]; labels=[x for t in mine for x in t['expected']]
            self.assertEqual(len(labels),m.TASKS_PER_RULE*m.CASES)
            counts=[labels.count(x) for x in rule.labels]
            self.assertLessEqual(max(counts)-min(counts),2,rule.id)
            lines=[l.split('. ',1)[1] for t in mine for l in t['prompt'].split('Cases:\n')[1].split('\n\n')[0].split('\n')]
            self.assertEqual(len(set(lines)),len(lines),rule.id)
            self.assertFalse(any(json.dumps(t['expected']) in t['prompt'] for t in mine))

    def check(self, decide, cases):
        for case,label in cases:
            with self.subTest(case=case): self.assertEqual(decide(case),label)

    def test_confirm(self):
        lost,weak,strong=('lost',None,None),('weak',1,None),('strong',2,YES)
        self.check(m.confirm,[
            ((weak,),'A:confirm'),((weak,strong),'B:committed'),((weak,strong,lost),'A:search'),((weak,('weak',2,None)),'A:confirm'),
            ((weak,('strong',1,YES)),'A:confirm'),((weak,('strong',2,NO)),'A:confirm'),((weak,lost,strong),'A:confirm'),
            ((weak,strong,weak,lost),'B:committed'),((lost,),'A:search')])

    def test_wait(self):
        self.check(m.wait,[
            (((10,'weak'),),'waiting'),(((39,'reliable'),),'advance'),(((40,'reliable'),),'advance'),(((40,'weak'),),'search'),
            (((41,'reliable'),),'search'),(((5,'reliable'),(41,'weak')),'advance'),(((5,'weak'),(39,'weak')),'waiting')])

    def test_cohort(self):
        a=dict(id='r1',speaker='s1',hash='h1',label=0,score='0.2',approved=YES); b=dict(id='r2',speaker='s1',hash='h2',label=1,score='0.8',approved=YES)
        self.check(lambda c:m.cohort((a,b|c)),[({},YES),({'id':'r1'},NO),({'speaker':'s2'},NO),({'hash':'h1'},NO),({'label':0},NO),({'score':'NaN'},NO),({'score':'inf'},NO),({'approved':NO},NO)])

    def test_paired(self):
        a,b=('A',YES,'h1',NO),('B',YES,'h1',NO)
        self.check(m.paired,[((a,b),YES),((b,a),YES),((a,('B',YES,'h2',NO)),NO),((a,('B',NO,'h1',NO)),NO),((a,a,b),NO),((a,('B',YES,'h1',YES)),NO),((a,b,('B',NO,'h2',YES)),YES)])

    def test_node(self):
        self.check(m.node,[((1,55,100,35,'secure'),'ok'),((2,62,172,32,'secure'),'ram'),((2,110,199,35,'secure'),'disk'),((1,63,333,36,'secure'),'price'),((4,31,86,41,'spot'),'tier')])

    def test_hold(self):
        self.check(m.hold,[((40,30,0),'straight'),((39,30,0),'turn'),((40,None,19),'straight'),((40,None,20),'turn'),((None,None,0),'turn'),((None,30,0),'turn')])


if __name__=='__main__': unittest.main()
