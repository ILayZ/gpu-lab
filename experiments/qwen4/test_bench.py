import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import bench


class Response(io.BytesIO):
    pass


class ContractSmoke(unittest.TestCase):
    def test_strict_scoring(self):
        task=bench.TASKS[2]
        self.assertEqual(bench.score(task,json.dumps(task['expected'])),(True,6))
        self.assertEqual(bench.score(task,'[1,0,0,0,0,0]'),(False,0))
        self.assertEqual(bench.score(task,'```json\n[]\n```'),(False,0))

    def test_stream_entry_point(self):
        task=bench.TASKS[0]; text=json.dumps(task['expected'])
        rows=[{'content':text[:8],'stop':False},{'content':text[8:],'stop':False},{'stop':True,'timings':{'prompt_n':100,'predicted_n':32,'predicted_per_second':40,'prompt_per_second':300}}]
        raw=b''.join(b'data: '+json.dumps(x).encode()+b'\n\n' for x in rows)
        with patch.object(bench,'call',side_effect=[Response(b'{"prompt":"templated"}'),Response(raw)]):
            row=bench.complete(task,0)
        self.assertTrue(row['pass']); self.assertEqual(row['output_tokens'],32)

    def test_report_and_mutations(self):
        rows=[]
        for repeat in range(2):
            for task in bench.TASKS:
                rows.append(dict(id=task['id'],repeat=repeat,response=json.dumps(task['expected']),**{'pass':True},correct=len(task['expected']),total=len(task['expected']),ttft_s=.1,elapsed_s=1,prompt_tokens=100,cache_tokens=0,output_tokens=20,decode_tps=40,prompt_tps=300))
        r={'model_revision':bench.PINS['model_revision'],'llama_commit':bench.PINS['llama_commit'],'tasks_sha256':bench.sha(bench.HERE/'tasks.json'),'device':'cuda','context':4096,'speculation':'none','lazy_mode':'auto','weights_verified':True,'download_s':120,'load_s':50,'probe_bytes_per_s':1e8,'offloaded_layers':10,'rows':rows,'passed':8}
        bench.validate_report(json.dumps(r).encode())
        for field,value in [('device','cpu'),('offloaded_layers',0),('passed',7),('download_s',0)]:
            with self.assertRaises(RuntimeError): bench.validate_report(json.dumps(r|{field:value}).encode())
        r['rows'][0]['correct']=0
        with self.assertRaises(RuntimeError): bench.validate_report(json.dumps(r).encode())

if __name__=='__main__': unittest.main()
