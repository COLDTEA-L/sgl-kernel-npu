import json
import tempfile
import unittest
from pathlib import Path
from traffic_matrix import (load_matrix_steps, step_stats, record_layout,
                            build_payload, expected_receive, summarize_runs)

class MatrixTools(unittest.TestCase):
    def test_parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'steps.json'
            for data in ([], [[0]*3], [[True,0,0,0]], [[-1,0,0,0]], [[2**32,0,0,0]], [[0]*4,[0]*9]):
                p.write_text(json.dumps(data))
                with self.assertRaises(ValueError): load_matrix_steps(p)
            p.write_text(json.dumps([[0,1,2,0]]))
            self.assertEqual(load_matrix_steps(p), [[0,1,2,0]])
        with self.assertRaises(ValueError): step_stats([0]*64, 2)

    def test_full_byte_oracle_and_offsets(self):
        world=3;matrix=[0,0,0, 2,1,3, 1,0,2]
        st=step_stats(matrix,world)
        self.assertEqual(st['rows'],[0,6,3]);self.assertEqual(st['cols'],[3,1,5])
        for stride in (64,320,5312):
            sends=[build_payload(matrix[s*world:(s+1)*world],stride,17,s) for s in range(world)]
            for d in range(world):
                actual=bytearray()
                for s in range(world):
                    start=sum(matrix[s*world:s*world+d])*stride
                    actual+=sends[s][start:start+matrix[s*world+d]*stride]
                expected=expected_receive(matrix,world,d,stride,17)
                self.assertEqual(actual,expected)
                if actual:
                    actual[-1]^=1;self.assertNotEqual(actual,expected)
                    self.assertNotEqual(expected,expected_receive(matrix,world,d,stride,18))
        self.assertEqual(expected_receive([0]*9,3,1,64,1),b'')

    def test_widths(self):
        self.assertEqual(record_layout('bf16',5120)['record_bytes'],10240)
        self.assertEqual(record_layout('mxfp8',5120)['record_bytes'],5312)
        self.assertEqual(record_layout('mxfp8',5120)['logical_scale_bytes'],160)
        self.assertEqual(record_layout('bf16',256)['record_bytes'],512)
        with self.assertRaises(ValueError): record_layout('mxfp8',5120,288)

    def test_slowest_rank_abba(self):
        ranks=[]
        for rank in range(2):
            runs=[]
            for i,policy in enumerate(('direct','multipath','multipath','direct')):
                latency=(100 if policy=='direct' else 80) if rank else 1
                runs.append(dict(step=0,round=i,policy=policy,samples=[[latency,latency+1]]*3,alternate_bytes=0))
            ranks.append(runs)
        _,comparisons=summarize_runs(ranks)
        self.assertAlmostEqual(comparisons[0]['reduction_pct'],20)

    def test_planner_ablation_deltas(self):
        policies=('direct','plan_only','multipath','multipath','plan_only','direct')
        ranks=[]
        for rank in range(2):
            runs=[]
            for i,policy in enumerate(policies):
                # Planner costs 30us; routing saves 10us; net regression 20us.
                latency={'direct':100, 'plan_only':130, 'multipath':120}[policy] if rank else 1
                runs.append(dict(step=40,round=i,policy=policy,
                    samples=[[latency,latency+2]]*3,alternate_bytes=14 if rank and policy=='multipath' else 0,
                    planned_alternate_bytes=14 if rank and policy!='direct' else 0))
            ranks.append(runs)
        aggregate,comparisons=summarize_runs(ranks)
        c=comparisons[0]
        self.assertEqual(c['planner_increment_us'],30)
        self.assertEqual(c['routing_increment_us'],-10)
        self.assertEqual(c['net_increment_us'],20)
        self.assertEqual(c['host_planner_increment_us'],30)
        self.assertEqual(c['host_routing_increment_us'],-10)
        self.assertEqual(c['host_net_increment_us'],20)
        self.assertAlmostEqual(c['reduction_pct'],-20)
        self.assertEqual([r['alternate_bytes'] for r in aggregate],[0,0,14,14,0,0])
        self.assertEqual([r['planned_alternate_bytes'] for r in aggregate],[0,14,14,14,14,0])
        self.assertTrue(all(r['traffic_scope']=='sum_all_ranks' for r in aggregate))
        ranks[1][2]['policy']='plan_only'
        with self.assertRaises(ValueError): summarize_runs(ranks)

if __name__=='__main__':
    unittest.main()
