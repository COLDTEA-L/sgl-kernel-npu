import copy
import unittest
from vllm_replay_contract import decisions,step_counts,summarize,SCOPE,ORDER


class Contract(unittest.TestCase):
    def setUp(self):
        self.meta=dict(groups=[dict(call=42,source_tokens=[0,0,0,0,0,927,926,0],tokens=1853),
                               dict(call=43,source_tokens=[512]*8,tokens=4096)])
        self.choose=lambda n,w,c:'MC2' if n<=c else 'ALLTOALL'

    def test_upper_bound_not_a_guessed_capacity(self):
        row=decisions(self.meta,[0],8,self.choose,512)[0]
        self.assertEqual(row['native'],'ALLTOALL');self.assertIsNone(row['capacity'])
        self.assertEqual(row['max_tokens'],927)
        with self.assertRaises(ValueError):decisions(self.meta,[1],8,self.choose,512)
        self.assertEqual(decisions(self.meta,[1],8,self.choose,512,512)[0]['native'],'MC2')
        self.assertEqual(decisions(self.meta,[1],8,self.choose,512,256)[0]['native'],'ALLTOALL')
        with self.assertRaises(ValueError):decisions(self.meta,[0],8,self.choose,512,513)

    def test_round_robin_source_split(self):
        counts=step_counts(self.meta['groups'][0],32)
        self.assertEqual(counts[20:24],[232,232,232,231]);self.assertEqual(sum(counts),1853)
        with self.assertRaises(ValueError):decisions(self.meta,[0],32,self.choose,512)
        self.assertEqual(decisions(self.meta,[0],32,self.choose,512,512)[0]['native'],'MC2')

    def report(self,index,native,direct,multi):
        return dict(scope=SCOPE,status='CORRECT',signature='same',workload=dict(step_index=index,tokens=100),
                    rounds=[dict(backend=b) for b in ORDER],selection=dict(native='ALLTOALL'),
                    timings={b:{s:t for s in ('dispatch','combine','pair','host_pair')}
                             for b,t in [('native',native),('direct',direct),('multipath',multi)]})

    def test_aggregate_and_resume(self):
        a,b=self.report(0,10,12,8),self.report(1,100,120,110)
        result=summarize([a,b],[0,1]);self.assertEqual(result['status'],'COMPLETE')
        self.assertAlmostEqual(result['comparisons']['multipath_vs_native']['pair'],100*(1-118/110))
        self.assertEqual(summarize([a],[0,1])['status'],'PARTIAL')
        for mutate in (lambda x:x.update(signature='different'),lambda x:x.update(scope='raw_matrix'),
                       lambda x:x.update(status='FAILED'),lambda x:x['rounds'].pop(),
                       lambda x:x['timings']['native'].update(pair=float('nan'))):
            bad=copy.deepcopy(b);mutate(bad)
            with self.assertRaises(ValueError):summarize([a,bad],[0,1])
        with self.assertRaises(ValueError):summarize([a,a],[0,1])

    def test_diagnostic_is_not_a_performance_comparison(self):
        a=self.report(0,10,12,8);a['timing_mode']='diagnostic_instrumented'
        self.assertEqual(summarize([a],[0])['comparisons'],{})
        with self.assertRaises(ValueError):summarize([a,self.report(1,10,12,8)],[0,1])


if __name__=='__main__':unittest.main()
