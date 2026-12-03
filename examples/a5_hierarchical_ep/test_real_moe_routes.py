import copy
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from real_moe_routes import pack_source, load_step, sha256, audit
from restore_route_matrices import restore
from real_moe_suite import summarize, SCOPE


class Routes(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.source=self.root/'routes.jsonl';self.archive=self.root/'routes.zip'
        lines=[dict(schema='ep64-token-routes/v1',source_ep=8,expert_count=384,top_k=6,expert_ids='logical')]
        for call in (42,43):
            for rank in range(8):
                rows=[[0,1,48,49,96,97],[2,3,50,51,98,99]] if rank==5 and call==42 else []
                lines.append(dict(step=f'ep8tokraw-call-{call:06d}',layer=0,source_rank=rank,topk_ids=rows))
        self.source.write_text('\n'.join(json.dumps(r) for r in lines)+'\n')
        matrices,meta=restore(self.source,eps=(8,32,64));files={}
        for ep,values in matrices.items():
            name=f'steps_ep{ep}.json';file=self.root/name;file.write_text(json.dumps(values))
            files[name]=dict(sha256=sha256(file))
        provenance=dict(source_routes=dict(sha256=sha256(self.source)),placement64=meta['placement64'],
            dropped_dummy_calls=[],dataset='test',files=files,source_mapping='round-robin',destination_mapping='contiguous')
        (self.root/'provenance.json').write_text(json.dumps(provenance))
        pack_source(self.source,self.root,self.archive)

    def test_roundtrip_and_capacity(self):
        r=load_step(self.archive,0,8)
        self.assertEqual(r['local_tokens'],[0,0,0,0,0,2,0,0])
        self.assertEqual(r['logical_experts'][5],[[0,1,48,49,96,97],[2,3,50,51,98,99]])
        self.assertEqual(r['matrix'][40:48],[4,4,4,0,0,0,0,0])
        self.assertEqual(r['capacity'],6)
        self.assertEqual(r['bounds']['expand_send'][5],6)
        remote=load_step(self.archive,0,8,4)
        self.assertEqual(remote['bounds']['primary_recv'][0],2)
        self.assertEqual(remote['bounds']['expand_send'][0],6)
        self.assertEqual(remote['capacity'],6)
        for ep in (16,32,64):
            r=load_step(self.archive,0,ep)
            self.assertEqual(r['local_tokens'][5*(ep//8):5*(ep//8)+2],[1,1])
            self.assertEqual(sum(r['matrix']),12)
        audit(self.archive,self.root)

    def test_empty_and_bounds(self):
        r=load_step(self.archive,1,8)
        self.assertEqual(sum(r['local_tokens']),0);self.assertEqual(r['capacity'],1)
        self.assertEqual(r['token_bound'],1);self.assertEqual(sum(r['matrix']),0)
        for index,world in ((-1,8),(2,8),(0,7)):
            with self.assertRaises(ValueError):load_step(self.archive,index,world)

    def test_integrity_and_determinism(self):
        other=self.root/'other.zip';pack_source(self.source,self.root,other)
        self.assertEqual(sha256(other),sha256(self.archive))
        with zipfile.ZipFile(other) as z:items={n:z.read(n) for n in z.namelist()}
        items['0000.bin']=b'\0'*len(items['0000.bin'])
        with zipfile.ZipFile(other,'w') as z:
            for name,value in items.items():z.writestr(name,value)
        with self.assertRaises(ValueError):load_step(other,0,8)

    def test_summary_weights_and_partial(self):
        def report(i,a,b):
            return dict(scope=SCOPE,status='MEASURED',suite_signature='same',config=dict(iterations=1),
                correctness='payload_scales_expert_multiplicity_and_exact_weighted_combine',
                workload=dict(step_index=i,world=8,tokens=10),
                runs=[dict(policy=p,ranks=[dict(samples=[[1,2,3,4]]) for _ in range(8)],alternate_flows=0)
                      for p in ('direct','multipath','multipath','direct')],
                comparison={s:dict(direct_p50_us=a,multipath_p50_us=b,latency_reduction_pct=100*(1-b/a))
                            for s in ('dispatch','combine','pair','host_pair')})
        a,b=report(0,10,5),report(1,100,110)
        summary=summarize([a,b],[0,1]);self.assertEqual(summary['status'],'COMPLETE')
        self.assertAlmostEqual(summary['comparison']['pair']['latency_reduction_pct'],100*(1-115/110))
        self.assertEqual(summarize([a],[0,1])['status'],'PARTIAL')
        bad=copy.deepcopy(b);bad['suite_signature']='different'
        with self.assertRaises(ValueError):summarize([a,bad],[0,1])
        with self.assertRaises(ValueError):summarize([a,a],[0,1])


if __name__=='__main__':unittest.main()
