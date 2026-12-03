import unittest
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from moe_stage_timing import decode_record, STAGES, main, NativeBridgeTrace
from native_replay_adapter import NativeStageHooks


class StageTimingTest(unittest.TestCase):
    def record(self):
        return list(range(100,270,10))+[1]+[0]*14

    def test_partition_and_frequency(self):
        result=decode_record(self.record())
        self.assertEqual(sum(result['ticks'].values()),result['total_ticks'])
        self.assertAlmostEqual(sum(result['percent_of_this_core'].values()),100)
        self.assertNotIn('us',result)
        self.assertEqual(decode_record(self.record(),10e6)['us']['prepare_primary'],1)
        self.assertEqual(len(STAGES),16)

    def test_incomplete_and_nonmonotonic(self):
        for index,value in ((17,0),(8,0),(0,0)):
            record=self.record();record[index]=value
            with self.assertRaises(ValueError):decode_record(record)
        for hz in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):decode_record(self.record(),hz)

    def test_exchange_detail_and_enclosure(self):
        record=self.record();record[18:25]=list(range(152,159));record[25:32]=list(range(212,219))
        decoded=decode_record(record)
        for name in ('primary','secondary'):
            detail=decoded['exchange_details'][name]
            self.assertEqual(sum(detail['ticks'].values()),6)
            self.assertEqual(detail['outer_interval_ticks'],10)
            self.assertNotIn('us',detail)
        self.assertEqual(decode_record(record,1e6)['exchange_details']['primary']['us']['plan'],1)
        record[24]=161
        with self.assertRaisesRegex(ValueError,'exchange substage'):decode_record(record)

    def test_skipped_single_group_phases(self):
        dispatch=self.record();dispatch[1:7]=[dispatch[0]]*6
        dispatch[25:32]=list(range(212,219))
        decoded=decode_record(dispatch)
        self.assertEqual(set(decoded['exchange_details']),{'secondary'})
        self.assertTrue(all(decoded['ticks'][name]==0 for name in STAGES[:6]))
        combine=self.record();combine[7:13]=[combine[6]]*6
        combine[18:25]=list(range(152,159))
        decoded=decode_record(combine)
        self.assertEqual(set(decoded['exchange_details']),{'primary'})
        self.assertTrue(all(decoded['ticks'][name]==0 for name in STAGES[6:12]))

    def test_native_hooks_call_original_methods_once(self):
        calls=[];marks=[];result=object()
        class Trace:
            def mark(self,key):marks.append(key)
        class Original:
            def _dispatch_preprocess(self,*args,**kwargs):calls.append(('dp',args,kwargs));return result
            def _dispatch_postprocess(self,*args,**kwargs):calls.append(('do',args,kwargs));return result
            def _combine_preprocess(self,*args,**kwargs):calls.append(('cp',args,kwargs));return result
            def _combine_postprocess(self,*args,**kwargs):calls.append(('co',args,kwargs));return result
        class Instrumented(NativeStageHooks,Original):replay_stage_trace=Trace()
        obj=Instrumented()
        for method in ('_dispatch_preprocess','_dispatch_postprocess','_combine_preprocess','_combine_postprocess'):
            self.assertIs(getattr(obj,method)(7,sentinel=result),result)
        self.assertEqual([c[0] for c in calls],['dp','do','cp','co'])
        self.assertTrue(all(c[1]==(7,) and c[2]['sentinel'] is result for c in calls))
        self.assertEqual(tuple(marks),NativeBridgeTrace.NAMES)

    def test_report_keeps_cores_separate(self):
        sample=dict(device={op:[self.record(),self.record()] for op in ('dispatch','combine')},bridge={})
        report=dict(status='CORRECT',timing_mode='diagnostic_instrumented',workload=dict(step_index=243),
                    identity=dict(config=dict(iterations=1,dispatch_aiv=2,combine_aiv=2)),
                    rounds=[dict(backend='direct',ranks=[dict(stage_samples=[sample])])])
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'step.json';out=Path(directory)/'stages.json'
            source.write_text(json.dumps(report))
            with patch('sys.argv',['moe_stage_timing.py',str(source),'--output',str(out)]),contextlib.redirect_stdout(io.StringIO()):
                main()
            result=json.loads(out.read_text())
            self.assertEqual(len(result['cases']),2)
            self.assertEqual([c['total_ticks'] for c in result['cases'][0]['cores']],[160,160])
            self.assertIsNone(result['syscnt_hz'])
            report['rounds'].append(dict(backend='native',ranks=[dict(stage_samples=[dict(native_bridge=dict(pure_link_time=False))])]))
            source.write_text(json.dumps(report))
            with patch('sys.argv',['moe_stage_timing.py',str(source),'--output',str(out)]),contextlib.redirect_stdout(io.StringIO()):main()
            self.assertEqual(len(json.loads(out.read_text())['native_cases']),1)
            report['rounds'][0]['ranks'][0]['stage_samples']=[]
            source.write_text(json.dumps(report))
            with patch('sys.argv',['moe_stage_timing.py',str(source),'--output',str(out)]),self.assertRaises(ValueError):
                main()


if __name__=='__main__':unittest.main()
