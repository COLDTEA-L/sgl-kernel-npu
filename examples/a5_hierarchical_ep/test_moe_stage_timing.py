import unittest
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from moe_stage_timing import decode_record, STAGES, main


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
            report['rounds'][0]['ranks'][0]['stage_samples']=[]
            source.write_text(json.dumps(report))
            with patch('sys.argv',['moe_stage_timing.py',str(source),'--output',str(out)]),self.assertRaises(ValueError):
                main()


if __name__=='__main__':unittest.main()
