import unittest
import json
import io
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
import torch
from replay_numeric import probe_values,expected_probe,check_probe,ProbeMismatch


class Numeric(unittest.TestCase):
    def test_hierarchical_rounding_and_token_swap(self):
        columns=torch.arange(33);experts=torch.tensor([[0,12,100,200,300,383]]*3)
        replay=dict(logical_experts=[experts.tolist()]);weights=(torch.arange(1,7).float()/32)[None,:].expand(3,6)
        expected,absolute=expected_probe(replay,0,3151,columns,weights)
        values=probe_values(torch.arange(3).repeat_interleave(6),experts.reshape(-1),columns).reshape(3,6,33).float()
        rows=[]
        for t in range(3):
            by_rank={}
            for k in range(6):by_rank.setdefault(int(experts[t,k])//12,[]).append(values[t,k]*weights[t,k])
            by_node={}
            for rank,terms in by_rank.items():by_node.setdefault(rank//8,[]).append(torch.stack(terms).sum(0).to(torch.bfloat16).float())
            partial=[torch.stack(terms).sum(0).to(torch.bfloat16).float() for terms in by_node.values()]
            rows.append(torch.stack(partial).sum(0).to(torch.bfloat16))
        actual=torch.stack(rows);check_probe(actual,columns,expected,absolute)
        with self.assertRaises(RuntimeError):check_probe(actual.flip(0),columns,expected,absolute)
        bad=actual.clone();bad[0,0]=float('nan')
        with self.assertRaises(RuntimeError):check_probe(bad,columns,expected,absolute)

    def test_empty(self):
        columns=torch.arange(33)
        expected,absolute=expected_probe(dict(logical_experts=[[]]),0,3151,columns,torch.empty(0,6))
        result=check_probe(torch.empty(0,64,dtype=torch.bfloat16),columns,expected,absolute)
        self.assertEqual(result['max_abs_error'],0)

    def test_failure_details_preserve_bound(self):
        columns=torch.tensor([1,7]);actual=torch.zeros((2,8),dtype=torch.bfloat16)
        expected=torch.zeros(2,2);absolute=torch.zeros(2,2)
        actual[1,7]=.5
        with self.assertRaises(ProbeMismatch) as caught:check_probe(actual,columns,expected,absolute)
        detail=caught.exception.details
        self.assertEqual(detail['failed_elements'],1)
        self.assertEqual(detail['examples'][0]['token'],1)
        self.assertEqual(detail['examples'][0]['column'],7)
        self.assertAlmostEqual(detail['examples'][0]['bound'],1e-4)
        self.assertFalse(detail['dispatch_quantization_in_probe'])
        actual[1,7]=float('nan')
        with self.assertRaises(ProbeMismatch) as caught:check_probe(actual,columns,expected,absolute)
        self.assertEqual(caught.exception.details['nonfinite_elements'],1)
        json.dumps(caught.exception.details,allow_nan=False)

    def test_collective_failure_attribution(self):
        from benchmark_moe_replay import collective_probe
        class FakeDist:
            @staticmethod
            def get_world_size():return 2
            @staticmethod
            def get_rank():return 0
            @staticmethod
            def all_gather_object(target,local):target[:]=[local,None]
        context=dict(rank=0,step=243,call=285,round=4,backend='direct',dtype='mxfp8',sequence_before=343)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);output=torch.ones((1,8),dtype=torch.bfloat16)
            with redirect_stdout(io.StringIO()),self.assertRaisesRegex(RuntimeError,'MOE_REPLAY_PROBE_FAILED'):
                collective_probe(output,torch.tensor([7]),torch.zeros(1,1),torch.ones(1,1),context,path,FakeDist)
            aggregate=json.loads((path/'failure.json').read_text())
            self.assertEqual(aggregate['status'],'FAILED')
            self.assertEqual(aggregate['failures'][0]['round'],4)
            self.assertEqual(aggregate['failures'][0]['backend'],'direct')
            self.assertTrue((path/'failure_step_0243_round_4_rank_0.json').exists())
            self.assertEqual(list(path.glob('step_*.json')),[])


if __name__=='__main__':unittest.main()
