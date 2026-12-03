import unittest
import torch
from replay_numeric import probe_values,expected_probe,check_probe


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


if __name__=='__main__':unittest.main()
