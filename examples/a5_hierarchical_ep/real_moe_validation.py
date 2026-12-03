"""Untimed independent correctness checks for real-route full operators."""
from collections import Counter
from moe_baseline_report import row_hashes


def input_inventory(x, scales):
    return row_hashes(x.view(__import__('torch').uint8).cpu().numpy(),
                      scales.cpu().numpy() if scales is not None else None)


def check_dispatch(replay, rank, world, output, ids, count, scales, source_hashes):
    import torch
    n=int(count.item())
    if not 0<=n<=output.shape[0]: raise RuntimeError(f'invalid expert count {n}')
    expert_ids=ids[:n].cpu().tolist()
    actual=input_inventory(output[:n],scales[:n] if scales is not None else None)
    expected=Counter((replay['experts'][src][t][k],source_hashes[src][t])
                     for src,tokens in enumerate(replay['routes']) for t,dests in enumerate(tokens)
                     for k,dst in enumerate(dests) if dst==rank)
    if Counter(zip(expert_ids,actual))!=expected:
        raise RuntimeError(f'real dispatch payload/scales/expert multiplicity mismatch rank={rank}')
    # Binary fractions make all six weighted terms and intermediate BF16 sums
    # exact (<=147/256). No tolerance conceals a missing or misweighted record.
    values=torch.tensor([((rank*(384//world)+e)%7+1)*.125 for e in expert_ids],dtype=torch.bfloat16)
    return n,values


def expected_combine(replay,rank,world,weights):
    import torch
    r=torch.tensor(replay['routes'][rank],dtype=torch.int64).reshape(-1,6)
    e=torch.tensor(replay['experts'][rank],dtype=torch.int64).reshape(-1,6)
    values=((r*(384//world)+e)%7+1).float()*.125
    return (values*weights).sum(-1).to(torch.bfloat16)


def check_combine(output, expected):
    import torch
    torch.testing.assert_close(output.cpu(),expected[:,None].expand_as(output),rtol=0,atol=0)
