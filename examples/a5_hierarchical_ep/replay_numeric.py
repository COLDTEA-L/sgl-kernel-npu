"""Untimed token- and expert-dependent BF16 reduction probe."""

def probe_values(source_ids,expert_ids,columns):
    import torch
    modulus=257+(torch.arange(len(columns))%2)*6
    integer=(source_ids[:,None]*17+expert_ids[:,None]*19+columns[None,:]*13)%modulus[None,:]
    return ((integer-128).float()/113).to(torch.bfloat16)


def expected_probe(replay,rank,token_bound,columns,weights):
    import torch
    experts=torch.tensor(replay['logical_experts'][rank],dtype=torch.int64).reshape(-1,6)
    source=(rank*token_bound+torch.arange(len(experts))).repeat_interleave(6)
    values=probe_values(source,experts.reshape(-1),columns).reshape(len(experts),6,len(columns))
    terms=values.float()*weights[:,:,None]
    return terms.sum(1),terms.abs().sum(1)


def check_probe(output,columns,expected,absolute_sum):
    import torch
    if output.dtype!=torch.bfloat16 or output.shape[0]!=expected.shape[0]:
        raise RuntimeError('nontrivial Combine output contract mismatch')
    actual=output.index_select(1,columns.to(output.device)).cpu().float()
    # Cover the documented BF16 partial-sum rounding points, not FP8 wire
    # quantization. Report actual errors instead of claiming bitwise equality.
    bound=(absolute_sum*(4/256)).clamp_min(1e-4)
    error=(actual-expected).abs()
    if not torch.isfinite(actual).all() or (error>bound).any():
        raise RuntimeError('token-dependent weighted BF16 Combine exceeds numerical error bound')
    return dict(max_abs_error=float(error.max()) if error.numel() else 0.,
                max_allowed_error=float(bound.max()) if bound.numel() else 0.,
                columns=len(columns),bound='max(1e-4, 4/256 * sum(abs(weighted BF16 inputs)))')
