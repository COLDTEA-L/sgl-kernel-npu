"""Recover per-expert record matrices from EP8 logical token routes.

Matches simulator model.sources(U), placement normalization and expert_splits.
No token replication, destination deduplication, layer aggregation or padding.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def restore(routes, eps=(8, 64), placement64=None, dropped_calls=()):
    eps = tuple(sorted(set(eps)))
    if not eps or any(ep not in (8,16,32,64) for ep in eps):
        raise ValueError('target EP must be 8, 16, 32 or 64')
    placement64 = list(placement64) if placement64 is not None else [e//6 for e in range(384)]
    if (len(placement64)!=384 or any(type(r) is not int or not 0<=r<64 for r in placement64)
            or Counter(placement64)!=Counter({r:6 for r in range(64)})):
        raise ValueError('placement64 must map 384 logical experts to 64 ranks, six experts per rank')
    dropped_calls = set(dropped_calls)
    if any(type(call) is not int or call<0 for call in dropped_calls):
        raise ValueError('dropped_dummy_calls must contain nonnegative integer calls')
    groups, excluded = {}, []
    with Path(routes).open() as stream:
        header = None
        for line_no, line in enumerate(stream,1):
            if not line.strip(): continue
            row = json.loads(line)
            if header is None:
                header=row
                if (not isinstance(header,dict) or header.get('schema')!='ep64-token-routes/v1'
                    or header.get('source_ep')!=8 or header.get('expert_count')!=384
                    or header.get('top_k')!=6 or header.get('expert_ids')!='logical'):
                    raise ValueError('expected EP8, 384 logical experts and top-k 6 header')
                continue
            if not isinstance(row,dict): raise ValueError(f'line {line_no}: record must be an object')
            step,layer,rank,ids=(row.get(k) for k in ('step','layer','source_rank','topk_ids'))
            if (not isinstance(step,str) or not step or type(layer) is not int or layer<0
                or type(rank) is not int or not 0<=rank<8 or not isinstance(ids,list)):
                raise ValueError(f'line {line_no}: invalid step/layer/source_rank/topk_ids')
            match=re.fullmatch(r'ep8tokraw-call-(\d+)',step)
            call=int(match[1]) if match else None
            if dropped_calls and call is None:
                raise ValueError(f'cannot apply call filter to step {step}')
            if call in dropped_calls:
                excluded.append(dict(line=line_no,step=step,layer=layer,rank=rank,reason='dropped_dummy_calls'))
                continue
            key=(step,layer)
            group=groups.setdefault(key,dict(step=step,layer=layer,call=call,source_tokens=[None]*8,
                                            lines=[None]*8,matrices={ep:[0]*(ep*ep) for ep in eps}))
            if group['source_tokens'][rank] is not None:
                raise ValueError(f'line {line_no}: duplicate source rank for {key}')
            group['source_tokens'][rank]=len(ids);group['lines'][rank]=line_no
            for token_index,experts in enumerate(ids):
                if (not isinstance(experts,list) or len(experts)!=6 or
                    any(type(e) is not int or not 0<=e<384 for e in experts) or len(set(experts))!=6):
                    raise ValueError(f'line {line_no} token {token_index}: expected six distinct logical expert IDs')
                for ep in eps:
                    source=rank*(ep//8)+token_index%(ep//8)
                    matrix=group['matrices'][ep]
                    for expert in experts:
                        destination=placement64[expert]//(64//ep)
                        matrix[source*ep+destination]+=1
    if not groups: raise ValueError('no retained route groups')
    output={ep:[] for ep in eps}; provenance=[]
    for index,group in enumerate(groups.values()):
        tokens=group['source_tokens']
        if any(n is None for n in tokens):
            raise ValueError(f"{group['step']}: missing rank record; explicit empty list is required")
        for ep,matrix in group['matrices'].items():
            factor=ep//8
            for source in range(ep):
                n=tokens[source//factor];slot=source%factor
                expected_tokens=n//factor+int(slot<n%factor)
                if sum(matrix[source*ep:(source+1)*ep])!=expected_tokens*6:
                    raise AssertionError('source record conservation failed')
            if max(matrix,default=0)>0xffffffff: raise ValueError('matrix element exceeds uint32')
            if sum(matrix)!=6*sum(tokens): raise AssertionError('total record conservation failed')
            output[ep].append(matrix)
        if 8 in eps:
            baseline=group['matrices'][8]
            for ep,matrix in group['matrices'].items():
                folded=[0]*64;factor=ep//8
                for src in range(ep):
                    for dst in range(ep): folded[(src//factor)*8+dst//factor]+=matrix[src*ep+dst]
                if folded!=baseline: raise AssertionError('EP block collapse differs from EP8')
        provenance.append(dict(index=index,step=group['step'],layer=group['layer'],call=group['call'],
                               source_lines=group['lines'],source_tokens=tokens,
                               tokens=sum(tokens),records=6*sum(tokens)))
    return output,dict(input_header=header,groups=provenance,excluded_records=excluded,
                       dropped_dummy_calls=sorted(dropped_calls),placement64=placement64)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--routes',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--dataset',required=True)
    p.add_argument('--dataset-evidence',required=True)
    p.add_argument('--ep',type=int,nargs='+',default=[8,64])
    p.add_argument('--placement64',type=Path)
    p.add_argument('--manifest',type=Path,help='optional source manifest; ONLY dropped_dummy_calls used, never ntok')
    args=p.parse_args()
    placement=json.loads(args.placement64.read_text()) if args.placement64 else None
    manifest=json.loads(args.manifest.read_text()) if args.manifest else {}
    matrices,meta=restore(args.routes,args.ep,placement,manifest.get('dropped_dummy_calls',[]))
    args.out_dir.mkdir(parents=True,exist_ok=True)
    meta.update(schema='hep-route-matrix-recovery/v1',dataset=args.dataset,dataset_evidence=args.dataset_evidence,
                source_routes=dict(path=str(args.routes),sha256=sha256(args.routes)),
                generator_sha256=sha256(__file__),matrix_count=len(meta['groups']),
                tokens_total=sum(g['tokens'] for g in meta['groups']),
                records_total=sum(g['records'] for g in meta['groups']),
                source_mapping='source_rank*(EP/8) + token_index_within_source_and_call % (EP/8)',
                destination_mapping='placement64[logical_expert] // (64/EP)',
                count_semantics='per-expert records, including self and repeated destination ranks',
                workload_scale=1,replication=False,destination_dedup=False,
                warmup_filter='manifest dropped_dummy_calls' if args.manifest else 'input as supplied; no additional filtering',
                source_manifest_sha256=sha256(args.manifest) if args.manifest else None,
                placement_source=str(args.placement64) if args.placement64 else 'simulator default expert_id // 6',
                files={})
    for ep,rows in matrices.items():
        name=f'steps_ep{ep}.json';target=args.out_dir/name
        target.write_text(json.dumps(rows,separators=(',',':'))+'\n')
        meta['files'][name]=dict(sha256=sha256(target),ep=ep,matrices=len(rows),records=sum(map(sum,rows)))
    (args.out_dir/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps({k:meta[k] for k in ('dataset','matrix_count','tokens_total','records_total','files')},indent=2))


if __name__=='__main__': main()
