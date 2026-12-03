"""Lossless token routes for full MoE replay; matrices are an audit, not inputs
fabricated into independent tokens. CPU-only; no numpy/NPU dependency.
"""
import argparse
from array import array
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import zipfile

SCHEMA = 'hep-real-moe-routes/v1'
DEFAULT_ARCHIVE = Path(__file__).parent/'fixtures/f3long_mooncake_256/token_routes.zip'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pack_source(source, fixture_dir, output):
    from restore_route_matrices import restore
    fixture_dir = Path(fixture_dir)
    provenance = json.loads((fixture_dir/'provenance.json').read_text())
    if sha256(source) != provenance['source_routes']['sha256']:
        raise ValueError('token source does not match committed matrix provenance')
    matrices, meta = restore(source, eps=(8,32,64), placement64=provenance['placement64'],
                             dropped_calls=provenance['dropped_dummy_calls'])
    for ep in matrices:
        if matrices[ep] != json.loads((fixture_dir/f'steps_ep{ep}.json').read_text()):
            raise ValueError(f'EP{ep} matrix mismatch')
    groups = {(g['step'],g['layer']): [None]*8 for g in meta['groups']}
    with Path(source).open() as stream:
        next(stream)
        for line in stream:
            row = json.loads(line)
            key = row['step'],row['layer']
            if key in groups:
                groups[key][row['source_rank']] = row['topk_ids']
    manifest = dict(schema=SCHEMA,dataset=provenance['dataset'],source_sha256=sha256(source),
                    topk=6,expert_count=384,source_ep=8,placement64=meta['placement64'],
                    groups=meta['groups'],matrix_files=provenance['files'],
                    source_mapping=provenance['source_mapping'],destination_mapping=provenance['destination_mapping'])
    # Deterministic ZIP timestamps, little-endian uint16 IDs. No dummy tokens,
    # no token reordering within a source, no lossy matrix->token reconstruction.
    def write(z,name,data):
        info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,data)
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'w') as z:
        for g in meta['groups']:
            data=array('H',(e for rows in groups[g['step'],g['layer']] for row in rows for e in row))
            if sys.byteorder != 'little': data.byteswap()
            raw=data.tobytes();g['payload_sha256']=hashlib.sha256(raw).hexdigest()
            write(z,f"{g['index']:04d}.bin",raw)
        write(z,'manifest.json',json.dumps(manifest,sort_keys=True).encode())
    return manifest


def manifest(path=DEFAULT_ARCHIVE):
    with zipfile.ZipFile(path) as z:
        result=json.loads(z.read('manifest.json'))
    if result['schema'] != SCHEMA or (result['source_ep'],result['expert_count'],result['topk']) != (8,384,6):
        raise ValueError('unsupported route archive')
    return result


def load_step(path,index,world,group_size=8):
    if world not in (8,16,32,64) or group_size<1:
        raise ValueError('captured source mapping supports EP8/16/32/64 and positive group size')
    meta=manifest(path)
    if not 0<=index<len(meta['groups']): raise ValueError('step index outside archive')
    group=meta['groups'][index]
    with zipfile.ZipFile(path) as z: raw=z.read(f'{index:04d}.bin')
    if hashlib.sha256(raw).hexdigest()!=group['payload_sha256']:
        raise ValueError('token payload checksum mismatch')
    data=array('H');data.frombytes(raw)
    if sys.byteorder!='little':data.byteswap()
    if len(data)!=sum(group['source_tokens'])*6:raise ValueError('token payload length mismatch')
    placement=meta['placement64']
    if len(placement)!=384 or Counter(placement)!=Counter({r:6 for r in range(64)}):
        raise ValueError('invalid expert placement')
    # Compact local expert IDs, also valid for a noncontiguous placement64.
    owners=[r//(64//world) for r in placement]
    local_ids={};local_counts=[0]*world
    for expert,owner in enumerate(owners):
        local_ids[expert]=local_counts[owner];local_counts[owner]+=1
    rows=[[] for _ in range(world)];offset=0;factor=world//8
    for src,n in enumerate(group['source_tokens']):
        for token in range(n):
            ids=list(data[offset:offset+6]);offset+=6
            if len(set(ids))!=6 or any(e>=384 for e in ids):raise ValueError('invalid topk IDs')
            rows[src*factor+token%factor].append(ids)
    routes=[[[owners[e] for e in ids] for ids in rank] for rank in rows]
    experts=[[[local_ids[e] for e in ids] for ids in rank] for rank in rows]
    matrix=[0]*(world*world)
    primary_send=[0]*world;primary_recv=[0]*world;expand_send=[0]*world;expand_recv=[0]*world;expert_recv=[0]*world
    for src,tokens in enumerate(routes):
        for dests in tokens:
            by_group={}
            for dst in dests:
                matrix[src*world+dst]+=1;expert_recv[dst]+=1
                by_group.setdefault(dst//group_size,[]).append(dst)
            for grp,ds in by_group.items():
                primary=src if grp==src//group_size else ds[0]
                primary_send[src]+=1;primary_recv[primary]+=1
                for dst in set(ds):expand_send[primary]+=1;expand_recv[dst]+=1
    counts=list(map(len,rows))
    # These cover both Dispatch stages, expert expansion, transposed Combine
    # counts, reduction scratch and final output heads. Common across ranks.
    bounds=dict(primary_send=primary_send,primary_recv=primary_recv,expand_send=expand_send,
                expand_recv=expand_recv,expert_recv=expert_recv,local_tokens=counts)
    capacity=max(1,*(max(v) for v in bounds.values()))
    if sum(matrix)!=group['records'] or sum(counts)!=group['tokens']:
        raise ValueError('record/token conservation failed')
    return dict(routes=routes,experts=experts,logical_experts=rows,matrix=matrix,
                local_tokens=counts,token_bound=max(1,max(counts)),capacity=capacity,bounds=bounds,
                identity=dict(dataset=meta['dataset'],source_sha256=meta['source_sha256'],step_index=index,
                    step=group['step'],call=group['call'],layer=group['layer'],world=world,
                    payload_sha256=group['payload_sha256'],matrix_sha256=hashlib.sha256(json.dumps(matrix).encode()).hexdigest(),
                    tokens=sum(counts),records=sum(matrix),local_tokens=counts,
                    source_mapping=meta['source_mapping'],destination_mapping=meta['destination_mapping']))


def audit(path,fixture_dir):
    meta=manifest(path);fixture_dir=Path(fixture_dir);checks=0
    totals=sum(g['tokens'] for g in meta['groups'])
    for ep in (8,32,64):
        filename=f'steps_ep{ep}.json';file=fixture_dir/filename
        if sha256(file)!=meta['matrix_files'][filename]['sha256']:raise ValueError('matrix file hash mismatch')
        matrices=json.loads(file.read_text())
        if len(matrices)!=len(meta['groups']):raise ValueError('matrix/route call count mismatch')
        for index,expected in enumerate(matrices):
            replay=load_step(path,index,ep)
            if replay['matrix']!=expected:raise ValueError(f'matrix mismatch EP{ep} step{index}')
            checks+=1
    print(f'REAL_MOE_ROUTES_PASS calls={len(meta["groups"])} tokens={totals} records={totals*6} matrix_checks={checks} archive_sha256={sha256(path)}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack-source',type=Path)
    p.add_argument('--archive',type=Path,default=DEFAULT_ARCHIVE)
    p.add_argument('--fixture-dir',type=Path,default=DEFAULT_ARCHIVE.parent)
    args=p.parse_args()
    if args.pack_source:pack_source(args.pack_source,args.fixture_dir,args.archive)
    audit(args.archive,args.fixture_dir)
