"""Compare recovered fixtures against existing simulator mapping/count functions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--routes',type=Path,required=True)
    p.add_argument('--simulator-dir',type=Path,required=True)
    p.add_argument('--fixture-dir',type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.simulator_dir.resolve()))
    import numpy as np
    from ep64_sim import load_routes, mapped_routes, placement
    from native_prefill_anchor import expert_splits
    meta=json.loads((args.fixture_dir/'provenance.json').read_text())
    assert hashlib.sha256(args.routes.read_bytes()).hexdigest()==meta['source_routes']['sha256']
    recovered={int(item['ep']):json.loads((args.fixture_dir/name).read_text()) for name,item in meta['files'].items()}
    # This independent check targets the simulator default contiguous placement.
    assert meta['placement64']==[e//6 for e in range(384)]
    canonical={ep:placement(None,ep)[1] for ep in recovered}
    groups=0;tokens=0
    for i,(key,ids,orig,hist,kind) in enumerate(load_routes(args.routes,'round-robin',64)):
        g=meta['groups'][i]
        assert key==(g['step'],g['layer']) and hist==g['source_tokens']
        for ep,matrices in recovered.items():
            mapped,src=mapped_routes(ids,orig,kind,'round-robin',canonical[ep],key,ep)
            counts=expert_splits(mapped,src,ep)
            assert np.array_equal(counts.ravel(),matrices[i]), (key,ep)
        groups+=1;tokens+=len(ids)
    assert groups==meta['matrix_count'] and tokens==meta['tokens_total']
    files=('model.py','ep64_sim.py','native_prefill_anchor.py')
    report=dict(status='SIMULATOR_MATRIX_MATCH_PASS',groups=groups,tokens=tokens,
                records=6*tokens,eps=sorted(recovered),
                source_routes_sha256=meta['source_routes']['sha256'],
                simulator_sources={name:hashlib.sha256((args.simulator_dir/name).read_bytes()).hexdigest() for name in files},
                scope='CPU exact mapping/count comparison; no NPU execution or measured performance')
    (args.fixture_dir/'simulator_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
