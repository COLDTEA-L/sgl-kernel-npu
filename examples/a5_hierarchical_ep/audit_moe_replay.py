"""No NPU required: audit native source selection against all real calls."""
import argparse
from collections import Counter
import json
from real_moe_routes import DEFAULT_ARCHIVE,manifest
from vllm_replay_contract import selector_from_source,decisions,check_native_source

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--vllm-root',required=True)
p.add_argument('--archive',default=str(DEFAULT_ARCHIVE))
p.add_argument('--world',type=int,default=8)
p.add_argument('--mc2-capacity',type=int)
p.add_argument('--output')
a=p.parse_args();source=check_native_source(a.vllm_root)
choose,info=selector_from_source(a.vllm_root);meta=manifest(a.archive)
rows=decisions(meta,list(range(len(meta['groups']))),a.world,choose,info['mc2_rank_limit'],a.mc2_capacity)
result=dict(status='MOE_REPLAY_SELECTION_PASS',source=source,selector=info,calls=rows,
            methods=dict(Counter(r['native'] for r in rows)),
            min_max_tokens=min(r['max_tokens'] for r in rows),max_max_tokens=max(r['max_tokens'] for r in rows),
            note='CPU source/selection evidence only; runtime verifies actual A5 hardware and imported selector')
if a.output:
    from pathlib import Path
    Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='calls'},indent=2))
