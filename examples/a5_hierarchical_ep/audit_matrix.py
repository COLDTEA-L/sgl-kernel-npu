"""Audit replay matrices without assuming layers, dataset size or capture offsets."""
import argparse
import hashlib
import json
from pathlib import Path
from traffic_matrix import load_matrix_steps, step_stats


def audit(steps):
    world = int(len(steps[0])**0.5)
    rows = []
    for index, matrix in enumerate(steps):
        stats = step_stats(matrix, world)
        stats.update(index=index, max_source_share=max(stats['rows'])/stats['total'] if stats['total'] else 0)
        rows.append(stats)
    nonzero = [r for r in rows if r['offdiag_total']]
    candidates = {}
    if nonzero:
        candidates = dict(
            min_remote_bytes=min(nonzero, key=lambda r:r['offdiag_total'])['index'],
            max_remote_bytes=max(nonzero, key=lambda r:r['offdiag_total'])['index'],
            max_source_share=max(nonzero, key=lambda r:r['max_source_share'])['index'])
    return dict(matrix_count=len(rows), world=world, total_records=sum(r['total'] for r in rows),
                empty_matrices=sum(r['total']==0 for r in rows),
                candidates=candidates, selected_indices=sorted(set(candidates.values())), matrices=rows,
                index_semantics='input matrix index; no inference about model step or layer',
                selection_basis='traffic only; independent of planner and measured speed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = audit(load_matrix_steps(args.steps))
    report.update(source_file=str(Path(args.steps).resolve()),
                  source_sha256=hashlib.sha256(Path(args.steps).read_bytes()).hexdigest())
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='matrices'}, indent=2))


if __name__=='__main__': main()
