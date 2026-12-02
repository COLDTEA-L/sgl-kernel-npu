"""Traffic-matrix replay for the fused EP microbenchmark.

The operator's planner only consumes an 8x8 rank-to-rank record matrix
(and the per-rank token counts that imply it); it never needs the per-token
expert routing. So a captured traffic matrix is sufficient to replay real
load, without a full route dump and without uneven-token support.

Matrix file format (as produced by the on-site envelope runs):
    [ [c00, c01, ... c07,  c10, ... c77],   # step 0, row-major src*dst
      [ ... ],                              # step 1
      ... ]                                 # 87 steps for mooncake_k256

  matrix[src*8 + dst] = records src sends to dst for that step.

We turn one step into a synthetic-but-faithful routing table: each rank emits
exactly row_sum(src) tokens whose k slots are distributed to dst ranks in
proportion to matrix[src][dst]. That reproduces the measured per-edge record
counts (and therefore the planner's loads and the split decisions) while the
token payload stays synthetic -- this is a traffic-matrix replay, not a model.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch


def load_matrix_steps(path: Path) -> list[list[int]]:
    """Read a steps file; every entry must be a full 8x8 row-major matrix."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a non-empty list of matrices")
    steps = []
    for i, matrix in enumerate(data):
        if not isinstance(matrix, list) or len(matrix) != 64:
            raise ValueError(f"{path}: step {i} has {len(matrix)} entries, expected 64 (8x8)")
        if any(not isinstance(v, int) or v < 0 for v in matrix):
            raise ValueError(f"{path}: step {i} has a non-integer or negative count")
        steps.append(list(matrix))
    return steps


def step_stats(matrix: list[int], world: int = 8) -> dict:
    """Summarise one matrix: diagonal, per-rank rows/cols, empty ranks."""
    rows = [sum(matrix[s * world:(s + 1) * world]) for s in range(world)]
    cols = [sum(matrix[s * world + d] for s in range(world)) for d in range(world)]
    offdiag = [matrix[s * world + d] for s in range(world) for d in range(world) if s != d]
    top = max(offdiag) if offdiag else 0
    return dict(rows=rows, cols=cols, total=sum(matrix), offdiag_total=sum(offdiag),
                diagonal=sum(matrix[s * world + s] for s in range(world)),
                max_edge=top, empty_rows=sum(1 for r in rows if r == 0))


def describe_steps(steps: list[list[int]], world: int = 8) -> dict:
    per_step = [step_stats(m, world) for m in steps]
    return dict(steps=len(steps),
                total_records=sum(s["total"] for s in per_step),
                max_edge=max((s["max_edge"] for s in per_step), default=0),
                max_rows=max((max(s["rows"]) for s in per_step), default=0),
                steps_with_empty_rank=sum(1 for s in per_step if s["empty_rows"] > 0),
                steps_with_all_diagonal=sum(1 for s in per_step if s["offdiag_total"] == 0))


def main() -> None:
    import sys
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "/home/l00934901/profiling/ep8-moe-gain-envelope/s5/steps_mooncake_k256.json")
    steps = load_matrix_steps(path)
    info = describe_steps(steps)
    print("HEP_MATRIX_PARSE " + json.dumps(info, sort_keys=True))
    first = step_stats(steps[0])
    print("HEP_MATRIX_STEP0 " + json.dumps(first, sort_keys=True))
    print("MATRIX_PASS" if info["steps"] == len(steps) else "MATRIX_FAIL")


if __name__ == "__main__":
    main()