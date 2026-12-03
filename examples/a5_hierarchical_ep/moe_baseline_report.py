"""CPU-only report utilities; no accelerator or vLLM import."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

SCOPE = "bf16_input_to_expert_sorted_dispatch_and_bf16_combine_v1"
MATCH_KEYS = ("world", "tokens", "width", "topk", "num_experts", "pattern",
              "dispatch_dtype", "group_size", "ranks_per_node", "dies",
              "dispatch_aiv", "combine_aiv", "enable_l1", "manifest", "library")


def distribution(values):
    if not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("missing or invalid timing samples")
    values = sorted(values)
    return dict(p50_us=statistics.median(values),
                p95_us=values[min(len(values)-1, int(len(values)*.95))],
                mean_us=statistics.mean(values))


def slowest_timings(ranks):
    sizes = {len(r["samples"]) for r in ranks}
    if not ranks or len(sizes) != 1 or not next(iter(sizes)):
        raise ValueError("missing or unequal rank sample counts")
    if any(len(row) != 4 for r in ranks for row in r["samples"]):
        raise ValueError("samples must be dispatch/combine/pair/host_pair")
    return {name: distribution([max(r["samples"][i][j] for r in ranks)
                               for i in range(next(iter(sizes)))])
            for j, name in enumerate(("dispatch", "combine", "pair", "host_pair"))}


def row_hashes(payload, scales=None):
    """Raw CPU array rows; scales are part of each row's identity."""
    return [hashlib.sha256(payload[i].tobytes() +
                          (scales[i].tobytes() if scales is not None else b"")).hexdigest()
            for i in range(len(payload))]


def compare(reports):
    if not reports:
        raise ValueError("no reports")
    first = reports[0]
    for r in reports:
        if r.get("scope") != SCOPE or r.get("status") != "MEASURED_CORRECT":
            raise ValueError("only correctness-passed, matched-boundary reports are comparable")
        if any(not math.isfinite(r["timings"][s]["p50_us"]) or r["timings"][s]["p50_us"] <= 0
               for s in ("dispatch", "combine", "pair", "host_pair")):
            raise ValueError("invalid timing median")
        for key in MATCH_KEYS:
            if r["config"].get(key) != first["config"].get(key):
                raise ValueError(f"incompatible config: {key}")
        for key in ("workload_hash", "source", "harness_sha"):
            if r.get(key) != first.get(key):
                raise ValueError(f"incompatible {key}")
    grouped = {}
    for r in reports:
        grouped.setdefault(r["backend"], []).append(r)
    required = {"vllm-alltoallv", "hep-direct", "hep-multipath"}
    if set(grouped) != required:
        raise ValueError(f"need all three backends: {sorted(required)}")
    means = {backend: {stage: statistics.mean(r["timings"][stage]["p50_us"] for r in rows)
                       for stage in ("dispatch", "combine", "pair", "host_pair")}
             for backend, rows in grouped.items()}
    result = dict(p50_us=means, repeats={k: len(v) for k, v in grouped.items()}, comparisons={})
    for name, base, new in (("hep_direct_vs_native", "vllm-alltoallv", "hep-direct"),
                            ("hep_multi_vs_native", "vllm-alltoallv", "hep-multipath"),
                            ("multipath_increment", "hep-direct", "hep-multipath")):
        result["comparisons"][name] = {
            stage: 100*(1-means[new][stage]/means[base][stage])
            for stage in means[base]}
    result["multipath_selected_both_directions"] = all(
        min(r["alternate_bytes"]) > 0 for r in grouped["hep-multipath"])
    result["note"] = "latency reduction percent; aggregate repeated runs, not a confidence interval"
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs="+")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    result = compare([json.loads(Path(path).read_text()) for path in args.reports])
    Path(args.output).write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
