"""Summarize matched AIV/count-reuse sweeps; negative reductions are retained."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def summarize(directory):
    rows = []
    reference = None
    identity_keys = ("tokens", "width", "topk", "group_size", "ranks_per_node", "pattern",
                     "background_bytes", "enable_l1", "max_paths", "manifest", "die", "dies", "iterations", "warmup")
    for file in sorted(directory.glob("*.json")):
        data = json.loads(file.read_text())
        if "runs" not in data:
            continue
        if data.get("status") != "MEASURED":
            raise ValueError(f"incomplete benchmark: {file}")
        config, runs = data["config"], data["runs"]
        identity = [config.get(key) for key in identity_keys] + [runs[0]["world"]]
        if reference is None:
            reference = identity
        elif reference != identity:
            raise ValueError("mixed workload/topology/timing scopes in one sweep directory")
        for policy in ("direct", "multipath"):
            matched = [r for r in runs if r["policy"] == policy]
            if len(matched) != 2:
                raise ValueError(f"expected two ABBA samples for {policy}: {file}")
            row = dict(dispatch_dtype=config["dispatch_dtype"], dispatch_aiv=config["dispatch_aiv"],
                       combine_aiv=config["combine_aiv"], reuse_counts=int(not config["no_reuse_counts"]), policy=policy)
            for operation in ("dispatch", "combine", "pair", "host_pair"):
                row[operation+"_p50_us"] = statistics.mean(r["timings"][operation]["p50_us"] for r in matched)
            row["alternate_flows"] = min(r["alternate_flows"] for r in matched)
            rows.append(row)
    if not rows:
        raise ValueError("no measured benchmark JSON files")
    lookup = {}
    for row in rows:
        key = (row["dispatch_dtype"], row["dispatch_aiv"], row["combine_aiv"], row["reuse_counts"], row["policy"])
        if key in lookup:
            raise ValueError("duplicate benchmark configuration")
        lookup[key] = row
    for row in rows:
        dtype, d, c, reuse, policy = (row[k] for k in ("dispatch_dtype", "dispatch_aiv", "combine_aiv", "reuse_counts", "policy"))
        comparisons = {
            "aiv1_pair_reduction_pct": (lookup.get((dtype, 1, 1, reuse, policy)), "pair_p50_us"),
            "reuse_combine_reduction_pct": (lookup.get((dtype, d, c, 0, policy)), "combine_p50_us"),
            "multipath_pair_reduction_pct": (lookup.get((dtype, d, c, reuse, "direct")), "pair_p50_us"),
        }
        for field, (baseline, timing) in comparisons.items():
            row[field] = "" if baseline is None or baseline[timing] == 0 else 100*(1-row[timing]/baseline[timing])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = summarize(args.directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f"HEP_AIV_SUMMARY rows={len(rows)} output={args.output}")


if __name__ == "__main__":
    main()
