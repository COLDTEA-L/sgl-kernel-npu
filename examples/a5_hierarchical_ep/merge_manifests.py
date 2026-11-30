"""Remap independently verified node-local EP8 manifests into global EP ranks.

Does not discover or fabricate EIDs. Inputs must be ordered by node rank.
"""
import argparse
import csv
from pathlib import Path


def merge(inputs, ranks_per_node):
    output = []
    names = None
    for node, filename in enumerate(inputs):
        with open(filename, newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if names is None:
                names = reader.fieldnames
            if reader.fieldnames != names:
                raise ValueError("manifest columns differ")
            for row in reader:
                a, b = int(row["src_rank"]), int(row["dst_rank"])
                if not 0 <= a < b < ranks_per_node:
                    raise ValueError("input ranks are not canonical local ranks")
                row["src_rank"], row["dst_rank"] = a+node*ranks_per_node, b+node*ranks_per_node
                output.append(row)
    return names, output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--ranks-per-node", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.ranks_per_node <= 0:
        parser.error("positive ranks-per-node required")
    names, rows = merge(args.inputs, args.ranks_per_node)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"MERGED rows={len(rows)} world={len(args.inputs)*args.ranks_per_node}")
