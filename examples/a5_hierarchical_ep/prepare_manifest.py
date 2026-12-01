"""Build verified node-local direct + IO-die relay candidates; no HBM relay.

Discovery rules reuse a5_ccu_machine_topology.py from repository commit 430ff0b.
Run on each physical machine, with physical devices in LOCAL_RANK order.
"""
import argparse
import csv
import json
from pathlib import Path

from a5_ccu_machine_topology import (add_machine_arguments, load_machine,
                                    directed_links, connected_pair, relay_candidates)
from topology_config import add_die_arguments, normalize_dies, resolve_dies

FIELDS = ("src_rank", "dst_rank", "src_phy", "dst_phy", "kind", "relay_phy",
          "src_die", "dst_die", "src_eid", "dst_eid")


def build(devices, entries, edges, die, max_helpers):
    if len(devices) < 2 or len(set(devices)) != len(devices):
        raise ValueError("at least two distinct physical devices required")
    dies = normalize_dies([die]*len(devices) if isinstance(die, int) else die, len(devices))
    rows, excluded = [], []
    for s in range(len(devices)):
        for d in range(s+1, len(devices)):
            matches = {}
            for link in directed_links(edges, devices[s], devices[d], 0):
                for a, b in connected_pair(entries, devices[s], link["endpoint_port"],
                                            devices[d], link["relay_port"], 0):
                    if a["die"] == dies[s] and b["die"] == dies[d]:
                        matches[a["eid"], b["eid"]] = (a, b)
            if len(matches) != 1:
                raise ValueError(f"pair {s},{d}: expected one verified direct EID pair on local dies {dies[s]}->{dies[d]}, got {len(matches)}")
            a, b = next(iter(matches.values()))
            direct = dict(src_rank=s, dst_rank=d, src_phy=devices[s], dst_phy=devices[d],
                          kind="direct", relay_phy="-", src_die=dies[s], dst_die=dies[d],
                          src_eid=a["eid"], dst_eid=b["eid"])
            rows.append(direct)
            used = 0
            for h in range(len(devices)):
                if h in (s, d):
                    continue
                candidates = [p for p in relay_candidates(entries, edges, devices[s], devices[d],
                                                           devices[h], "all", 0)
                              if p["src_die"] == dies[s] and p["dst_die"] == dies[d]]
                if len(candidates) != 1:
                    excluded.append(dict(src=s, dst=d, helper=h, matches=len(candidates)))
                elif used < max_helpers:
                    path = candidates[0]
                    rows.append(dict(direct, kind="relay", relay_phy=devices[h],
                                     src_eid=path["src_eid"], dst_eid=path["dst_eid"]))
                    used += 1
    return rows, excluded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    add_die_arguments(p)
    p.add_argument("--max-helpers", type=int, default=6)
    p.add_argument("--output-dir", type=Path, required=True)
    add_machine_arguments(p)
    args = p.parse_args()
    if args.net_layer != 0 or args.max_helpers < 0:
        p.error("helper manifests use net-layer=0 and nonnegative max-helpers")
    devices = [int(x) for x in args.devices.split(",")]
    try:
        dies = resolve_dies(args.die, args.dies, len(devices))
    except ValueError as error:
        p.error(str(error))
    entries, edges, provenance = load_machine(args, devices)
    rows, excluded = build(devices, entries, edges, dies, args.max_helpers)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/"peer_plan.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir/"topology.json").write_text(json.dumps(dict(devices=devices, dies=dies,
        rows=len(rows), excluded=excluded, provenance=provenance), indent=2)+"\n")
    print(f"HEP_MANIFEST_PASS rows={len(rows)} helpers={sum(r['kind']=='relay' for r in rows)}")


if __name__ == "__main__":
    main()
