"""Offline topology/manifest regressions; synthetic EIDs are never used on NPU."""
import csv
import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from merge_manifests import merge
from prepare_manifest import FIELDS, build
from topology_config import add_die_arguments, normalize_dies, resolve_dies


class DieConfigTests(unittest.TestCase):
    def test_rank_order_and_world_size(self):
        self.assertEqual(resolve_dies(1, None, 2), [1, 1])
        self.assertEqual(resolve_dies(None, None, 2), [0, 0])
        self.assertEqual(normalize_dies(None, 2), [0, 0])
        mapping = [0]*4+[1]*4
        self.assertEqual(resolve_dies(0, "0,0,0,0,1,1,1,1", 8), mapping)
        # An EP32 mapping must be explicit; per-node maps may differ.
        global_map = mapping + mapping[::-1] + [1]*8 + [0]*8
        self.assertEqual(resolve_dies(0, ",".join(map(str, global_map)), 32), global_map)
        self.assertEqual(resolve_dies(0, "1,0", 2), [1, 0])
        for invalid in ("", "0,1", "0,"*8, "0,0,0,0,2,1,1,1", "-1,0,0,0,1,1,1,1"):
            with self.assertRaises(ValueError):
                resolve_dies(0, invalid, 8)
        with self.assertRaises(ValueError):
            normalize_dies([], 8)
        with self.assertRaises(ValueError):
            resolve_dies(0, "0,0,0,0,1,1,1,1", 32)

    def test_cli_rejects_uniform_and_per_rank_combination(self):
        p = argparse.ArgumentParser()
        add_die_arguments(p)
        self.assertEqual(p.parse_args(["--dies", "0,1"]).dies, "0,1")
        with patch.object(p, "error", side_effect=ValueError), self.assertRaises(ValueError):
            p.parse_args(["--die", "0", "--dies", "0,1"])


class ManifestTests(unittest.TestCase):
    def test_global_rank_mapping_preserves_node_local_physical_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            files = []
            for node in range(4):
                path = Path(directory)/f"{node}.tsv"
                files.append(path)
                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t")
                    writer.writeheader()
                    writer.writerow(dict(src_rank=1, dst_rank=2, src_phy=1, dst_phy=2,
                        kind="relay", relay_phy=3, src_die=node % 2, dst_die=1-node % 2,
                        src_eid=f"synthetic-node-{node}-a", dst_eid=f"synthetic-node-{node}-b"))
            _, rows = merge(files, 8)
            self.assertEqual([(r["src_rank"], r["dst_rank"]) for r in rows],
                             [(1, 2), (9, 10), (17, 18), (25, 26)])
            self.assertTrue(all(r["relay_phy"] == "3" for r in rows))
            self.assertEqual(rows[3]["src_eid"], "synthetic-node-3-a")
            self.assertEqual([(r["src_die"], r["dst_die"]) for r in rows],
                             [(str(n % 2), str(1-n % 2)) for n in range(4)])
            with self.assertRaises(ValueError):
                merge(files, 2)

    def test_candidates_match_configured_local_dies_and_ambiguous_helpers_excluded(self):
        def direct(_entries, a, _aport, b, _bport, _layer):
            return [({"die": 0, "eid": f"d{a}"}, {"die": 0, "eid": f"d{b}"})]

        def relay(_entries, _edges, _a, _b, helper, _plane, _layer):
            candidate = dict(src_die=0, dst_die=0, src_eid=f"h{helper}a", dst_eid=f"h{helper}b")
            if helper == 3:
                return [candidate, candidate]  # ambiguous, must not silently select one
            return [candidate, dict(candidate, src_die=1)]

        with patch("prepare_manifest.directed_links", return_value=[dict(endpoint_port=(0, 0), relay_port=(0, 1))]), \
             patch("prepare_manifest.connected_pair", side_effect=direct), \
             patch("prepare_manifest.relay_candidates", side_effect=relay):
            rows, excluded = build([0, 1, 2, 3], [], [], 0, 6)
            selected = [r for r in rows if r["src_rank"] == 0 and r["dst_rank"] == 1]
            self.assertEqual([r["kind"] for r in selected], ["direct", "relay"])
            self.assertEqual(selected[1]["relay_phy"], 2)
            self.assertTrue(any(r["helper"] == 3 for r in excluded))
        with patch("prepare_manifest.directed_links", return_value=[]):
            with self.assertRaises(ValueError):
                build([0, 1], [], [], 0, 6)

    def test_mixed_die_direct_and_relay_keep_endpoint_bindings(self):
        # Physical order differs from rank order. Synthetic EIDs are test-only.
        devices, dies = [4, 0, 7], [1, 0, 1]
        physical_die = dict(zip(devices, dies))

        def direct(_entries, a, _aport, b, _bport, _layer):
            return [({"die": physical_die[a], "eid": f"direct-{a}"},
                     {"die": physical_die[b], "eid": f"direct-{b}"})]

        def relay(_entries, _edges, a, b, h, _plane, _layer):
            good = dict(src_die=physical_die[a], dst_die=physical_die[b],
                        src_eid=f"relay-{a}-{h}", dst_eid=f"relay-{b}-{h}")
            return [good, dict(good, dst_die=1-physical_die[b])]

        with patch("prepare_manifest.directed_links", return_value=[dict(endpoint_port=(0, 0), relay_port=(0, 1))]), \
             patch("prepare_manifest.connected_pair", side_effect=direct), \
             patch("prepare_manifest.relay_candidates", side_effect=relay):
            rows, excluded = build(devices, [], [], dies, 6)
            self.assertEqual(len(rows), 6)
            self.assertEqual(excluded, [])
            for row in rows:
                self.assertEqual(row["src_die"], dies[row["src_rank"]])
                self.assertEqual(row["dst_die"], dies[row["dst_rank"]])
            self.assertEqual(rows[0]["src_eid"], "direct-4")
            self.assertEqual(rows[0]["dst_eid"], "direct-0")
            self.assertEqual(rows[1]["relay_phy"], 7)
            self.assertEqual(rows[1]["src_eid"], "relay-4-7")
            self.assertEqual(rows[1]["dst_eid"], "relay-0-7")
            with self.assertRaises(ValueError):
                build(devices, [], [], 0, 6)  # Old uniform-die assumption fails.


if __name__ == "__main__":
    unittest.main()
