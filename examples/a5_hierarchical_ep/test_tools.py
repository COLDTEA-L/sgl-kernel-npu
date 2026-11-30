"""Offline topology/manifest regressions; synthetic EIDs are never used on NPU."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from merge_manifests import merge
from prepare_manifest import FIELDS, build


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
                        kind="relay", relay_phy=3, src_die=0, dst_die=0,
                        src_eid=f"synthetic-node-{node}-a", dst_eid=f"synthetic-node-{node}-b"))
            _, rows = merge(files, 8)
            self.assertEqual([(r["src_rank"], r["dst_rank"]) for r in rows],
                             [(1, 2), (9, 10), (17, 18), (25, 26)])
            self.assertTrue(all(r["relay_phy"] == "3" for r in rows))
            self.assertEqual(rows[3]["src_eid"], "synthetic-node-3-a")
            with self.assertRaises(ValueError):
                merge(files, 2)

    def test_candidates_are_same_die_and_ambiguous_helpers_excluded(self):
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


if __name__ == "__main__":
    unittest.main()
