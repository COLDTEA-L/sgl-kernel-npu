import copy
import unittest
from moe_baseline_report import SCOPE, compare, slowest_timings


class Reports(unittest.TestCase):
    def report(self, backend, time):
        return dict(scope=SCOPE, status="MEASURED_CORRECT", config={}, source={"revision": "x"},
                    harness_sha="h", workload_hash="w", backend=backend, alternate_bytes=[1, 2],
                    timings={s: {"p50_us": time} for s in ("dispatch", "combine", "pair", "host_pair")})

    def reports(self):
        return [self.report("vllm-alltoallv", 100), self.report("hep-direct", 80),
                self.report("hep-multipath", 60)]

    def test_comparisons(self):
        result = compare(self.reports())
        self.assertAlmostEqual(result["comparisons"]["hep_direct_vs_native"]["pair"], 20)
        self.assertAlmostEqual(result["comparisons"]["multipath_increment"]["pair"], 25)

    def test_reject_unmatched_work(self):
        for field, value in (("scope", "raw_matrix"), ("workload_hash", "changed"),
                             ("harness_sha", "changed"), ("source", {}), ("status", "UNCHECKED")):
            rows = self.reports();rows[1][field] = value
            with self.assertRaises(ValueError):
                compare(rows)
        rows = self.reports();rows[1]["config"]["dispatch_aiv"] = 8
        with self.assertRaises(ValueError):
            compare(rows)

    def test_zero_alternate_not_claimed(self):
        rows = self.reports();rows[2]["alternate_bytes"] = [1, 0]
        self.assertFalse(compare(rows)["multipath_selected_both_directions"])

    def test_slowest_per_iteration(self):
        ranks = [{"samples": [[10, 1, 11, 12], [1, 20, 21, 22]]},
                 {"samples": [[1, 30, 31, 32], [40, 1, 41, 42]]}]
        self.assertEqual(slowest_timings(ranks)["dispatch"]["p50_us"], 25)
        self.assertEqual(slowest_timings(ranks)["pair"]["p50_us"], 36)
        bad = copy.deepcopy(ranks);bad[0]["samples"].pop()
        with self.assertRaises(ValueError):
            slowest_timings(bad)


if __name__ == "__main__":
    unittest.main()
