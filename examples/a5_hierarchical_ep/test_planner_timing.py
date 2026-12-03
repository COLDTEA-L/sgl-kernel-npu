import unittest
from planner_timing import summarize_timing, validate_sample


class PlannerTimingTest(unittest.TestCase):
    def test_intervals(self):
        sample = [100, 102, 105, 112, 115, 120, 150, 3, 1]
        got = summarize_timing([sample])
        self.assertEqual(got['p50_ticks'], dict(prepare=2, load_setup=3, solve=7,
                         commit=3, plan_total=15, publish=5, payload_wait=30))
        self.assertNotIn('p50_us', got)
        self.assertEqual(summarize_timing([sample], 10e6)['p50_us']['plan_total'], 1.5)

    def test_invalid(self):
        for bad in ([], [0]*9, [100,99,101,102,103,104,105,3,1],
                    [100,101,102,103,104,105,106,8,1]):
            with self.assertRaises(ValueError): validate_sample(bad)
        for hz in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                summarize_timing([[1,2,3,4,5,6,7,3,1]], hz)


if __name__ == '__main__':
    unittest.main()
