import unittest
from collections import Counter
from pathlib import Path
from statistics import median

from analyze import load_rows, paired, projected_ms, report


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_rows()
        cls.serial = next(r for r in cls.rows if r["arm"] == "B" and r["batch"] == "worktree")

    def test_observations_include_all_failures(self):
        self.assertEqual(Counter(r["batch"] for r in self.rows), {"pilot": 45, "worktree": 15})
        self.assertEqual(sum(not r["delivered"] for r in self.rows), 24)
        self.assertEqual(sum(r["peer_calls"] == 0 for r in self.rows), 7)

    def test_overlap_only_the_shorter_branch(self):
        trial = dict(self.serial, elapsed_ms=15000, lead_ms=3000, peer_ms=8000, repair_ms=2500)
        self.assertEqual(projected_ms(trial), 12000)
        self.assertEqual(projected_ms(dict(trial, lead_ms=8000, peer_ms=3000)), 12000)

    def test_interleaving_is_not_two_lane_inference(self):
        for row in self.rows:
            if row["arm"] != "B" or row["batch"] != "worktree":
                self.assertIsNone(projected_ms(row))
        self.assertIsNone(projected_ms(dict(self.serial, overlap_ms=1)))

    def test_reject_missing_or_failed_branches(self):
        for field in ["peer_calls", "lead_calls", "peer_ms", "lead_ms", "delivered"]:
            self.assertIsNone(projected_ms(dict(self.serial, **{field: 0})))
        rows = [dict(r, delivered=0) if r["arm"] == "A" else r for r in self.rows]
        self.assertFalse(list(paired(rows)))

    def test_impossible_timeline_is_rejected(self):
        with self.assertRaises(ValueError):
            projected_ms(dict(self.serial, elapsed_ms=100))

    def test_pairs_are_matched_by_replicate(self):
        samples = list(paired(reversed(self.rows)))
        self.assertEqual([i for i, *_ in samples], [1, 2, 3, 4, 5])
        self.assertEqual([c for _, _, _, c in samples], [9206, 10268, 9795, 9716, 9417])
        self.assertEqual(median(a["elapsed_ms"]-c for _, a, _, c in samples), 7010)

    def test_unknowns_are_preserved(self):
        self.assertTrue(all(r["human_active_ms"] is None and r["actual_cost"] == "" for r in self.rows))

    def test_published_results_reproduce(self):
        self.assertEqual(report(self.rows), Path(__file__).with_name("RESULTS.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
