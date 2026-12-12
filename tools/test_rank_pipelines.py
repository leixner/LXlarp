"""Regression checks for the optional offline ranker. Run from the tools directory."""
import unittest

from rank_pipelines import rank, snapshot


class RankingTest(unittest.TestCase):
    def test_prefix(self):
        ages = snapshot({"old": 0, "future": 1}, ["old", "unknown", "future"], 2)
        self.assertEqual(list(ages), [1, 0])

    def test_short_history(self):
        with self.assertRaises(ValueError):
            list(rank({"a": ("1", "0", "mesh=0")}, [[], []], 4))

    def test_unseen_and_supported(self):
        pool = {f"{n:032x}": (str(n % 2), str(n % 5), f"mesh={n // 4}", f"pixel={n % 9}")
                for n in range(512)}
        ids = list(pool)
        d, q = ids[:250], ids[1:161:2]
        drawn = d.copy()
        masks = q.copy()
        first = list(rank(pool, [d, q], 8))
        self.assertEqual(first, list(rank(pool, [d, q], 8)))
        self.assertEqual(d, drawn)
        self.assertEqual(q, masks)
        for plan, history in zip(first, (d, q)):
            self.assertEqual(len(set(plan)), 8)
            self.assertTrue(set(plan).isdisjoint(history))
            self.assertTrue(set(plan).issubset(pool))
        self.assertTrue(all(pool[k][0] == "1" for k in first[1]))


if __name__ == "__main__":
    unittest.main()
