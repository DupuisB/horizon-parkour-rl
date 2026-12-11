"""Statistical receipt tests independent of Minecraft resources."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/scripts"), str(ROOT / "scripts")]

from paper_multiseed_report import describe, episode_metrics, holm, learning_tails, overlap, sign_flip_p  # noqa: E402


class PaperMultiseedReportTests(unittest.TestCase):
    def test_seed_statistics_and_degenerate_intervals(self):
        constant = describe([0.25] * 10)
        self.assertEqual(constant, {"n": 10, "mean": 0.25, "se": 0.0,
                                    "bootstrap_ci95": [0.25, 0.25], "t_ci95": [0.25, 0.25]})
        varying = describe([0.0] * 5 + [1.0] * 5)
        self.assertAlmostEqual(varying["se"], 1 / 6)
        self.assertEqual(varying["bootstrap_ci95"], [0.2, 0.8])
        self.assertTrue(overlap([0.0, 0.2], [0.2, 0.3]))
        self.assertIsNone(describe([None, 10])["se"])
        self.assertEqual(describe([None])["n"], 0)

    def test_sign_flip_and_holm(self):
        self.assertEqual(sign_flip_p([1] * 10), 2 / 1024)
        self.assertEqual(sign_flip_p([0] * 10), 1)
        unordered = [{"p_sign_flip": p} for p in (0.01, 0.5, 0.02)]
        holm(unordered)
        self.assertEqual([row["p_holm"] for row in unordered], [0.03, 0.5, 0.04])

    def test_high_shaped_return_cannot_count_as_completion(self):
        failure = {"status": "fell", "ticks": 100, "route_progress": 5 / 6, "shaped_return": 5.1, "sparse_return": -0.2}
        success = {"status": "success", "ticks": 80, "route_progress": 1.0, "shaped_return": 4.0, "sparse_return": 10.0}
        self.assertEqual(episode_metrics([failure])["completion"], 0)
        self.assertIsNone(episode_metrics([failure])["mean_finish_ticks"])
        metrics = episode_metrics([failure, success])
        self.assertEqual(metrics["completion"], 0.5)
        self.assertEqual(metrics["mean_finish_ticks"], 80)
        self.assertAlmostEqual(metrics["shaped_return"], 4.55)

    def test_tail_deltas_pair_seeds_and_keep_route_progress_separate(self):
        rows = [{"mode": "sampled", "course": "six-jump-guided", "method": "a2c", "tick": tick, "seed": seed,
                 "completion": 0.0, "route_progress": min(tick / 4 + (seed - 101) / 50, 1.0)}
                for tick in range(5) for seed in range(101, 111)]
        tail, = learning_tails(rows, list(range(5)))
        self.assertEqual(tail["ticks"], [2, 3, 4])
        self.assertEqual(tail["completion"]["checkpoint_means"], [0.0] * 3)
        self.assertEqual(tail["completion"]["last_minus_first"]["bootstrap_ci95"], [0.0, 0.0])
        self.assertAlmostEqual(tail["route_progress"]["last_minus_first"]["mean"], 0.41)


if __name__ == "__main__":
    unittest.main()
