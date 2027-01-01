import unittest

import numpy as np

from src.scores import alignment, gpu_weighted_score, selection_loss, spt_score


class ScoresTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.runtime = rng.lognormal(6, 2, 200)
        self.gpus = rng.choice([1.0, 2.0, 8.0], 200)

    def test_best_order_scores_one(self):
        self.assertAlmostEqual(spt_score(self.runtime, self.runtime), 1)
        self.assertAlmostEqual(gpu_weighted_score(self.runtime * self.gpus, self.runtime, self.gpus), 1)

    def test_constant_prediction_keeps_arrival_order(self):
        self.assertEqual(spt_score(np.ones(200), self.runtime), 0)

    def test_scores_agree_when_every_job_has_one_gpu(self):
        p = self.runtime[::-1].copy()
        self.assertEqual(spt_score(p, self.runtime), gpu_weighted_score(p, self.runtime, np.ones(200)))

    def test_hand_computed_example(self):
        # Runtimes 3, 1, 2. Arrival 3+4+6=13, best 1+3+6=10, predicted order 1, 3, 2 gives 1+4+6=11.
        self.assertAlmostEqual(spt_score(np.array([2, 1, 3]), np.array([3.0, 1.0, 2.0])), 2 / 3)

    def test_error_metrics_are_reversed(self):
        self.assertAlmostEqual(alignment("MAE", [1, 2, 3], [30, 20, 10]), 1)
        self.assertEqual(selection_loss("MAE", [1, 2, 3], [10, 30, 20]), 20)
        self.assertEqual(selection_loss("SPT", [1, 3, 2], [10, 30, 20]), 0)


if __name__ == "__main__":
    unittest.main()
