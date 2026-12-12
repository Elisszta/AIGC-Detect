import unittest

import numpy as np
from numpy.testing import assert_array_equal

from research.cascade_sim import GATES, cascade_probabilities


class CascadeSim(unittest.TestCase):
    def setUp(self):
        self.q35 = np.array([[.875, .125, 0.], [.125, .0625, .8125],
                             [.25, .25, .5], [0., 1., 0.]])
        self.q4 = np.array([[.05, .90, .05], [.85, .10, .05], [.70, .20, .10], [.90, .05, .05]])
        self.b = np.array([[.05, .05, .90], [.75, .05, .20], [.15, .75, .10], [.90, .05, .05]])
        self.fusions = (.5 * self.q4 + .5 * self.q35, .5 * self.q4 + .25 * self.q35 + .25 * self.b)

    def test_gate_uses_strict_q35_max_prob_or_top_two_margin(self):
        for gate, expected in (("max_prob", [True, True, False, True]),
                               ("margin", [False, False, False, True])):
            with self.subTest(gate=gate):
                _, early_exit = cascade_probabilities(self.q35, self.fusions[0], gate, .75)
                assert_array_equal(early_exit, expected)
        _, early_exit = cascade_probabilities(self.q35, self.fusions[0], "max_prob", .875)
        assert_array_equal(early_exit, [False, False, False, True])

    def test_threshold_one_preserves_full_fusion_including_one_hot_q35(self):
        for gate in GATES:
            for fusion in self.fusions:
                with self.subTest(gate=gate):
                    result, early_exit = cascade_probabilities(self.q35, fusion, gate, 1.)
                    self.assertFalse(early_exit.any())
                    assert_array_equal(result, fusion)
                    assert_array_equal(result.argmax(axis=1), fusion.argmax(axis=1))

    def test_early_exit_and_exact_fallback_for_both_fusions(self):
        for gate in GATES:
            for fusion in self.fusions:
                with self.subTest(gate=gate):
                    result, early_exit = cascade_probabilities(self.q35, fusion, gate, .625)
                    assert_array_equal(early_exit, [True, True, False, True])
                    assert_array_equal(result[early_exit], self.q35[early_exit])
                    assert_array_equal(result[~early_exit], fusion[~early_exit])
                    self.assertTrue(np.any(result.argmax(axis=1) != fusion.argmax(axis=1)))


if __name__ == "__main__":
    unittest.main()
