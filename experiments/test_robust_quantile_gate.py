"""Unit tests for the EpiSync-Q e-process implementation."""

from __future__ import annotations

import unittest

import numpy as np

from robust_quantile_gate import (
    QuantileMixtureEGate,
    bernoulli_e_factor_expectation,
)


class QuantileMixtureEGateTest(unittest.TestCase):
    def test_composite_null_expectation_is_at_most_one(self) -> None:
        for null_probability in (0.20, 0.10, 0.05, 0.02):
            for multiplier in (1.5, 2.0, 4.0):
                alternative = null_probability * multiplier
                if alternative >= 1.0:
                    continue
                for true_probability in (0.0, null_probability / 2, null_probability):
                    expectation = bernoulli_e_factor_expectation(
                        true_probability, null_probability, alternative
                    )
                    self.assertLessEqual(expectation, 1.0 + 1e-12)

    def test_score_and_indicator_updates_match(self) -> None:
        probabilities = (0.20, 0.10, 0.05, 0.02)
        thresholds = np.array([1.0, 1.5, 2.0, 2.5])
        scores = np.array([0.5, 1.2, 2.2, 3.0])
        indicators = scores[:, None] > thresholds[None, :]
        first = QuantileMixtureEGate(20, tail_prob_grid=probabilities)
        second = QuantileMixtureEGate(20, tail_prob_grid=probabilities)
        first.update_scores(scores, thresholds)
        second.update_exceedances(indicators)
        self.assertEqual(first.alarmed, second.alarmed)
        self.assertEqual(first.alarm_observation, second.alarm_observation)
        self.assertAlmostEqual(first.max_log_e, second.max_log_e, places=12)

    def test_future_mass_starts_process_at_one(self) -> None:
        gate = QuantileMixtureEGate(100)
        self.assertEqual(gate.observations, 0)
        self.assertEqual(gate.max_log_e, 0.0)
        gate.update_exceedances(np.zeros((1, 4), dtype=bool))
        self.assertLessEqual(gate.max_log_e, 1e-12)


if __name__ == "__main__":
    unittest.main()

