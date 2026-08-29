"""Contract tests for the TNSM slice-service benchmark."""
from __future__ import annotations

import unittest
import numpy as np

import run_tnsm_slice_service as bench


class OlsExp3ContractTest(unittest.TestCase):
    def test_action_set_is_locked_and_feasible(self):
        self.assertEqual((1540, 4), bench.OLS_ACTIONS.shape)
        self.assertTrue(np.all(bench.OLS_ACTIONS.sum(axis=1) == bench.CAPACITY))
        self.assertTrue(np.all(bench.OLS_ACTIONS >= bench.MIN_UNITS))

    @unittest.skipUnless(
        bench.packet.SOURCE.exists(),
        "requires optional 6G-PATH trace; see docs/DATA.md",
    )
    def test_aggregate_feedback_is_charged_to_budget(self):
        for budget in (1, 2):
            result = bench.simulate(
                "nominal", budget, "ols_exp3", bench.SEED_BASE, 220
            )
            self.assertAlmostEqual(
                float(budget), result["telemetry_reports_per_slot"]
            )
            self.assertTrue(
                np.isfinite([result[name] for name in bench.PRIMARY_METRICS]).all()
            )


if __name__ == "__main__":
    unittest.main()
