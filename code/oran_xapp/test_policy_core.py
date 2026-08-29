"""Offline tests for the O-RAN policy core."""

from __future__ import annotations

import unittest

from policy_core import EpiSyncOranPolicy


class EpiSyncOranPolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = EpiSyncOranPolicy(
            entity_ids=range(6),
            query_budget=3,
            selected_for_high_quota=2,
            observation_variance=0.08,
            process_variance=0.05,
        )

    def test_query_and_action_budgets(self) -> None:
        self.assertEqual(len(self.policy.query_entities()), 3)
        self.assertEqual(len(self.policy.action_entities()), 2)

    def test_report_changes_action(self) -> None:
        self.policy.update(4, 10.0)
        self.assertIn(4, self.policy.action_entities())
        quota = self.policy.quota_map(30, 70)
        self.assertEqual(quota[4], 70)
        self.assertEqual(sum(value == 70 for value in quota.values()), 2)

    def test_prediction_increases_uncertainty(self) -> None:
        before = self.policy.beliefs[0].variance
        self.policy.predict()
        self.assertGreater(self.policy.beliefs[0].variance, before)


    def test_single_entity_protocol_mode_queries_the_only_entity(self):
        policy = EpiSyncOranPolicy(
            entity_ids=[0],
            query_budget=1,
            selected_for_high_quota=1,
            observation_variance=0.08,
            process_variance=0.05,
        )
        self.assertEqual((0,), policy.action_entities())
        self.assertEqual((0,), policy.query_entities())

if __name__ == "__main__":
    unittest.main()

