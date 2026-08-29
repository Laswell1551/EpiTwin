import unittest

from run_switchback_selector import SwitchbackSelector


class SwitchbackSelectorTests(unittest.TestCase):
    @staticmethod
    def run_until_pairs(
        selector: SwitchbackSelector,
        pairs: int,
        loss_v: float,
        loss_x: float,
    ) -> None:
        while selector.completed_pairs < pairs:
            mode = selector.begin_slot(True)
            selector.observe(loss_x if mode == "x" else loss_v)

    def test_no_alarm_is_pure_v(self) -> None:
        selector = SwitchbackSelector(1)
        for _ in range(100):
            self.assertEqual(selector.begin_slot(False), "v")
            selector.observe(3.0)
        self.assertFalse(selector.enabled)
        self.assertEqual(selector.completed_pairs, 0)

    def test_update_is_delayed_until_both_blocks_finish(self) -> None:
        selector = SwitchbackSelector(2)
        for _ in range(2 * selector.block_len - 1):
            mode = selector.begin_slot(True)
            selector.observe(0.5 if mode == "x" else 1.0)
        self.assertEqual(selector.completed_pairs, 0)
        mode = selector.begin_slot(True)
        selector.observe(0.5 if mode == "x" else 1.0)
        self.assertEqual(selector.completed_pairs, 1)

    def test_beneficial_mode_activates_after_six_pairs(self) -> None:
        selector = SwitchbackSelector(3)
        self.run_until_pairs(selector, selector.min_pairs, 1.0, 0.5)
        self.assertEqual(selector.phase, "deploy")
        self.assertEqual(selector.current_mode, "x")
        self.assertEqual(selector.activations, 1)
        self.assertLess(selector.last_upper_d, -0.01)

    def test_adverse_mode_defaults_to_v(self) -> None:
        selector = SwitchbackSelector(4)
        self.run_until_pairs(selector, selector.min_pairs, 1.0, 1.2)
        self.assertEqual(selector.phase, "deploy")
        self.assertEqual(selector.current_mode, "v")
        self.assertEqual(selector.activations, 0)
        self.assertEqual(selector.rule_violations, 0)

    def test_periodic_reaudit_starts_after_deployment(self) -> None:
        selector = SwitchbackSelector(5)
        self.run_until_pairs(selector, selector.min_pairs, 1.0, 0.5)
        for _ in range(selector.deploy_blocks * selector.block_len):
            mode = selector.begin_slot(True)
            selector.observe(0.5 if mode == "x" else 1.0)
        self.assertEqual(selector.phase, "audit")
        self.assertEqual(selector.completed_pairs, selector.min_pairs)


if __name__ == "__main__":
    unittest.main()
