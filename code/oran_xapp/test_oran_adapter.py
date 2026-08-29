"""Offline contract tests for the protocol-facing xApp adapter."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from episync_oran_xapp import (
    build_xapp_class,
    controls_for_observed_entities,
    load_config,
    reports_from_decoded_kpm,
)


class FakeKpm:
    pass


class FakeRc:
    pass


class FakeBase:
    @classmethod
    def start_function(cls, function):
        return function

    def __init__(self, _config, _http_server_port, _rmr_port):
        self.e2sm_kpm = FakeKpm()
        self.e2sm_rc = FakeRc()
        self.my_subscriptions = {}
        self.control_outcome_callback = None

    def set_control_outcome_callback(self, callback):
        self.control_outcome_callback = callback


class OranAdapterContractTest(unittest.TestCase):
    def setUp(self):
        self.config_path = HERE / "configs" / "campaign.json"
        self.single_config_path = HERE / "configs" / "campaign_single_ue_phase0.json"

    def test_locked_config_has_complete_valid_slice_map(self):
        config = load_config(self.config_path)
        self.assertEqual(
            {str(value) for value in config["entity_ids"]},
            set(config["slice_by_entity"]),
        )

    def test_style_2_format_1_measurements_are_bound_to_subscribed_ue(self):
        decoded = {"measData": {"DRB.UEThpDl": [7.0]}}
        self.assertEqual(
            {0: {"measData": decoded["measData"]}},
            reports_from_decoded_kpm(decoded, 2, (0,)),
        )

    def test_single_entity_config_uses_kpm_report_style_2(self):
        config = load_config(self.single_config_path)
        self.assertEqual(2, config["kpm_report_style"])

    def test_score_uses_declared_metric_order_weights_and_normalization(self):
        config = load_config(self.config_path)
        config["normalization"] = {
            "status": "frozen",
            "center": {metric: 1.0 for metric in config["metrics"]},
            "scale": {metric: 2.0 for metric in config["metrics"]},
        }
        with tempfile.TemporaryDirectory() as directory:
            xapp_type = build_xapp_class(FakeBase)
            xapp = xapp_type(config, Path(directory), 8090, 4560)
            measurements = {
                metric: [3.0] for metric in config["metrics"]
            }
            self.assertAlmostEqual(
                sum(config["score_weights"]),
                xapp._score_from_kpm(measurements),
            )

    def test_control_ack_is_persisted(self):
        config = load_config(self.config_path)
        config["audit_jsonl"] = "ack.jsonl"
        with tempfile.TemporaryDirectory() as directory:
            xapp_type = build_xapp_class(FakeBase)
            xapp = xapp_type(config, Path(directory), 8090, 4560)
            xapp.control_outcome_callback(
                "acknowledge",
                "gnbd_test",
                {"message type": 12041, "subscription id": -1},
            )
            event = json.loads(
                (Path(directory) / "ack.jsonl").read_text(encoding="utf-8")
            )
            self.assertEqual("ric_control_ack", event["event"])
            self.assertEqual(12041, event["rmr_message_type"])


    def test_controls_are_restricted_to_currently_observed_entities(self):
        quota = {0: 70, 1: 30, 2: 30}
        self.assertEqual(
            {0: 70},
            controls_for_observed_entities(quota, {0}),
        )
        self.assertEqual(
            {},
            controls_for_observed_entities(quota, set()),
        )

if __name__ == "__main__":
    unittest.main()
