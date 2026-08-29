"""Synthetic reconciliation tests for E2AP/xApp audit logic."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from qa_phase0 import audit, load_e2ap_frames


class Phase0AuditTest(unittest.TestCase):
    def setUp(self):
        self.events = [
            {"event": "xapp_start"},
            {"event": "subscription_create_requested"},
            {"event": "ric_indication"},
            {"event": "ric_control_requested"},
            {"event": "ric_control_ack"},
        ]
        self.config = {"normalization": {"status": "frozen"}}

    def _frames(self, extra_messages=()):
        messages = (
            "E2 Setup Request",
            "E2 Setup Response",
            "RIC Subscription Request",
            "RIC Subscription Response",
            "RIC Indication",
            "RIC Control Request",
            "RIC Control Acknowledge",
        ) + tuple(extra_messages)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "e2ap.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "frame.number",
                        "frame.time_epoch",
                        "frame.len",
                        "_ws.col.Info",
                    ),
                )
                writer.writeheader()
                for index, message in enumerate(messages, start=1):
                    writer.writerow(
                        {
                            "frame.number": index,
                            "frame.time_epoch": 1000 + index,
                            "frame.len": 100 + index,
                            "_ws.col.Info": message,
                        }
                    )
            return load_e2ap_frames(path)

    def test_matching_frozen_run_is_evidence_eligible(self):
        report = audit(self.events, self._frames(), self.config)
        self.assertEqual("pass", report["status"])
        self.assertTrue(report["paper_evidence_eligible"])
        self.assertEqual(1, report["e2ap_counts"]["ric_control_ack"])
        self.assertGreater(report["total_e2_bytes"], 0)

    def test_phase0_normalization_blocks_paper_eligibility(self):
        config = json.loads(json.dumps(self.config))
        config["normalization"]["status"] = "phase0_only"
        report = audit(self.events, self._frames(), config)
        self.assertEqual("pass", report["status"])
        self.assertFalse(report["paper_evidence_eligible"])

    def test_missing_ack_fails_protocol_reconciliation(self):
        report = audit(self.events[:-1], self._frames(), self.config)
        self.assertEqual("fail", report["status"])
        self.assertTrue(any("ACK" in error for error in report["errors"]))

    def test_indication_inside_delete_exchange_is_separately_accounted(self):
        frames = self._frames(
            (
                "RIC Subscription Delete Request",
                "RIC Indication",
                "RIC Subscription Delete Response",
            )
        )
        report = audit(self.events, frames, self.config)
        self.assertEqual("pass", report["status"])
        self.assertEqual(2, report["e2ap_counts"]["ric_indication"])
        self.assertEqual(1, report["active_e2ap_counts"]["ric_indication"])
        self.assertEqual(1, report["termination_window_indication_count"])
        self.assertEqual([9], report["termination_window_indication_frames"])

    def test_extra_indication_before_delete_request_still_fails(self):
        frames = self._frames(
            (
                "RIC Indication",
                "RIC Subscription Delete Request",
                "RIC Subscription Delete Response",
            )
        )
        report = audit(self.events, frames, self.config)
        self.assertEqual("fail", report["status"])
        self.assertEqual(0, report["termination_window_indication_count"])
        self.assertTrue(any("count mismatch" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
