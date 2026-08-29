"""Unit tests for paired-seed and actual-E2-byte campaign gates."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from audit_campaign import audit_manifest


class CampaignAuditTest(unittest.TestCase):
    def _campaign(self, second_bytes: int):
        temporary = tempfile.TemporaryDirectory()
        base = Path(temporary.name)
        runs = []
        for seed in (1, 2):
            for method, size in (("voi", 1000), ("episync", second_bytes)):
                report = base / f"{method}_{seed}.json"
                report.write_text(
                    json.dumps(
                        {
                            "paper_evidence_eligible": True,
                            "total_e2_bytes": size,
                        }
                    ),
                    encoding="utf-8",
                )
                runs.append(
                    {
                        "scenario": "shift",
                        "budget": 3,
                        "method": method,
                        "seed": seed,
                        "qa_report": report.name,
                    }
                )
        manifest = {
            "required_methods": ["voi", "episync"],
            "required_paired_seeds": 2,
            "byte_tolerance": 0.02,
            "runs": runs,
        }
        return temporary, base, manifest

    def test_two_percent_byte_matched_campaign_passes(self):
        temporary, base, manifest = self._campaign(1020)
        try:
            report = audit_manifest(manifest, base)
            self.assertEqual("pass", report["status"])
        finally:
            temporary.cleanup()

    def test_excess_byte_spread_fails(self):
        temporary, base, manifest = self._campaign(1021)
        try:
            report = audit_manifest(manifest, base)
            self.assertEqual("fail", report["status"])
            self.assertTrue(any("spread" in error for error in report["errors"]))
        finally:
            temporary.cleanup()


if __name__ == "__main__":
    unittest.main()
