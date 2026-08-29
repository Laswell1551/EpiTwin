"""Tests for seed-disjoint KPM normalization freezing."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from freeze_normalization import frozen_normalization


class FreezeNormalizationTest(unittest.TestCase):
    def test_median_iqr_and_hash_manifest_are_frozen(self):
        metrics = ["a", "b", "c"]
        config = {"metrics": metrics}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "development.jsonl"
            lines = []
            for index in range(120):
                lines.append(
                    json.dumps(
                        {
                            "event": "ric_indication",
                            "metric_sums": {
                                "0": {
                                    "a": float(index),
                                    "b": float(2 * index + 1),
                                    "c": float(3 * index + 2),
                                }
                            },
                        }
                    )
                )
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            result = frozen_normalization([path], config)
            self.assertEqual("frozen", result["status"])
            self.assertEqual(120, result["counts"]["a"])
            self.assertGreater(result["scale"]["c"], result["scale"]["a"])
            self.assertEqual(64, len(result["development_sha256"][str(path)]))

    def test_insufficient_development_reports_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "short.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "event": "ric_indication",
                        "metric_sums": {"0": {"a": 1.0}},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                frozen_normalization([path], {"metrics": ["a"]})


if __name__ == "__main__":
    unittest.main()
