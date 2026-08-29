#!/usr/bin/env python3
"""Phase-0 E2 plumbing adapter for the EpiSync O-RAN xApp.

This adapter intentionally keeps the robust gate disabled until real KPM
conditional thresholds are calibrated. It exercises only auditable operations:
Style-5 KPM subscriptions, RIC Indication decoding, decision-VoI query rotation,
and acknowledged E2SM-RC quota requests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys
import time
from typing import Any

from policy_core import EpiSyncOranPolicy


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    gate = config.get("gate", {})
    if gate.get("enabled") and not gate.get("thresholds"):
        raise ValueError("the robust gate cannot be enabled without frozen thresholds")
    entities = {str(int(value)) for value in config["entity_ids"]}
    report_style = int(config.get("kpm_report_style", 5))
    if report_style not in {2, 5}:
        raise ValueError("KPM report style must be 2 or 5")
    if report_style == 2 and len(entities) != 1:
        raise ValueError("KPM report style 2 requires exactly one entity")
    slices = config.get("slice_by_entity", {})
    if set(slices) != entities:
        raise ValueError("slice_by_entity must contain exactly one S-NSSAI per entity")
    for entity, slice_id in slices.items():
        sst = slice_id.get("sst")
        sd = slice_id.get("sd")
        if not isinstance(sst, int) or not 0 <= sst <= 0xFF:
            raise ValueError(f"invalid SST for entity {entity}")
        if not isinstance(sd, int) or not 0 <= sd <= 0xFFFFFF:
            raise ValueError(f"invalid SD for entity {entity}")
    metrics = config["metrics"]
    weights = config["score_weights"]
    normalization = config.get("normalization", {})
    if len(weights) != len(metrics):
        raise ValueError("score_weights must align with metrics")
    if set(normalization.get("center", {})) != set(metrics):
        raise ValueError("normalization centers must align with metrics")
    if set(normalization.get("scale", {})) != set(metrics):
        raise ValueError("normalization scales must align with metrics")
    if any(float(normalization["scale"][metric]) <= 0.0 for metric in metrics):
        raise ValueError("every normalization scale must be positive")
    return config


def append_event(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def controls_for_observed_entities(
    quota: dict[int, int], observed_entities: set[int]
) -> dict[int, int]:
    """Restrict native controls to UEs decoded in the current indication."""
    return {
        entity: maximum
        for entity, maximum in quota.items()
        if entity in observed_entities
    }


def reports_from_decoded_kpm(
    decoded: dict[str, Any], report_style: int, entity_ids: tuple[int, ...]
) -> dict[Any, Any]:
    """Attach Style-2 Format-1 measurements to its subscribed single UE."""
    if "ueMeasData" in decoded:
        return decoded["ueMeasData"]
    if report_style == 2 and "measData" in decoded and len(entity_ids) == 1:
        return {entity_ids[0]: {"measData": decoded["measData"]}}
    return {}

def build_xapp_class(xapp_base: type):
    class EpiSyncXapp(xapp_base):
        def __init__(
            self,
            config: dict[str, Any],
            root: Path,
            http_server_port: int,
            rmr_port: int,
        ) -> None:
            super().__init__("", http_server_port, rmr_port)
            self.config = config
            self.root = root
            self.audit_path = root / config["audit_jsonl"]
            self.policy = EpiSyncOranPolicy(
                entity_ids=config["entity_ids"],
                query_budget=config["query_budget"],
                selected_for_high_quota=config["selected_for_high_quota"],
                observation_variance=config["observation_variance"],
                process_variance=config["process_variance"],
            )
            self.active_queries: tuple[int, ...] = self.policy.query_entities()
            self.e2_node_id = ""
            self.epoch = 0
            self.set_control_outcome_callback(self.on_control_outcome)

        def _log(self, event_type: str, **payload: Any) -> None:
            append_event(
                self.audit_path,
                {
                    "wall_time_ns": time.time_ns(),
                    "epoch": self.epoch,
                    "event": event_type,
                    **payload,
                },
            )

        def _clear_subscriptions(self) -> None:
            subscription_ids = {
                wrapper.subscription_id
                for wrapper in list(self.my_subscriptions.values())
                if wrapper.subscription_id is not None
            }
            for subscription_id in subscription_ids:
                self.unsubscribe(subscription_id)
                self._log("subscription_delete_requested", subscription_id=subscription_id)
            self.my_subscriptions.clear()

        def on_control_outcome(
            self,
            outcome: str,
            e2_agent_id: str,
            summary: dict[str, Any],
        ) -> None:
            """Persist protocol-visible RC outcomes instead of console-only ACKs."""
            self._log(
                "ric_control_ack" if outcome == "acknowledge" else "ric_control_failure",
                e2_agent_id=e2_agent_id,
                rmr_message_type=int(summary["message type"]),
                subscription_id=int(summary.get("subscription id", -1)),
            )

        def _subscribe(self, entity_ids: tuple[int, ...]) -> None:
            callback = lambda agent, subscription, header, message: self.on_kpm(
                agent, subscription, header, message
            )
            if int(self.config.get("kpm_report_style", 5)) == 2:
                self.e2sm_kpm.subscribe_report_service_style_2(
                    self.e2_node_id,
                    self.config["epoch_ms"],
                    entity_ids[0],
                    self.config["metrics"],
                    self.config["granularity_ms"],
                    callback,
                )
            else:
                self.e2sm_kpm.subscribe_report_service_style_5(
                    self.e2_node_id,
                    self.config["epoch_ms"],
                    list(entity_ids),
                    self.config["metrics"],
                    self.config["granularity_ms"],
                    callback,
                )
            self._log(
                "subscription_create_requested",
                entity_ids=list(entity_ids),
                metrics=self.config["metrics"],
            )

        def _score_from_kpm(
            self, measurements: dict[str, list[float]]
        ) -> float:
            """Apply the declared ordered weights to explicit normalization."""
            normalization = self.config["normalization"]
            score = 0.0
            for metric, weight in zip(
                self.config["metrics"], self.config["score_weights"]
            ):
                raw = float(sum(measurements.get(metric, [])))
                centered = raw - float(normalization["center"][metric])
                standardized = centered / float(normalization["scale"][metric])
                score += float(weight) * standardized
            return score

        def on_kpm(
            self,
            e2_agent_id: str,
            subscription_id: int,
            indication_header: Any,
            indication_message: Any,
        ) -> None:
            decoded_header = self.e2sm_kpm.extract_hdr_info(indication_header)
            decoded = self.e2sm_kpm.extract_meas_data(indication_message)
            reports = reports_from_decoded_kpm(
                decoded,
                int(self.config.get("kpm_report_style", 5)),
                self.active_queries,
            )
            innovations: dict[int, float] = {}
            scores: dict[int, float] = {}
            metric_sums: dict[int, dict[str, float]] = {}
            for raw_entity, report in reports.items():
                entity = int(raw_entity)
                if entity not in self.policy.beliefs:
                    continue
                measurements = report.get("measData", {})
                metric_sums[entity] = {
                    metric: float(sum(measurements.get(metric, [])))
                    for metric in self.config["metrics"]
                }
                score = self._score_from_kpm(measurements)
                scores[entity] = score
                innovations[entity] = self.policy.update(entity, score)
            self._log(
                "ric_indication",
                e2_agent_id=e2_agent_id,
                subscription_id=subscription_id,
                collection_time=str(decoded_header.get("colletStartTime")),
                observed_entities=sorted(innovations),
                metric_sums=metric_sums,
                decision_scores=scores,
                standardized_innovations=innovations,
            )

            quota = controls_for_observed_entities(
                self.policy.quota_map(
                    self.config["low_maximum_prb_ratio"],
                    self.config["high_maximum_prb_ratio"],
                ),
                set(innovations),
            )
            for entity, maximum in quota.items():
                slice_id = self.config["slice_by_entity"][str(entity)]
                self.e2sm_rc.control_slice_level_prb_quota(
                    self.e2_node_id,
                    entity,
                    min_prb_ratio=self.config["minimum_prb_ratio"],
                    max_prb_ratio=maximum,
                    dedicated_prb_ratio=self.config["dedicated_prb_ratio"],
                    ack_request=1,
                    plmn_string=self.config["plmn"],
                    sst=int(slice_id["sst"]),
                    sd=int(slice_id["sd"]),
                )
                self._log(
                    "ric_control_requested",
                    entity_id=entity,
                    maximum_prb_ratio=maximum,
                    sst=int(slice_id["sst"]),
                    sd=int(slice_id["sd"]),
                    ack_requested=True,
                )

            self.policy.predict()
            self.epoch += 1
            next_queries = self.policy.query_entities()
            if next_queries != self.active_queries:
                self._clear_subscriptions()
                self.active_queries = next_queries
                self._subscribe(next_queries)

        @xapp_base.start_function
        def start(self, e2_node_id: str) -> None:
            self.e2_node_id = e2_node_id
            self._log(
                "xapp_start",
                e2_node_id=e2_node_id,
                upstream_revision="621ade26251f69a4ad079ba98bb708d8e5aeeb98",
                gate_enabled=bool(self.config["gate"]["enabled"]),
                normalization_status=self.config["normalization"]["status"],
                control_scope="current_indication_observed_entities_only",
            )
            self._subscribe(self.active_queries)

    return EpiSyncXapp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("oran_xapp/configs/campaign.json"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--oran-sc-ric-root", type=Path, required=True)
    parser.add_argument("--e2-node-id", default="gnbd_001_001_00019b_0")
    parser.add_argument("--http-server-port", type=int, default=8090)
    parser.add_argument("--rmr-port", type=int, default=4560)
    args = parser.parse_args()

    xapp_python = args.oran_sc_ric_root / "xApps" / "python"
    container_mount = args.oran_sc_ric_root / "xApps"
    if not (xapp_python / "lib" / "xAppBase.py").exists() and (
        container_mount / "lib" / "xAppBase.py"
    ).exists():
        xapp_python = container_mount
    if not (xapp_python / "lib" / "xAppBase.py").exists():
        raise FileNotFoundError(f"official xApp framework not found at {xapp_python}")
    sys.path.insert(0, str(xapp_python))
    from lib.xAppBase import xAppBase

    config = load_config(args.config)
    xapp_class = build_xapp_class(xAppBase)
    instance = xapp_class(
        config,
        args.project_root,
        args.http_server_port,
        args.rmr_port,
    )
    instance.e2sm_kpm.set_ran_func_id(config["kpm_ran_function_id"])
    instance.e2sm_rc.set_ran_func_id(config["rc_ran_function_id"])
    signal.signal(signal.SIGQUIT, instance.signal_handler)
    signal.signal(signal.SIGTERM, instance.signal_handler)
    signal.signal(signal.SIGINT, instance.signal_handler)
    instance.start(args.e2_node_id)


if __name__ == "__main__":
    main()
