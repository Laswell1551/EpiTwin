"""Audit xApp JSONL and decoded E2AP frames before claiming O-RAN evidence."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
from typing import Any


EVENT_REQUIREMENTS = {
    "xapp_start",
    "subscription_create_requested",
    "ric_indication",
    "ric_control_requested",
    "ric_control_ack",
}
E2AP_REQUIREMENTS = {
    "e2_setup_request",
    "e2_setup_response",
    "ric_subscription_request",
    "ric_subscription_response",
    "ric_indication",
    "ric_control_request",
    "ric_control_ack",
}


def classify_e2ap(info: str) -> str | None:
    normalized = re.sub(r"[^a-z0-9]+", "", info.lower())
    patterns = (
        ("e2setuprequest", "e2_setup_request"),
        ("e2setupresponse", "e2_setup_response"),
        ("ricsubscriptionrequest", "ric_subscription_request"),
        ("ricsubscriptionresponse", "ric_subscription_response"),
        ("ricsubscriptiondeleterequest", "ric_subscription_delete_request"),
        ("ricsubscriptiondeleteresponse", "ric_subscription_delete_response"),
        ("ricindication", "ric_indication"),
        ("riccontrolrequest", "ric_control_request"),
        ("riccontrolacknowledge", "ric_control_ack"),
        ("riccontrolack", "ric_control_ack"),
        ("riccontrolfailure", "ric_control_failure"),
    )
    for token, message_type in patterns:
        if token in normalized:
            return message_type
    return None


def load_events(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_e2ap_frames(path: Path) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            info = row.get("_ws.col.Info", row.get("info", ""))
            message_type = classify_e2ap(info)
            if message_type is None:
                continue
            frames.append(
                {
                    "frame_number": int(row.get("frame.number", 0)),
                    "time_epoch": float(row.get("frame.time_epoch", 0.0)),
                    "frame_bytes": int(row.get("frame.len", 0)),
                    "message_type": message_type,
                    "info": info,
                }
            )
    return frames


def count_by(values: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        name = str(value[key])
        counts[name] = counts.get(name, 0) + 1
    return counts


def split_termination_window_indications(
    frames: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, int]]]:
    """Separate indications strictly bracketed by subscription-delete exchanges."""
    requests = [
        frame
        for frame in frames
        if frame["message_type"] == "ric_subscription_delete_request"
    ]
    responses = [
        frame
        for frame in frames
        if frame["message_type"] == "ric_subscription_delete_response"
    ]
    windows: list[dict[str, int]] = []
    response_index = 0
    for request in requests:
        while (
            response_index < len(responses)
            and responses[response_index]["frame_number"] <= request["frame_number"]
        ):
            response_index += 1
        if response_index >= len(responses):
            break
        response = responses[response_index]
        windows.append(
            {
                "request_frame": int(request["frame_number"]),
                "response_frame": int(response["frame_number"]),
            }
        )
        response_index += 1

    termination: list[dict[str, Any]] = []
    active: list[dict[str, Any]] = []
    for frame in frames:
        if frame["message_type"] != "ric_indication":
            active.append(frame)
            continue
        frame_number = int(frame["frame_number"])
        in_termination = any(
            window["request_frame"] < frame_number < window["response_frame"]
            for window in windows
        )
        (termination if in_termination else active).append(frame)
    return active, termination, windows


def audit(
    events: list[dict[str, Any]],
    frames: list[dict[str, Any]] | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    event_counts = count_by(events, "event")
    missing_events = EVENT_REQUIREMENTS - set(event_counts)
    errors.extend(f"missing xApp event {name}" for name in sorted(missing_events))
    if event_counts.get("ric_control_failure", 0) > 0:
        errors.append("xApp recorded RIC Control failures")
    if event_counts.get("ric_control_requested", 0) != event_counts.get(
        "ric_control_ack", 0
    ):
        errors.append("xApp Control Request/ACK counts differ")

    normalization_status = config.get("normalization", {}).get("status")
    frozen_normalization = normalization_status == "frozen"
    e2ap_counts: dict[str, int] = {}
    e2ap_bytes: dict[str, int] = {}
    total_e2_bytes = 0
    decoded_status = "not_provided"
    active_e2ap_counts: dict[str, int] = {}
    termination_window_indications: list[dict[str, Any]] = []
    subscription_delete_windows: list[dict[str, int]] = []
    if frames is not None:
        e2ap_counts = count_by(frames, "message_type")
        (
            active_frames,
            termination_window_indications,
            subscription_delete_windows,
        ) = split_termination_window_indications(frames)
        active_e2ap_counts = count_by(active_frames, "message_type")
        for frame in frames:
            name = str(frame["message_type"])
            size = int(frame["frame_bytes"])
            e2ap_bytes[name] = e2ap_bytes.get(name, 0) + size
            total_e2_bytes += size
        missing_e2ap = E2AP_REQUIREMENTS - set(e2ap_counts)
        errors.extend(
            f"decoded E2AP missing {name}" for name in sorted(missing_e2ap)
        )
        if e2ap_counts.get("ric_control_failure", 0) > 0:
            errors.append("decoded E2AP contains RIC Control Failure")
        reconciliations = (
            ("ric_indication", "ric_indication"),
            ("ric_control_requested", "ric_control_request"),
            ("ric_control_ack", "ric_control_ack"),
        )
        for event_name, message_name in reconciliations:
            decoded_count = (
                active_e2ap_counts.get(message_name, 0)
                if message_name == "ric_indication"
                else e2ap_counts.get(message_name, 0)
            )
            if event_counts.get(event_name, 0) != decoded_count:
                errors.append(
                    f"count mismatch: xApp {event_name}="
                    f"{event_counts.get(event_name, 0)}, E2AP {message_name}="
                    f"{decoded_count}"
                )
        decoded_status = "pass" if not missing_e2ap else "fail"

    protocol_pass = not errors
    paper_evidence_eligible = bool(
        protocol_pass and frames is not None and frozen_normalization
    )
    eligibility_blockers: list[str] = []
    if frames is None:
        eligibility_blockers.append("decoded E2AP CSV not provided")
    if not frozen_normalization:
        eligibility_blockers.append("metric normalization is not frozen")
    return {
        "status": "pass" if protocol_pass else "fail",
        "event_counts": event_counts,
        "decoded_e2ap_status": decoded_status,
        "e2ap_counts": e2ap_counts,
        "active_e2ap_counts": active_e2ap_counts,
        "termination_window_indication_count": len(
            termination_window_indications
        ),
        "termination_window_indication_frames": [
            int(frame["frame_number"]) for frame in termination_window_indications
        ],
        "subscription_delete_windows": subscription_delete_windows,
        "e2ap_bytes": e2ap_bytes,
        "total_e2_bytes": total_e2_bytes,
        "normalization_status": normalization_status,
        "errors": errors,
        "paper_evidence_eligible": paper_evidence_eligible,
        "eligibility_blockers": eligibility_blockers,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("events", type=Path)
    parser.add_argument("--decoded-e2ap-csv", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("oran_xapp/configs/campaign.json"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    events = load_events(args.events)
    frames = (
        load_e2ap_frames(args.decoded_e2ap_csv)
        if args.decoded_e2ap_csv is not None
        else None
    )
    config = json.loads(args.config.read_text(encoding="utf-8"))
    report = audit(events, frames, config)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
