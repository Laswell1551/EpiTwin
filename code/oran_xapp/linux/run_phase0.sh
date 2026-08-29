#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 || $# > 5 )); then
  echo "usage: $0 PROJECT_ROOT E2_NODE_ID GNB_E2AP.pcap [DURATION_SECONDS] [CONFIG_RELATIVE_TO_PROJECT]" >&2
  exit 2
fi

project_root=$(realpath "$1")
e2_node_id=$2
pcap_path=$(realpath "$3")
duration=${4:-120}
config_relative=${5:-oran_xapp/configs/campaign.json}
config_path=$(realpath "$project_root/$config_relative")
audit_jsonl=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["audit_jsonl"])' "$config_path")
oran_root="$project_root/oran_xapp"
case "$config_path" in
  "$oran_root"/*) ;;
  *)
    echo "configuration must be inside $oran_root" >&2
    exit 2
    ;;
esac
container_config="/opt/episync/${config_path#"$oran_root/"}"
ric_root="$project_root/external_baselines/oran-sc-ric"
timestamp=$(date -u +%Y%m%dT%H%M%SZ)
run_name="phase0_${timestamp}"
host_output="$project_root/results/oran_xapp/$run_name"
container_output="/opt/episync-results/$run_name"

"$project_root/oran_xapp/linux/bootstrap.sh"
mkdir -p "$host_output"

compose=(
  docker compose
  -f "$ric_root/docker-compose.yml"
  -f "$project_root/oran_xapp/docker-compose.episync.yml"
)
if [[ ${EPISYNC_REBUILD:-0} == 1 ]]; then
  build_mode=(--build)
else
  build_mode=(--no-build)
fi
"${compose[@]}" --project-directory "$ric_root" up -d "${build_mode[@]}"

set +e
"${compose[@]}" --project-directory "$ric_root" exec -T python_xapp_runner \
  timeout --signal=INT --kill-after=15s "${duration}s" \
  python3 /opt/episync/episync_oran_xapp.py \
    --config "$container_config" \
    --project-root "$container_output" \
    --oran-sc-ric-root /opt \
    --e2-node-id "$e2_node_id"
xapp_status=$?
set -e
if [[ $xapp_status -ne 0 && $xapp_status -ne 124 ]]; then
  echo "xApp exited with status $xapp_status" >&2
  exit "$xapp_status"
fi

decoded_csv="$host_output/e2ap_frames.csv"
"$project_root/oran_xapp/linux/decode_e2ap.sh" "$pcap_path" "$decoded_csv"
python3 "$project_root/oran_xapp/qa_phase0.py" \
  "$host_output/$audit_jsonl" \
  --decoded-e2ap-csv "$decoded_csv" \
  --config "$config_path" \
  --output "$host_output/qa_report.json"

echo "Phase-0 evidence package: $host_output"
