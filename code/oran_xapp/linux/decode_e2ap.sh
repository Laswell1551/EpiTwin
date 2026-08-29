#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
  echo "usage: $0 INPUT.pcap OUTPUT.csv" >&2
  exit 2
fi

input_pcap=$1
output_csv=$2

if [[ ! -f "$input_pcap" ]]; then
  echo "missing PCAP: $input_pcap" >&2
  exit 3
fi
if ! command -v tshark >/dev/null 2>&1; then
  echo "tshark is required" >&2
  exit 4
fi

mkdir -p "$(dirname "$output_csv")"
tshark -r "$input_pcap" \
  -o 'uat:user_dlts:"User 8 (DLT=155)","e2ap","0","","0",""' \
  -Y e2ap -T fields \
  -E header=y -E separator=, -E quote=d -E occurrence=f \
  -e frame.number \
  -e frame.time_epoch \
  -e frame.len \
  -e _ws.col.Info > "$output_csv"

echo "Decoded E2AP frame ledger: $output_csv"
