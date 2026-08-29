#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This bootstrap must run on Ubuntu Linux." >&2
  exit 2
fi

required=(git docker python3 tshark)
missing=()
for command_name in "${required[@]}"; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    missing+=("$command_name")
  fi
done

if (( ${#missing[@]} > 0 )); then
  printf 'Missing prerequisites: %s\n' "${missing[*]}" >&2
  exit 3
fi

if ! docker compose version >/dev/null 2>&1; then
  echo "Docker Compose v2 is required." >&2
  exit 4
fi

if ! grep -q sctp /proc/modules && [[ ! -d /proc/sys/net/sctp ]]; then
  echo "SCTP kernel support is not active." >&2
  exit 5
fi

echo "Ubuntu O-RAN prerequisite audit passed."

