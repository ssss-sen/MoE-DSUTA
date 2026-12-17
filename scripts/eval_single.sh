#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
domain="${1:?Pass a noise domain such as NB}"
shift
exec python "$repo/run.py" "$domain" --seed 667 "$@"
