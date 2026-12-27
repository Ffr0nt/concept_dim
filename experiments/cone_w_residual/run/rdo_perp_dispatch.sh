#!/usr/bin/env bash
# Хватает свободные GPU и ставит на них оставшиеся модели RDO⊥w.
#   bash run/rdo_perp_dispatch.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$(cd "$ROOT/../../.." && pwd)/shared-refusal-component"
mkdir -p "$ROOT/artifacts/rdo_perp/logs"
exec "$SRC/.venv/bin/python" -u "$ROOT/run/rdo_perp_dispatch.py" "$@"
