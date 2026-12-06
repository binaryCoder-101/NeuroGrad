#!/usr/bin/env bash
# Build the neurograd wheel and copy it into web/public, where the browser app loads it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$ROOT/.venv/bin/python" ]; then PYTHON="$ROOT/.venv/bin/python"; else PYTHON=python3; fi
fi

OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT
"$PYTHON" -m build --wheel --outdir "$OUT" "$ROOT" >/dev/null
WHEEL="$(basename "$OUT"/neurograd-*.whl)"

rm -f "$ROOT"/web/public/neurograd-*.whl
cp "$OUT/$WHEEL" "$ROOT/web/public/"
printf '{"file": "%s"}\n' "$WHEEL" > "$ROOT/web/public/neurograd-wheel.json"
echo "Copied $WHEEL into web/public/"
