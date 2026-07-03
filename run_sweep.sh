#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  ./run_sweep.sh [short|medium|full] [output-root]

Defaults:
  preset: short
  output-root: outputs/sweeps

Examples:
  ./run_sweep.sh
  ./run_sweep.sh medium
  ./run_sweep.sh full outputs/custom_sweeps
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

PRESET="${1:-short}"
OUTPUT_ROOT="${2:-outputs/sweeps}"

if [[ -x ".venv/bin/python" ]]; then
  PYTHON_BIN=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  echo "Could not find python3 or .venv/bin/python" >&2
  exit 1
fi

COMMON_ARGS=(--plot --seed 7)
EXPORT_GIF_ARGS=()

if [[ "$PRESET" == "full" ]]; then
  EXPORT_GIF_ARGS=(--export-gif)
fi

case "$PRESET" in
  short)
    EXP01_ARGS=(--generations 6 --population 16 --eval-episodes 4 --fitness-epochs 8)
    EXP02_ARGS=(--generations 12 --population 24 --eval-episodes 6 --fitness-epochs 10)
    EXP03_ARGS=(--generations 4 --population 10 --eval-episodes 3 --fitness-epochs 6)
    ;;
  medium)
    EXP01_ARGS=(--generations 15 --population 32 --eval-episodes 6 --fitness-epochs 12)
    EXP02_ARGS=(--generations 24 --population 40 --eval-episodes 8 --fitness-epochs 14)
    EXP03_ARGS=(--generations 10 --population 16 --eval-episodes 5 --fitness-epochs 10)
    ;;
  full)
    EXP01_ARGS=(--generations 25 --population 64 --eval-episodes 10 --fitness-epochs 20)
    EXP02_ARGS=(--generations 40 --population 80 --eval-episodes 12 --fitness-epochs 24)
    EXP03_ARGS=(--generations 25 --population 64 --eval-episodes 10 --fitness-epochs 20)
    ;;
  *)
    echo "Unknown preset: $PRESET" >&2
    usage >&2
    exit 1
    ;;
esac

RUN_ROOT="${OUTPUT_ROOT%/}/${PRESET}"
mkdir -p "$RUN_ROOT"

run_compare() {
  local experiment="$1"
  local output_dir="$2"
  shift 2
  echo
  echo "== Running $experiment =="
  echo "output: $output_dir"
  "$PYTHON_BIN" main.py "$experiment" "${COMMON_ARGS[@]}" "${EXPORT_GIF_ARGS[@]}" --output-dir "$output_dir" "$@"
}

run_compare "compare-exp01" "$RUN_ROOT/compare_exp01" "${EXP01_ARGS[@]}"
run_compare "compare-exp02" "$RUN_ROOT/compare_exp02" "${EXP02_ARGS[@]}"
run_compare "compare-exp03" "$RUN_ROOT/compare_exp03" "${EXP03_ARGS[@]}"

echo
echo "Sweep complete."
echo "preset: $PRESET"
echo "outputs: $RUN_ROOT"
