#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-"$ROOT_DIR/build"}"
OUT_FILE="${OUT_FILE:-"$ROOT_DIR/results/bitonic_ring_summary.csv"}"

cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --target bitonic_ring_sim -j

BIN="$BUILD_DIR/bitonic_ring_sim"
mkdir -p "$(dirname "$OUT_FILE")"

"$BIN" --mode nproc --n 16 --seed 1 > "$OUT_FILE"
"$BIN" --mode nproc --n 64 --seed 1 --no-header >> "$OUT_FILE"
"$BIN" --mode nproc --n 256 --seed 1 --no-header >> "$OUT_FILE"
"$BIN" --mode pproc --n 64 --p 4 --seed 1 --no-header >> "$OUT_FILE"
"$BIN" --mode pproc --n 256 --p 8 --seed 1 --no-header >> "$OUT_FILE"
"$BIN" --mode pproc --n 1024 --p 16 --seed 1 --no-header >> "$OUT_FILE"

echo "Wrote $OUT_FILE"
