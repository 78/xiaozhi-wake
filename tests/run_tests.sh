#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${TMPDIR:-/tmp}/test_xz_wake_bin_$$"

cc -std=c99 -O2 -Wall -Wextra -Werror \
    -I"$ROOT/include" \
    "$ROOT/src/xz_wake.c" \
    "$ROOT/src/xz_wake_fbank.c" \
    "$ROOT/src/xz_wake_net.c" \
    "$ROOT/src/xz_wake_decoder.c" \
    "$ROOT/src/xz_wake_vocab.c" \
    "$ROOT/tests/test_xz_wake.c" \
    -lm -o "$OUT"

"$OUT" "$@"
rm -f "$OUT"
