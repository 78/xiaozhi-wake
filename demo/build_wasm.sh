#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/.." && pwd)"

# Locate clang with wasm32 support and wasm-ld (macOS Homebrew or Linux)
CLANG="${CLANG:-}"
if [ -z "$CLANG" ]; then
  for c in /opt/homebrew/opt/llvm@19/bin/clang /opt/homebrew/opt/llvm/bin/clang /usr/local/opt/llvm/bin/clang clang; do
    if command -v "$c" >/dev/null 2>&1 && "$c" --print-targets 2>/dev/null | grep -q wasm32; then
      CLANG="$c"
      break
    fi
  done
fi

WASM_LD="${WASM_LD:-}"
if [ -z "$WASM_LD" ]; then
  for l in /opt/homebrew/opt/lld/bin/wasm-ld /opt/homebrew/bin/wasm-ld /usr/local/opt/lld/bin/wasm-ld wasm-ld; do
    if command -v "$l" >/dev/null 2>&1; then
      WASM_LD="$l"
      break
    fi
  done
fi

if [ -z "$CLANG" ] || [ -z "$WASM_LD" ]; then
  echo "ERROR: Need clang with wasm32 target and wasm-ld (macOS: brew install llvm lld; Ubuntu/Debian: apt install clang lld)" >&2
  exit 1
fi

OUT="$DIR/xiaozhi_wake.wasm"
echo "Compiling xiaozhi-wake C99 -> $OUT ..."
echo "  CLANG   = $CLANG"
echo "  WASM_LD = $WASM_LD"

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

CFLAGS=(
  --target=wasm32
  -O3
  -std=c99
  -ffreestanding
  -fno-builtin
  -fno-exceptions
  -DXZ_WAKE_NO_STDLIB
  -DNDEBUG
  -I"$DIR/wasm_libc"
  -I"$ROOT/include"
  -I"$ROOT/src"
)

SRCS=(
  "$DIR/xz_wake_wasm.c"
  "$ROOT/src/xz_wake.c"
  "$ROOT/src/xz_wake_fbank.c"
  "$ROOT/src/xz_wake_net.c"
  "$ROOT/src/xz_wake_decoder.c"
  "$ROOT/src/xz_wake_vocab.c"
)

OBJS=()
for src in "${SRCS[@]}"; do
  base="$(basename "$src" .c)"
  obj="$TMPDIR/${base}.o"
  "$CLANG" "${CFLAGS[@]}" -c "$src" -o "$obj"
  OBJS+=("$obj")
done

"$WASM_LD" \
  --no-entry \
  --export-dynamic \
  --allow-undefined \
  --gc-sections \
  --strip-all \
  --initial-memory=4194304 \
  --max-memory=16777216 \
  -o "$OUT" \
  "${OBJS[@]}"

ls -lh "$OUT"
