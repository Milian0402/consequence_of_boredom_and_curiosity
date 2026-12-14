#!/bin/bash
# Inject allocation failures without modifying the library's public entry point.
set -euo pipefail
if [[ $# != 2 || ! -f "$1/src/gemm.c" ]]; then
    echo "Usage: bash tools/apple-pairs/fault.sh SOURCE_DIRECTORY NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
root=$1
out=$2
mkdir "$out"
flags=(-std=c11 -O3 -Wall -Wextra -Wpedantic -I"$root/include" -I"$root/src" -D_DARWIN_C_SOURCE -DCOB_USE_NEON=1)
inject=(-Dmalloc=test_malloc -Dposix_memalign=test_posix_memalign -Daligned_alloc=test_aligned_alloc)
cc "${flags[@]}" "${inject[@]}" -DCOB_WITH_STRASSEN_SME_LEAF=1 \
    -c "$root/src/gemm.c" -o "$out/gemm.o"
cc "${flags[@]}" "${inject[@]}" -mcpu=apple-m4 -march=armv8.7-a+sme+sme2 \
    -c "$root/third_party/maxmulsk/strassen_leaf.c" -o "$out/leaf.o"
cc "${flags[@]}" "$(dirname "$0")/fault.c" "$out/gemm.o" "$out/leaf.o" -o "$out/fault"
"$out/fault"
