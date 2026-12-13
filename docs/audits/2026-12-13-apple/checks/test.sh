#!/bin/bash
# Run from the repository root at the measured revision, after building the field.
set -euo pipefail
if [[ $# != 2 || ! -e "$1/cob/build/gemm.o" ]]; then
    echo "Usage: bash $0 FIELD NEW_TEST_DIRECTORY" >&2
    exit 2
fi
field=$(cd "$1" && pwd)
mkdir "$2"
out=$(cd "$2" && pwd)
python3 tools/apple-rank/test_score.py

make -s -j3 BUILD_DIR="$out/default" all test
for obj in gemm.o strassen_sme_leaf.o; do
    cmp "$out/default/$obj" "$field/cob/build/$obj"
done
make -s -j3 BUILD_DIR="$out/wide" COB_STRASSEN_SME=ON COB_ENABLE_APPLE_MEDIUM_WIDE=ON test
make -s -j3 BUILD_DIR="$out/off" COB_STRASSEN_SME=OFF test
make -s -j3 BUILD_DIR="$out/portable" test-portable-strassen test-recursive-strassen
python3 tests/check_hk15.py
python3 tests/check_hk15_ragged.py

flags=(-std=c11 -O2 -g -D_DARWIN_C_SOURCE -Wall -Wextra -Wpedantic -Iinclude
       -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all)
cc "${flags[@]}" -mcpu=apple-m4 -march=armv8.7-a+sme+sme2 \
    -c third_party/maxmulsk/strassen_leaf.c -o "$out/leaf.o"
cc "${flags[@]}" -DCOB_USE_NEON=1 -DCOB_WITH_STRASSEN_SME_LEAF=1 \
    -c src/gemm.c -o "$out/gemm.o"
for name in test_apple_pipeline test_gemm; do
    cc "${flags[@]}" "tests/$name.c" "$out/leaf.o" "$out/gemm.o" -o "$out/$name"
    "$out/$name"
done

cmake -S . -B "$out/release" -DCMAKE_BUILD_TYPE=Release -DCOB_STRASSEN_SME=ON
cmake --build "$out/release" -j3
ctest --test-dir "$out/release" --output-on-failure
cmake --install "$out/release" --prefix "$out/install"
cmake -S . -B "$out/debug" -DCMAKE_BUILD_TYPE=Debug
cmake --build "$out/debug" -j3
ctest --test-dir "$out/debug" --output-on-failure
