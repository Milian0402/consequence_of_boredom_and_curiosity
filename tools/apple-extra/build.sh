#!/bin/bash
# Supplementary challengers. Leave the original comparison field untouched.
set -euo pipefail
if [[ $# != 1 || $(uname -sm) != "Darwin arm64" ]]; then
    echo "Usage on Apple Silicon: bash build.sh NEW_DIRECTORY" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")" && pwd)
mkdir "$1"
cd "$1"
mkdir upstream src
fetch() {
    local project=$1 hash=$2 name=${1##*/} clone
    clone=${EXTRA_SOURCES:-$PWD/upstream}/$name
    if [[ ! -d "$clone" && -z "${EXTRA_SOURCES:-}" ]]; then
        git init -q "$clone"
        git -C "$clone" fetch --quiet --depth=1 "https://github.com/$project.git" "$hash"
    fi
    test "$(git -C "$clone" rev-parse "$hash^{commit}")" = "$hash"
    mkdir "src/$name"
    git -C "$clone" archive "$hash" | tar -xf - -C "src/$name"
    echo "https://github.com/$project $hash" >> revisions.txt
}

fetch tesch1/MTGEMM-A a22bf96d6bbdc2d146a98046784f62bf89c18fbc
fetch electricapp/sme-gemm 7240075cb026749b8030a9e6b6c74be638aae40f
fetch usercoffee123/rust_blas 5ef25bdd65232d75f0203e6ba79597d5cf14dbe8
fetch NaregAmirianMegan/SME2_GEMM 52936e1631c9f12595832167ed4d6f58b8f69d14
fetch huanglsh/KIRBYMM 9ce0646a7db8a2fffce4f6900590cac3f5223fc0
fetch March-Ga/apple-sme-gemm dce2ecbadc4da9c73054d22f1390dc37c0947bb2
fetch d45h71/SME-GDB-GEMM 448e1b2092c9b0d274ad0e68e2751ca970467141
cc --version >>revisions.txt
rustc --version >>revisions.txt

# Each build uses the project's native Apple flags.
mt=src/MTGEMM-A
c++ -O3 -std=c++17 -DNDEBUG -march=armv8.6-a+sme2+sme-f64f64 -DMT_WITH_SME \
    -I"$mt/include" "$mt/src/"{mtgemm,model,threads,dispatch}.cpp "$root/public.cpp" -DMT \
    -dynamiclib -o mt.dylib

electric=src/sme-gemm/csrc
flags=(-O3 -std=c++2c -fno-exceptions -fno-rtti -mcpu=apple-m4 -ffp-contract=fast -fblocks)
c++ "${flags[@]}" -fvisibility=hidden -include "$root/serial.h" \
    -c "$electric/gemm_f32.cc" -o electric.o
c++ "${flags[@]}" -I"$electric" "$root/public.cpp" -DELECTRIC electric.o \
    -Wl,-dead_strip -dynamiclib -o electric.dylib

rust=src/rust_blas/backends/sme
cc -mmacosx-version-min=11.0 -O3 -march=armv8.5-a+sme -c "$rust/kernel.c" -o rust.o
# rustc omits the native compiler runtime that supplies SME context saves.
rt=$(cc --print-file-name=libclang_rt.osx.a)
test -f "$rt"
rustflags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C panic=abort)
rustc "${rustflags[@]}" --crate-type=rlib --crate-name blas_rust_sme "$rust/src/lib.rs" \
    -o libblas_rust_sme.rlib
rustc "${rustflags[@]}" --crate-type=cdylib --extern blas_rust_sme=libblas_rust_sme.rlib \
    -C link-arg=rust.o -C link-arg="$rt" "$root/rust.rs" -o rust.dylib

tiles=src/SME2_GEMM/include
# The upstream vertical store swaps the two off-diagonal 16x16
# blocks. Change only the transpose tile index in the extracted build.
python3 - "$tiles/sme2_gemm/sme2_za_ops.h" <<'PYTHON'
from pathlib import Path
import sys
header = Path(sys.argv[1])
code = header.read_text()
old = "TILE_ID = TILE_ROW * R + TILE_COL;"
if code.count(old) != 1:
    raise RuntimeError("unexpected vertical store in SME2_GEMM")
header.write_text(code.replace(old, "TILE_ID = TILE_COL * R + TILE_ROW;"))
PYTHON
echo "SME2_GEMM corrected vertical transpose tile index" >>revisions.txt
c++ -O3 -std=c++23 -DNDEBUG -mcpu=apple-m4 -march=native+sme2 -I"$tiles/sme2_gemm" \
    -I"$tiles/debug" "$root/public.cpp" -DTILES -dynamiclib -o tiles.dylib

kirby=src/KIRBYMM/KMM_LIB
cc -O3 -DKIRBY_ARCH_APPLE -march=native+sme+sme2 -I"$kirby/include" -I"$kirby/kernels" \
    "$kirby/sgemm/"{kmm_sgemm,kmm_sgemm_util_common,kmm_sgemm_util_sme_sme2}.c \
    "$kirby/kernels/kmm_sgemm_asm_2x2_sme_sme2.c" "$root/public.c" -DKIRBY \
    -dynamiclib -o kirby.dylib

march=src/apple-sme-gemm/src
cc -O3 -mmacosx-version-min=15.0 -std=c11 -DNDEBUG -mcpu=apple-m4 -fno-fast-math \
    -ffp-contract=fast -fno-lto -I"$march" "$march/"{pack,sme}.c "$root/public.c" -DMARCH \
    -dynamiclib -o march.dylib

for model in first second; do
    gdb=src/SME-GDB-GEMM/src/backends/$model
    cc -O3 -fPIC -fno-modules -march=armv8-a+nosve -fblocks -ftree-vectorize \
        -I"$gdb" -c "$gdb/smegemm.c" -o "$model.o"
    cc -O3 -fPIC -fno-modules -march=armv9-a+sme2+sme+sme-f64f64 "$gdb"/*.S \
        "$model.o" "$root/public.c" -DGDB -dynamiclib -o "$model.dylib"
done
shasum -a 256 ./*.dylib >extra.sha256
cat revisions.txt
