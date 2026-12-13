#!/bin/bash
# Single-thread plans from the fastmm benchmark. Its calibrated planner
# also considers explicitly parallel plans, which we exclude here.
set -euo pipefail
if [[ $# != 1 || $(uname -sm) != "Darwin arm64" ]]; then
    echo "Usage on Apple Silicon: bash levels.sh NEW_DIRECTORY" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")" && pwd)
mkdir "$1"
cd "$1"
mkdir upstream src
fetch() {
    local project=$1 hash=$2 dest=$3 name=${1##*/} clone
    shift 3
    clone=${EXTRA_SOURCES:-$PWD/upstream}/$name
    if [[ ! -d "$clone" && -z "${EXTRA_SOURCES:-}" ]]; then
        git init -q "$clone"
        git -C "$clone" remote add origin "https://github.com/$project.git"
        git -C "$clone" fetch --quiet --depth=1 --filter=blob:none origin "$hash"
        printf '/%s\n' "$@" | git -C "$clone" sparse-checkout set --no-cone --stdin
        git -C "$clone" checkout --quiet --detach "$hash"
    fi
    test "$(git -C "$clone" rev-parse "$hash^{commit}")" = "$hash"
    mkdir -p "$dest"
    git -C "$clone" archive "$hash" -- "$@" | tar -xf - -C "$dest"
    echo "https://github.com/$project $hash" >>revisions.txt
}
fetch gsidebottom/logic cf93ec591556faab6d5d651b8ddb3e800184a323 src \
    matmul/fastmm/{fmm.c,fmm.h,fmm_impl.h,neon_gemm.h,gen_kernels.py} \
    matmul/fastmm/schemes/sw/q3_{L,R,P}.slp \
    matmul/fastmm/schemes/opt/{r336,r363,r633,t336,t363,t633}_{L,R,P}.slp \
    matmul/dps48/cand48/p005_201n_{L,R,P}.slp
fetch jgdumas/plinopt b441528b1037ec64aeb47e676190429e733ba36a src/matmul/dps48/plinopt \
    data/4x4x4_48_accurate_262_{L,R,P}.slp
cc --version >>revisions.txt
fmm=src/matmul/fastmm
python3 "$fmm/gen_kernels.py" "$fmm/kernels.h"
cc -O3 -mcpu=apple-m4 -ffp-contract=off -Wall -Wno-unused-function -fblocks \
   -I"$fmm" "$root/levels.c" -framework Accelerate -dynamiclib -o levels.dylib
shasum -a 256 levels.dylib >extra.sha256
cat revisions.txt
