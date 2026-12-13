#!/bin/bash
# Single-threaded ports from the earlier comparison list and Rust gemm.
set -euo pipefail
if [[ $# != 1 || $(uname -sm) != "Darwin arm64" ]]; then
    echo "Usage on Apple Silicon: bash build.sh NEW_DIRECTORY" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")" && pwd)
adapter=$root/../../../tools/world-rank/blasfeo/adapter.c
mkdir "$1"
cd "$1"
mkdir src
branch=1fe2654d7a1c645b8c0bca4c20c4cc32267c2212
clone=${EXTRA_SOURCES:-$PWD}/blasfeo
if [[ ! -d "$clone" && -z "${EXTRA_SOURCES:-}" ]]; then
    git init -q "$clone"
    git -C "$clone" fetch --quiet --depth=1 https://github.com/giaf/blasfeo.git "$branch"
fi
test "$(git -C "$clone" rev-parse "$branch^{commit}")" = "$branch"
git -C "$clone" archive "$branch" | tar -xf - -C src
target=ARMV8A_APPLE_M1
make -C src -j3 static_library CC=cc TARGET=$target LA=HIGH_PERFORMANCE SP_ROUTINES=1 \
    DP_ROUTINES=0 BLAS_API=1 FORTRAN_BLAS_API=0 EXTERNAL_BLAS=0 FALLBACK_TO_EXTERNAL_BLAS=0 \
    >compile.log 2>&1 || { tail -30 compile.log >&2; exit 1; }
cc -O3 -Isrc/include "-DRANK_BLASFEO_TARGET=\"$target\"" -DRANK_CLEAR_OUTPUT=0 \
    "$adapter" "$root/initialize.c" src/lib/libblasfeo.a -dynamiclib -o blasfeo.dylib
export RUSTFLAGS="-C target-cpu=native"
cargo build --locked --release --target aarch64-apple-darwin \
      --target-dir "${CARGO_TARGET_DIR:-$PWD/target}" --manifest-path "$root/Cargo.toml"
cp "${CARGO_TARGET_DIR:-$PWD/target}/aarch64-apple-darwin/release/libone_thread_comparison.dylib" \
    rust.dylib
{
    echo "https://github.com/giaf/blasfeo $branch $target"
    shasum -a 256 "$root/Cargo.lock" | awk '{print $1, "Cargo.lock"}'
    cc --version
    rustc --version
    cargo --version
} >revisions.txt
shasum -a 256 blasfeo.dylib rust.dylib >extra.sha256
cat revisions.txt
