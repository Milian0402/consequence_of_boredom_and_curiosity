#!/bin/bash
# Build the pinned field in a fresh directory. Optional local checkouts can
# be supplied in MAXMULSK, MPGEMM, EIGEN, KLEIDIAI, ULMBLAS, BLIS, LIBXSMM_SOURCE and
# OPENBLAS_SOURCE (absolute paths).
set -euo pipefail
if [[ $# != 1 || $(uname -sm) != "Darwin arm64" ]]; then
    echo "Usage on Apple Silicon: bash tools/apple-rank/build.sh NEW_DIRECTORY" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
provider=docs/audits/2026-11-25-ranking/m5-kleidiai-field/provider
openblas=${OPENBLAS_ROOT:-/opt/homebrew/opt/openblas}
grep -q 'OpenBLAS 0\.3\.34 ' "$openblas/include/openblas_config.h" || {
    echo 'This comparison requires OpenBLAS 0.3.34' >&2
    exit 1
}
current=$(git -C "$root" rev-parse "${COB_REF:-HEAD}^{commit}")
previous=a13b6bb50545aa37afce30c903b111c7d2b24d71
mkdir "$1"
cd "$1"
if [[ -z "${COB_REF:-}" ]] && [[ -n "$(git -C "$root" status --porcelain -- Makefile src include third_party tools/apple-rank tools/world-rank/libxsmm "$provider")" ]]; then
    echo "Commit the benchmark and implementation first, or set COB_REF explicitly." >&2
    exit 1
fi
mkdir upstream
# Build the harness and implementation from the same commit, including
# the provider helper, benchmark order, scoring program and shape lists.
git -C "$root" archive "$current" tools/apple-rank tools/world-rank/libxsmm "$provider" | tar -xf -
tools="$PWD/tools/apple-rank"
provider="$PWD/$provider"
(cd "$tools" && shasum -a 256 ./*.*) > protocol.sha256
# Fetch a specific commit only when the corresponding checkout is absent.
source_at() {
    local path=$1 remote=$2 revision=$3
    if [[ ! -d "$path" ]]; then
        [[ "$path" == "$PWD"/upstream/* ]] || { echo "Missing $path" >&2; exit 1; }
        git init -q "$path"
        git -C "$path" fetch --quiet --depth=1 "$remote" "$revision"
        git -C "$path" checkout -q --detach FETCH_HEAD
    fi
    test "$(git -C "$path" rev-parse HEAD)" = "$revision"
    git -C "$path" diff --quiet HEAD
    echo "$remote $revision" >> revisions.txt
}

max=${MAXMULSK:-$PWD/upstream/max}
mp=${MPGEMM:-$PWD/upstream/mp}
eigen=${EIGEN:-$PWD/upstream/eigen}
kai=${KLEIDIAI:-$PWD/upstream/kleidiai}
ulm=${ULMBLAS:-$PWD/upstream/ulmblas}
blis=${BLIS:-$PWD/upstream/blis}
ob=${OPENBLAS_SOURCE:-$PWD/upstream/openblas}
xsmm=${LIBXSMM_SOURCE:-$PWD/upstream/libxsmm}
source_at "$max" https://github.com/UlasSertan/MaxMulSK.git 7473af234eeaa79061bcc693acca77ad8a4e9c75
source_at "$mp" https://github.com/MpGEMM/mpgemm.git 419d283c0b9128eabc582e2aa003afb91c6eff8e
source_at "$eigen" https://gitlab.com/libeigen/eigen.git dea5cc537f74ed0fa71662c6e76a83209452f2d4
source_at "$kai" https://github.com/ARM-software/kleidiai.git ab3f4b24a75f0667a1af9ebfe27e94efa7ce97e1
source_at "$ulm" https://github.com/michael-lehn/ulmBLAS.git c6c5f52ca0d2cf97c1fff96de05bd05ac14571b2
source_at "$blis" https://github.com/flame/blis.git 235ef8ec097c43ab8299c89071af1b5b5e180843
source_at "$xsmm" https://github.com/libxsmm/libxsmm.git 7944bf36cf847c846b3fa0eb194789295e00b624
source_at "$ob" https://github.com/OpenMathLib/OpenBLAS.git 603885ed3864ac951764dc752924fe206e21f274
{
    echo "cob $current"
    echo "base $previous"
    grep '^#define OPENBLAS_VERSION' "$openblas/include/openblas_config.h"
    sw_vers
    cc --version
    sysctl -n machdep.cpu.brand_string
} >> revisions.txt

compile_cob() {
    local name=$1 revision=$2
    mkdir "$name"
    git -C "$root" archive "$revision" Makefile src include bench tests third_party |
        tar -xf - -C "$name"
    make -C "$name" -j3 COB_STRASSEN_SME=ON all
    cc -dynamiclib "$name"/build/{gemm,strassen_sme_leaf}.o -o "$name.dylib"
}
compile_cob cob "$current"
compile_cob base "$previous"

# Use MpGEMM's unmodified assembly. Its C dispatcher only needs integer
# arithmetic. Keep live SIMD registers out of the calls into streaming code.
mkdir mp
git -C "$mp" archive HEAD src | tar -xf - -C mp
make -C mp/src -j3 all
cc -O3 -mcpu=apple-m4 -mgeneral-regs-only -c mp/src/smegemm.c -o apple_dispatch.o
c++ -O3 -std=c++20 -mcpu=apple-m4 -march=armv8.7-a+sme+sme2 -I"$max" \
    -c "$max"/sme/v5/sme-1x4-fusedpack-v51.cpp -o v51.o
c++ -O3 -std=c++20 -I"$max" "$tools/peers.cpp" apple_dispatch.o \
    mp/src/libmatmul.a v51.o -framework Accelerate -dynamiclib -o peers.dylib
python3 "$tools/check_mp.py" >> revisions.txt
c++ -O3 -std=c++17 -DNDEBUG -mcpu=apple-m4 -I"$eigen" -dynamiclib \
    "$tools/eigen.cpp" -o eigen.dylib
cc -O3 -DUSE_OPENBLAS -I"$openblas/include" "$tools/cblas.c" -dynamiclib \
    -L"$openblas/lib" -lopenblas -o brew.dylib
# Upstream's native SME2 code on Apple clang. Build BLAS only, no install.
mkdir ob
git -C "$ob" archive HEAD | tar -xf - -C ob
make -C ob -j3 CC=clang HOSTCC=clang TARGET=VORTEXM4 DYNAMIC_ARCH=1 DYNAMIC_LIST=VORTEXM4 \
    NOFORTRAN=1 NO_LAPACK=1 NO_LAPACKE=1 USE_THREAD=0 NUM_THREADS=1 BUILD_SINGLE=1 libs
cc -O3 -DUSE_OPENBLAS -DCHECK_SME -Iob -dynamiclib "$tools/cblas.c" ob/libopenblas.a -o openblas.dylib
mkdir ulm
git -C "$ulm" archive HEAD GNUmakefile Makefile make.inc mk interfaces ulmblas tools VERSION.txt | tar -xf - -C ulm
make -C ulm -j3 ARCHFLAGS=-mcpu=apple-m4 cblas
cc -O3 -DUSE_ULM -Iulm -c "$tools/cblas.c" -o ulm.o
c++ -dynamiclib ulm.o ulm/libcblas.a -o ulm.dylib
mkdir blis
git -C "$blis" archive HEAD | tar -xf - -C blis
(cd blis && ./configure --disable-shared --enable-cblas --disable-threading m4sme_p && make -j3)
cc -O3 -Iblis/include/m4sme_p -dynamiclib "$tools/cblas.c" blis/lib/m4sme_p/libblis.a -o blis.dylib
python3 "$provider/build.py" "$kai" kbuild
for lib in fixed elastic; do
    cc -O3 -dynamiclib "$tools/kleidi.c" kbuild/"$lib"/*.o -o "$lib.dylib"
done
mkdir xsmm
git -C "$xsmm" archive HEAD | tar -xf - -C xsmm
make -C xsmm -j3 CC=cc FORTRAN=0 BUILD=0 OMP=0 clib
for mode in 0 1; do
    cc -O3 -std=c11 -Wall -Wextra -Werror -Ixsmm/include -DRANK_LIBXSMM_CACHE_LAST="$mode" \
        "$tools/xsmm.c" xsmm/lib/libxsmm.a -fPIC -dynamiclib -lm -lpthread -o "xsmm$mode.dylib"
    python3 "$PWD/tools/world-rank/libxsmm/smoke.py" "$PWD/xsmm$mode.dylib" >> revisions.txt 2>&1
done
# The JIT uses stack space for transposes. Reserve a larger main stack
# for all methods in this benchmark process only.
c++ -O3 -std=c++20 -D_DARWIN_C_SOURCE -Wall -Wextra -Wl,-stack_size,0x20000000 -framework Accelerate \
    "$tools/bench.cpp" -o bench
cc -O3 -std=c11 -D_DARWIN_C_SOURCE -Wall -Wextra -Wpedantic -Icob/include \
    "$tools/guards.c" cob.dylib -o guards
# Only this isolated executable substitutes the allocation function.
cc -O3 -std=c11 -mcpu=apple-m4 -march=armv8.7-a+sme+sme2 -D_DARWIN_C_SOURCE \
    -Daligned_alloc=retry_alloc -c cob/third_party/maxmulsk/strassen_leaf.c -o retry_leaf.o
cc -O3 -std=c11 -Wall -Wextra -Wpedantic "$tools/retry.c" retry_leaf.o -o retry
brew_lib=$(otool -L brew.dylib | awk '/libopenblas.*dylib / {print $1; exit}')
test -f "$brew_lib"
shasum -a 256 ./*.dylib bench guards retry "$brew_lib" > binaries.sha256
cat revisions.txt
