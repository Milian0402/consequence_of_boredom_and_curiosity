#!/bin/bash
# The benchmark supplies all external buffers. Keep each project's own
# allocation and initialization of its internal pack buffers.
set -euo pipefail
if [[ $# != 1 || $(uname -sm) != "Darwin arm64" ]]; then
    echo "Usage on Apple Silicon: bash variants.sh NEW_DIRECTORY" >&2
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

fetch vlovero/ARMv9.2-gemm def9a17f5527366c37a0ad378ec06de6adfbcb93
fetch vdeviatkov/hpc-math-core c297b0bfa8f05a85d6e0e23ac6fca20b94621985
cc --version >>revisions.txt

# No OpenMP. Keep the upstream tile implementation and Fortran calling convention.
c++ -O3 -std=c++20 -DNDEBUG -march=armv9.2-a+sme+sme-f64f64+nosve \
    src/ARMv9.2-gemm/src/sgemm.cpp "$root/variants.cpp" -DV92 -dynamiclib -o v92.dylib

# Matrix<T> normally owns its buffer. Add a non-owning constructor only
# in the extracted header. The computational source is unchanged.
hpc=src/hpc-math-core
python3 - "$hpc/include/hpc/matrix.hpp" <<'PYTHON'
from pathlib import Path
import sys
header = Path(sys.argv[1])
s = header.read_text()
edits = {
    "using value_type = T;": """
    using value_type = T;
    Matrix(std::size_t m, std::size_t n, T* p) : rows_(m), cols_(n), data_(p, Free{true}) {}""",
    "struct Free {": "struct Free { bool borrowed = false;",
    "void operator()(T* p) const noexcept {": "void operator()(T* p) const noexcept { if (borrowed) return;",
}
for old, new in edits.items():
    if s.count(old) != 1:
        raise ValueError(f"unexpected Matrix header, expected {old}")
    s = s.replace(old, new)
header.write_text(s)
PYTHON

c++ -O3 -std=c++20 -DNDEBUG -mcpu=apple-m4 -ffast-math -I"$hpc/benchmarks" \
    -I"$hpc/include" -I"$hpc/src" "$root/variants.cpp" -dynamiclib -o hpc.dylib
shasum -a 256 ./*.dylib >extra.sha256
cat revisions.txt
