#!/bin/bash
# Paired seeds balance both sweep direction and timing order.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 || ! -x "$1/bench" ]]; then
    echo "Usage: bash tools/apple-rank/run.sh BUILD_DIRECTORY NEW_RESULTS_DIRECTORY [rank|controls|inference|all]" >&2
    exit 2
fi
case "${3:-all}" in
    rank) panels=(public unseen edges) ;;
    controls) panels=(rotating large compact) ;;
    inference) panels=(device server) ;;
    all) panels=(public unseen edges rotating large compact device server) ;;
    *) echo "Invalid panel group" >&2; exit 2 ;;
esac
runner=$(cd "$(dirname "$0")" && pwd)/run.sh
mkdir "$2"
out=$(cd "$2" && pwd)
cd "$1"
tools="$PWD/tools/apple-rank"
cmp "$runner" "$tools/run.sh"
shasum -c binaries.sha256
(cd "$tools" && shasum -c "$OLDPWD/protocol.sha256")
mkdir "$out/protocol"
cp "$tools"/*.* "$out/protocol/"
cp revisions.txt binaries.sha256 protocol.sha256 "$out/"
tools="$out/protocol"
./guards | tee "$out/guards.txt"
./retry | tee "$out/retry.txt"
export OPENBLAS_NUM_THREADS=1 ULMBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
methods=(cob=./cob.dylib base=./base.dylib maxmul=./peers.dylib:maxmul
         mp=./peers.dylib:mp apple=./peers.dylib:apple eigen=./eigen.dylib
         fixed=./fixed.dylib elastic=./elastic.dylib openblas=./openblas.dylib ulm=./ulm.dylib
         blis=./blis.dylib brew=./brew.dylib
         xsmm=./xsmm0.dylib:rank_vendor_sgemm cached=./xsmm1.dylib:rank_vendor_sgemm
         mpcol=./peers.dylib:mpcol vdsp=./peers.dylib:vdsp)
for panel in "${panels[@]}"; do
    command=(./bench)
    if [[ $panel == rotating ]]; then command+=(--rotate); fi
    for seed in 2309 4218 6637 8716; do
        file="$out/$panel-$seed.csv"
        echo "Timing $panel with seed $seed" >&2
        if (( seed % 2 )); then cat "$tools/$panel.txt"; else tail -r "$tools/$panel.txt"; fi |
            "${command[@]}" "$seed" "${#methods[@]}" 4e9 "${methods[@]}" > "$file"
        gzip -n "$file"
    done
    python3 "$tools/score.py" "$panel" "$out" --table "$out/$panel.csv"
    python3 "$tools/sensitivity.py" "$panel" "$out" --table "$out/$panel-stability.csv"
done
shasum -c binaries.sha256
(cd "$out/protocol" && shasum -c ../protocol.sha256)
