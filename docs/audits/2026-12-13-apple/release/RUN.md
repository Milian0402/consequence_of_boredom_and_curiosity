# Reproduce the numerical tests

From the repository root, run the archived checks using Python 3.11 or later.

```sh
python3 docs/audits/2026-12-13-apple/release/check.py
```

This command verifies the library manifests and the [23 summary rows for the current build](accuracy.csv). It also replays the archived [cancellation tests](banks.csv.gz) for both builds. It uses only the standard library. Run the following steps to perform the actual multiplications.

## Build the libraries

Use an Apple Silicon Mac with SME2.1, the [comparison build prerequisites](../../../../tools/apple-rank/README.md), NumPy 2 and a clone with history. Run from the repository root. The build downloads pinned sources unless you supply local checkouts. Use a new directory.

```sh
set -eu
audit=docs/audits/2026-12-13-apple
data=$audit/release
p=tools/apple-pairs
x=tools/apple-extra
r=build/apple-recheck
mkdir -p build
mkdir "$r"
r=$(cd "$r" && pwd)
new=$r/current
old=$r/earlier
out=$r/results
mkdir "$out"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ULMBLAS_NUM_THREADS=1

COB_REF=29b200aaa39eb1d129c4ea12503de474bd0fd086 bash tools/apple-rank/build.sh "$new"
COB_REF=6617064da58119882390895bbe41b74d61c7014a bash tools/apple-rank/build.sh "$old"
COB_REF=07f12122b5b43b27aa8981b4306f5d1a6675e23a bash tools/apple-rank/build.sh "$r/prior"
cmp "$new/bench" "$old/bench"
```

## Repeat the numerical checks

The numerical tests compare against the earlier builds that exposed specific problems. The large raw CSV files can be regenerated independently from the pinned source. The [summary](accuracy.csv) includes SHA-256 digests of the raw files and [libraries](libraries.json). The intermediate comparison used a direct build. If the digest differs on a different toolchain, use the standard field builder with `COB_REF=368b294bb0f34f65c7745ad75434c03fbe0803d7` in a fresh directory to generate a revision and binary manifest. The second accuracy command below checks exact agreement with the archive, including the hashes. Differences in tools or the platform can affect those hashes even when all tests pass.

```sh
# The intermediate library was linked from two objects with this Mach-O install name.
mkdir "$r/intermediate"
git archive 368b294bb0f34f65c7745ad75434c03fbe0803d7 Makefile src include bench tests third_party |
    tar -xf - -C "$r/intermediate"
make -C "$r/intermediate" -j3 COB_STRASSEN_SME=ON all
cc -dynamiclib "$r/intermediate/build/gemm.o" "$r/intermediate/build/strassen_sme_leaf.o" \
    -Wl,-install_name,build/main368/cob.dylib -o "$r/intermediate/cob.dylib"
python3 "$data/accuracy.py" "$r/accuracy" --build "$new" --earlier "$old/cob.dylib" \
    --intermediate "$r/intermediate/cob.dylib" --table "$out/accuracy.csv"
python3 "$data/accuracy.py" "$r/accuracy"
python3 "$data/banks.py" "$out/banks.csv.gz" --before "$r/prior/cob.dylib" --after "$new/cob.dylib"
python3 "$p/chains.py"
bash "$audit/checks/test.sh" "$new" "$r/tests"
cc -std=c11 -O3 -D_DARWIN_C_SOURCE -Iinclude "$p/bounds.c" \
    "$new/cob/build/gemm.o" "$new/cob/build/strassen_sme_leaf.o" -o "$r/bounds"
"$r/bounds"
bash "$p/fault.sh" . "$r/fault"
python3 -m unittest discover -s "$p"
python3 -m unittest discover -s "$x"
```
