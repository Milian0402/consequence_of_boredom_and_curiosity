# Numerical checks for `29b200a`

The 0.002 maximum absolute error is a test criterion. Acceptable error depends on input scale, reduction length and the precision of the output. The public operation returns FP32. An absolute bound this small cannot cover every input.

## What was checked

The [23 test runs](accuracy.csv) covered 1,087,966 matrix products. They include tests designed in response to specific failures during development. These counts describe the tests run, including related shapes and repeated patterns. They are unsuitable for estimating an error rate on arbitrary inputs.

| Coverage | Products | Output entries | Entries checked against a reference | Largest absolute error | Products above 0.002 |
|---|---:|---:|---:|---:|---:|
| Every entry | 775,332 | 5,115,002,223 | 5,115,002,223 | 0.001988709 | 0 |
| Selected entries and full finiteness check | 312,634 | 12,179,235,390 | 458,101 | 0.001998581 | 0 |

The full checks compare every entry to a higher-precision reference or to a known answer. Many tests use repeated backgrounds. For example, a single exceptional row and column require only four reference dots to check an entire matrix. The [window](../../../../tools/apple-pairs/windows.py) and [cancellation](../../../../tools/apple-pairs/cancellation.py) tests check a planted dot, or four entries for a Gram product, and reject any nonfinite output. The independently varying backgrounds in [transitions.py](../../../../tools/apple-pairs/transitions.py) use the planted dot and the same finiteness check.

### Earlier failures

Each row compares the same products on both builds. A failure means at least one checked output exceeded 0.002.

| Earlier version | Tests | Products | Earlier failures | `29b200a` failures |
|---|---|---:|---:|---:|
| `a13b6bb` | Rounding, patterns, stress and long reductions | 71,522 | 27,476 | 0 |
| `6617064` | Cancellation within a portion of the reduction | 36,798 | 1,016 | 0 |
| `368b294` | Plateaus, linked factors, ties, varying scales and the first independent seed | 632,100 | 19,025 | 0 |

The other test runs only checked the release library. The [library hashes](libraries.json) identify the controls. Rebuilding `368b294` from the source archive with the original install name reproduced both object files and the linked library byte for byte. The remaining three binaries match the [current](next/binaries.sha256) and [earlier](../next/binaries.sha256) build manifests.

The [summary](accuracy.csv) records a hash for each raw file, the failing product count, the largest error and an input that attained it. The [replay instructions](RUN.md#repeat-the-numerical-checks) regenerate those raw files. Checking the summary offline verifies its totals and consistency. Reproducing the numerical results requires running the libraries.

## The last two changes

The [exact-answer check](banks.py) uses a separate dataset. The first group alternates very large values or hides a cancelling pair among small terms. The second repeatedly changes which terms contribute to each partial sum. The two orientations test both A and B. These products are additional to the 23 runs above.

| Group | Products | Outputs checked | `07f1212` failures | `29b200a` failures |
|---|---:|---:|---:|---:|
| Changes of scale | 8,952 | 5,704,392 | 40 | 0 |
| Interleaved signs | 1,728 | 565,440 | 557 | 0 |

A shortcut that treated a constant prefix as safe let large values later in the dot overwhelm small ones. Another shortcut applied a bound for one short reduction to several pieces of a much longer one. The final code retains the input checks and limits the new four-way reduction to complete products within its length bounds. The [exact rational calculations](../../../../tools/apple-pairs/chains.py) and [computed limits](bounds.txt) apply to the stated accumulation orders and magnitude assumptions. They do not prove an absolute bound for the entire library.

## Where rounding alone exceeds the cutoff

Four more tests isolate the final FP32 conversion. Both builds returned the nearest FP32 value in every case. Two answers were outside the cutoff. With 65,536 terms equal to one and one term equal to 1/256, the exact sum is `65536.00390625`. The two adjacent FP32 values are `65536` and `65536.0078125`. Each has absolute error `0.00390625`. The test at K = 131,073 encounters the same minimum error.

The [compressed rows](banks.csv.gz) keep these cases and the earlier failures. Running `python3 docs/audits/2026-12-13-apple/release/banks.py` recounts the pairs and checks that every release miss in these four rounding tests equals the minimum possible error.
