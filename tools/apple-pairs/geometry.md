# Additional rectangular and boundary checks

The [initial comparison](../apple-rank/protocol.md) remains tied to its measured implementation, [8dd7d09](https://github.com/Milian0402/consequence_of_boredom_and_curiosity/commit/8dd7d095aba8e04664c9fd8759e6e0b525a4211d). The second study asks whether subsequent changes generalize, including on long reductions between full 256-column groups. The initial confirmation list exposed that weakness. It can no longer serve as an independent test of changes motivated by that finding.

[The generator](geometry.py) freezes 492 distinct shapes before selecting follow-up kernels. It uses integer draws from a SHA-256 sequence with a separate counter for each group. The first four groups were generated before looking at confirmation results. The last three followed the first confirmation pass. Three shapes overlap the earlier eight lists. Keep them in their original positions and show the result excluding those repeats as well.

| Panel | Shapes | Dimensions | Target multiply-adds per batch |
|---|---:|---|---:|
| tiny | 200 | Forty per work band, from 1 to 16,384 multiply-adds | 32 million |
| thin | 72 | One to sixteen rows, alternating full tiles and clipped edges | 100 million |
| fringe | 32 | Large squares and rectangles covering all four remainders modulo four | 4 billion |
| blocks | 16 | Eight large aligned squares and eight rectangles eligible for two Strassen levels | 4 billion |
| long | 64 | Long reductions with widths from two to 39 tiles, plus clipped versions | 1 billion |
| medium | 72 | Shorter reductions over nine row heights and four width bands | 1 billion |
| general | 36 | Six each of square, deep, small batch, medium batch, large batch and tall products | 4 billion |

Compare the follow-up library with the original measured one, MaxMulSK and upstream OpenBLAS. For every panel except the two largest by arithmetic cost (`blocks` and `fringe`), also time MpGEMM, Apple Accelerate CBLAS, KleidiAI fixed and Eigen. On `tiny` substitute the cached LIBXSMM entry for Eigen. Keep the two COB versions separate from the external rivals.

Use the same [executable](../apple-rank/bench.cpp), accuracy limit, one-thread controls and [paired time ratios](../apple-rank/score.py) as the initial ranking. Use seeds 39019, 40528, 48907 and 51732, reversing the list for even seeds. Each seed runs one balanced cycle. On the largest products one call is already longer than the target. For very small products the harness caps a batch at 65,536 calls.

An initial eight-million target on the tiny group left two of the 1,600 shape and method combinations just outside the original ±2% process-to-caller CPU check. The total measured caller time for each was under 1.2 ms across all 32 rounds. Repeat the entire group at 32 million with the same checks.

Report every measured panel separately. The selected rivals cover different subsets of the original field. Avoid combining a tiny product and a many-second multiply into one headline score.

## Run and replay

Build the [original field](../apple-rank/README.md) at the initial commit in `build/initial` and again at the follow-up commit in `build/followup`. Both runs must use the same toolchain and benchmark executable. The comparison uses the rivals from the follow-up build. It calls the original version's `cob.dylib` under the name `base`.

```sh
python3 tools/apple-pairs/test_recheck.py
python3 tools/apple-pairs/recheck.py build/geometry --build build/followup --earlier build/initial --table
python3 tools/apple-pairs/recheck.py build/geometry
```

Add `--panel NAME` to select one group. Replaying a group regenerates the sizes and verifies the exact timing order, accuracy and CPU use. A measurement can resume across completed compressed seed files. An incomplete uncompressed file stops the run for inspection.

## Additional controls

The first inference run showed a weakness on matrix-vector products. The separate [control lists](controls.py) extend the comparison to narrow outputs. They leave the original seven groups of 492 sizes and the earlier ranking intact. Run the controls in a separate directory.

```sh
python3 tools/apple-pairs/recheck.py build/controls --controls --build build/followup --earlier build/initial --table
python3 tools/apple-pairs/recheck.py build/controls --controls
```

- `vectors` adds 96 shapes, with one to four output columns and three bands for the size of A. Half have M divisible by 16 and K divisible by 64. The remainder have partial row and depth tiles. The shapes are distinct from the original eight lists.
- `device` and `server` repeat the [DeepBench inference dimensions](../apple-rank/README.md). Together with `vectors` they use 100 million multiply-adds per batch, with at least one full multiplication. This shortens batches for memory-bound products. Compare methods within this experiment.
- `compact`, `rotating` and `large` repeat the corresponding controls with the original batch sizes. The rotating group keeps its wider input range and changing buffers.
- Each panel uses the four follow-up seeds and all 14 original rival configurations except `large`. For that single large square, compare MaxMulSK, MpGEMM, Accelerate CBLAS, Eigen, KleidiAI elastic and upstream OpenBLAS. The `base` column always identifies the first measured implementation from December.

Use `--panel NAME` instead of `--controls` to run any one of the six panels.

### Remaining server products

[The six longest products](depths.py) in [DeepBench’s server list](https://github.com/baidu-research/DeepBench/blob/da81ba7820739e2e506dc27f382d15be5479f98f/code/kernels/gemm_problems.h#L164-L257) have K = 500,000, M of 512 or 1,024 and N of 1, 2 or 4. The primary benchmark caps each dimension at 65,536. This separate driver allows exactly those six extra shapes and retains finite results that miss the accuracy threshold for review. The largest case needs about 6 GiB just for A and its double-precision copy. Allow extra memory for library workspaces.

Use the same four seeds, 100 million multiply-add target and earlier revision as the server control. This panel has 12 rivals. The LIBXSMM preflight for 1,024 × 4 × 500,000 did not finish in five minutes. We stopped it before timing and omitted both adapters that request that same kernel. The other panels retain them. A single call exceeds the batch target on every shape. Each product must meet 0.002 maximum absolute error on all four seeds for its throughput to count toward `eligible_speed`. The unfiltered `speed` includes every timing. The [earlier reference checks](../apple-rank/stress.py) use other inputs and a blocked FP64 reference.

```sh
python3 tools/apple-pairs/depths.py build/depths --build build/followup --earlier build/initial --table
python3 tools/apple-pairs/depths.py build/depths
```
