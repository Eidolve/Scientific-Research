# Which cache entries can actually be combined?

In a two-layer character Transformer, combining repeated first-layer tokens **before** selecting the cache reduced mean next-token KL by 32.5% relative to selecting individual entries with the same head budgets. The comparison holds the model, historical context, selected-slot count, query probes and evaluation positions fixed.

The [exact attention lower bound](attention.md) assumes independent keys and values. A trained decoder can violate this assumption even when the input is ordinary text. In this architecture the first layer contains exact duplicates, while second-layer states depend on context. We exploit the distinction within one model.

## What survives a merge

For one head with [ALiBi](https://arxiv.org/abs/2108.12409) slope $s$, let $j$ be a past position, $p$ the final prefix position, and $t>p$ the query position. Absorb dot-product scaling into $q$. The unnormalized contribution of a group $G$ with identical keys $k$ is

$$
\sum_{j\in G} e^{q\cdot k+s(j-t)}(1,v_j)
=e^{q\cdot k+s(p-t)+b_G}(1,\bar v_G),\qquad
b_G=\log\sum_{j\in G} e^{s(j-p)},\quad
\bar v_G=\sum_{j\in G}e^{s(j-p)-b_G}v_j.
$$

Both the denominator and value numerator are exact for every future query, including when mixed with a growing suffix. In the supplied network, each first-layer token is embedded, RMS-normalized and projected before any contextual mixing. Equal token identities give equal keys and values, so selecting a representative and replacing its bias suffices. This identity needs position-independent keys and separable positional weights. It generally fails for rotated keys or later layers. It also gives an online update: moving the prefix boundary one step multiplies each group mass by $e^{-s}$, then the new token adds one to its group.

The approximation enters at **selection**. Rescore the complete prefix against each of its 48 known queries using the historical positional weights. Rank positions by the sum of their normalized probabilities. For grouped selection, rank the first-layer groups instead. This keeps the largest total historical mass among groups for these probes. Use individual positions in layer two. No suffix information enters the ranking.

## Allocate by how the whole model responds

Measure a cost for each choice of head, old-slot budget and selection method. Compress just that head, run the suffix through all layers, and average the KL from the original next-character distribution to the changed one. Use the first 128 nonoverlapping validation windows per seed. Dynamic programming minimizes the **sum of these single-head costs** over the eight heads with exactly 96 old slots, choosing from $2,4,8,12,16,24,32,48$ per head. The approximation ignores cross-head interactions. Evaluation applies all choices simultaneously and recomputes every suffix state.

[Ada-KV](https://arxiv.org/abs/2407.11550) studies adaptive head budgets using an attention-output bound. Here the allocation cost measures distribution changes after all downstream layers. [Attention Matching](https://arxiv.org/abs/2602.16284) fits compact representations to preserve output and mass. Our grouping uses equality of keys before ranking, with no parameter fitting for the merge. These experiments compare component choices within this architecture. They do not benchmark those papers' implementations.

## Held-out results

The models use the [adjacent training code](../speculative-verification/language.py) and [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt). Train on the first 90% of bytes, calibrate in the next 5% and evaluate on the final 5%. The alphabet comes from the complete file. Three seeds, 10 through 12, each train for 6,000 steps.

There are 858 disjoint windows of 65 bytes in the test segment. Cache positions 0–47, supply the true suffix at positions 48–63 and predict bytes 49–64. Each model sees the same 13,728 scored targets. The suffix remains fully causal and uncompressed. Numbers are averages across seeds. NLL is negative log likelihood on observed targets. KL is from the full model to the compressed model. Both use nats per target. Agreement counts identical top predictions relative to the full model.

| Old-cache policy | Old slots | NLL | KL | Agreement |
|---|---:|---:|---:|---:|
| Full | 384 | 1.716688 | 0 | 100% |
| Last 12 per head | 96 | 1.723891 | 0.023574 | 93.69% |
| First 2 and last 10 | 96 | 1.724899 | 0.026174 | 93.16% |
| Historical mass, uniform | 96 | 1.719757 | 0.007709 | 95.82% |
| Grouped mass, uniform | 96 | 1.718649 | 0.006213 | 96.20% |
| Recent, allocated | 96 | **1.717420** | 0.011885 | 94.93% |
| Historical mass, allocated | 96 | 1.719523 | 0.005131 | 96.65% |
| Grouped mass, allocated | 96 | 1.717945 | 0.003464 | 97.27% |
| Joint method and budget | 96 | 1.717925 | **0.003359** | **97.33%** |

Three comparisons isolate the effects.

* Uniform grouping reduced KL in all three seeds. After allocation, historical and grouped mass chose identical budget vectors within each seed. The improvement from 0.005131 to 0.003464 therefore comes from grouping and the selection it changes.
* Joint selection allowed recent, individual mass or grouped mass per head. Against uniform historical mass it reduced KL by 56.4%. Against allocated historical mass the reduction was 34.5%. The extra gain over allocated grouping came entirely from seed 12.
* Allocated recency had the best compressed mean NLL. Matching the full distribution and maximizing observed likelihood are different objectives. Joint minus recent allocated NLL was +0.000505 with a paired 95% resampling range of [−0.001566, +0.002550]. Joint minus full was +0.001237 [+0.000324, +0.002182]. Joint minus allocated historical mass was −0.001598 [−0.002418, −0.000806].

The ranges resample 66 contiguous blocks of 13 windows with replacement 10,000 times, keeping the three seeds paired on each window. They measure variation within the held-out text, with these models fixed.

The fixed budget counts old attention slots, each represented by a 20-component key, a 20-component value and a positional offset. When a head has fewer groups than the budget, unused slots receive zero mass. At the last suffix position the full model reads 512 total slots across heads and the compressed policies read 224, including 128 suffix slots. The reference implementation retains full arrays for comparison, uses extra prefix scoring and performs offline calibration. There is no runtime or peak-memory claim. The short contexts and small alphabet favor exact repeats. The results concern teacher-forced character predictions on one corpus.

## Reproduce

From this directory with NumPy installed, run the following commands. Use the three trained checkpoints in the adjacent experiment. To train from scratch first, follow the [model instructions](../speculative-verification/README.md).

```sh
export OPENBLAS_NUM_THREADS=1
curl -fL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o /tmp/shakespeare.txt
python3 cache.py /tmp/shakespeare.txt ../speculative-verification/models > /tmp/cache.csv
```

[Per-seed results](cache.csv) include schedules in layer-major order. The letters r, s, m and p stand for recent, first-plus-recent, mass and grouped mass. In layer two, p has the same effect as m. The script prints paired ranges separately. Training and summation order can vary across numerical libraries.
