# Block verification with a posterior over surviving draft paths

**Keep the suffixes of every draft that shares the winning prefix.** When four draft paths start with the same token, the verifier can choose among four continuations. The harder case is when one, two, three or four copies survive. An exact verifier can allocate acceptance **across those counts**. It must use their distribution conditional on the prefix winning, which is generally different from a binomial law.

On three character Transformers, four independent length-six paths produced **4.145 characters per target call** on fixed contexts, compared with **3.701** for greedy multi-path block verification (GBV). At eight paths the comparison was **4.405 vs 3.408**. Both methods saw exactly the same proposals and target rows. The gain comes mostly from changing the winner law and keeping duplicate continuations. Marginalizing the copy count added about 1% over an otherwise similar verifier that conditions on it.

[Proofs and limits](theory.md) · [One-level sampler](step.cpp) · [Full block and KV cache](paths.py) · [Benchmarks](benchmark.py) · [Small-tree optimization](oracle.py)

## 1. Earlier work and the change

[Sun et al.](https://arxiv.org/abs/2403.10444) show how to verify a single proposed block jointly. [Thomas et al., Algorithm 1](https://arxiv.org/pdf/2602.16961) rank iid paths lexicographically by the conditional target-to-draft ratios, then verify the winner against its induced distribution. Their reduction from a selector to a block verifier is the starting point here. [UniVer](https://arxiv.org/abs/2605.04543) propagates a prefix acceptance probability through local allocations, with its conditional optimum proved for a different sibling sampling law.

Our selector randomizes the local ranks using [sparse scores](../speculative-verification/README.md). This creates a problem for deeper levels. The winner may have received any of several scores, and knowing the selected token changes the number of paths still available. The generating-function update below gives the exact count distribution without enumerating tuples, off-path model probabilities or rejected paths. It also applies when the local scores implement a different allocation.

**Scope.** The online method maximizes the expected mass accepted at the next level given the state inherited from the preceding selections. At depth two it weakly dominates GBV in expected output length. At depth three there is already a counterexample to universal dominance. [The accompanying note](theory.md) gives both proofs and an offline optimization over selectors that commit before seeing future draft draws.

## 2. State and selection

Draw $k$ independent autoregressive paths of length $L$ from the same draft model. The target scores each distinct prefix once, including the current context and the leaves. At a selected prefix $v$ maintain

- the **actual** surviving paths, initially all $k$,
- $\pi_m=\Pr(M=m\mid v\text{ won})$, initially a point mass at $k$,
- $s$, the accepted prefix mass divided by its winning mass, initially one.

All path choices so far depend only on tokens up to this depth and fresh randomization. Given the winning prefix and number of survivors, the unread suffixes are iid from the conditional draft model. Write $p,q$ for the target and draft next-token distributions and $G(x)=\sum_{m=1}^k\pi_m x^m$.

Use the [local construction](theory.md#one-step-with-an-inherited-budget) with caps $s p_i$ and cumulative score law $G$. It returns joint masses $R_{ij}$ for token $i$ and score bin $j$. Rows sum to $q_i$ and column masses are denoted $r_j$. Independently mark each realized candidate of type $i$ using $R_{ij}/q_i$. First position breaks a maximum-score tie. If the winning token is $i$, **retain every candidate of type $i$**, regardless of its mark.

Let $x_j=\sum_{h\le j}r_h$, $x_0=0$. The winner law and accepted child masses, in units of parent winning mass, are

$$
w_i=\sum_j R_{ij}\frac{G(x_j)-G(x_{j-1})}{r_j},
\qquad d_i=\min(s p_i,w_i).
$$

Skip empty bins. Conditional on all marks, the winning position in bin $j$ has token law $R_{ij}/r_j$. The maximum mark has CDF $G(x_j)$, proving the identity. The next budget is $s'=d_i/w_i$.

## 3. Which counts survive selection?

Fix the actual winner $i$. For every possible winning bin $j$ define

$$
A_j(z)=x_{j-1}+(z-1)\sum_{h<j}R_{ih},\qquad
B_j(z)=x_j+(z-1)\sum_{h\le j}R_{ih}.
$$

They count occurrences of $i$ at a single position restricted to scores strictly below $j$ or at most $j$. The joint generating function of winning $i$ and retaining its copies is

$$
J_i(z)=z\sum_j R_{ij}\sum_{m=1}^k\pi_m
\sum_{u=0}^{m-1} A_j(z)^u B_j(z)^{m-1-u}.
$$

**Proof.** If the first maximum appears at position $u+1$, each of the earlier $u$ marks must be strictly smaller and the later marks may tie. The distinguished position contributes $zR_{ij}$. Independence gives the product. Summing the disjoint events gives $J_i(1)=w_i$. Therefore the next law is $\pi'_r=[z^r]J_i(z)/w_i$. This calculation integrates over the mark as well as the count. The actual survivor list is used to generate the next winner, while the law used to calibrate that choice conditions only on the selected prefix.

For a fixed bin, evaluate the inner polynomial by $T_0=0$, $T_m=B_j T_{m-1}+A_j^{m-1}$. Both factors are affine, so coefficient updates take $O(k^2)$ operations. If the winning token has $h$ nonzero bins, one level costs $O(V\log V+Vk+hk^2)$ arithmetic operations for vocabulary size $V$, plus marking the candidates. Only the winning row needs a multiplicity calculation. In the deterministic-rank case $h=1$ and the same code implements GBV.

## 4. Returning a block with the target law

Follow the winner all the way to depth $L$. At the leaf, accept with probability $s$ and append an independent target draw there. If the leaf is rejected, sweep backward. At each node with no deeper acceptance, put $a=\sum_i d_i$. Accept this prefix with probability $(s-a)/(1-a)$ and append a token from $(s p_i-d_i)/(s-a)$. Zero-probability branches need no draw. At the root the procedure terminates. Cache the accepted prefix, leaving the correction token as input for the next call.

**Why this is exact.** Given a winning prefix, child $i$ occurs and is accepted with probability $w_i s'_i=d_i$ by backward induction. The probability the reverse pass reaches the current node is $1-a$. It stops there with unconditional mass $s-a$. This gives accepted mass $s$ and total next-token mass $d_i+(s p_i-d_i)=s p_i$. On stopping, the next call starts with fresh randomness from that prefix and correction. Induction from the root recovers the target autoregressive law, including across calls. The proof is in real arithmetic. The code uses floating-point model probabilities and arithmetic.

## 5. Three trained language models

We use the [three checkpoints and trigram draft](../speculative-verification/README.md#language-experiment) from Tiny Shakespeare. The 65-symbol target models each have 112,800 parameters. Each attention layer retains a rolling window of 64 characters. A shared tree mask restricts each branch to its ancestors and its own position.

### Paired proposals

For each checkpoint we sampled 1,024 test starts without replacement and reused them across widths. Given a width, the methods share all proposal paths. The estimator is one plus the sum of the conditional means $a$ along the winning path. It averages over the reverse sweep and the next selection at each visited state. Randomness remains in which states are visited.

| Paths | Single block | GBV | One suffix | Count-conditioned | Posterior | Distinct rows per tree |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3.224 | 3.701 | 3.673 | 3.776 | **3.794** | 12.63 |
| 4 | 3.238 | 3.701 | 3.877 | 4.107 | **4.145** | 23.41 |
| 8 | 3.261 | 3.408 | 3.943 | 4.363 | **4.405** | 43.71 |

Single block uses only the first path and needs seven rows. One suffix applies the sparse rule at the root then keeps just the first matching path. Count-conditioned retains all matching paths but resets the local count law to a point mass on the observed number of copies. GBV uses the same posterior recursion with unmodified deterministic ratio scores. [Per-model results](paired.csv) include standard errors of paired differences. At four paths the gains over GBV span 0.408 to 0.479 characters per call. Test windows can overlap and all three models see the same starts, so these are not independent corpus replications.

### Autoregressive generation

Each method generated at least 12,288 characters on each of three prompts per checkpoint, finishing its last block. The three speculative methods use four paths of depth six, sampled afresh at each call. With different generated prefixes, proposals across methods are no longer paired.

| Method | Characters | Target calls | Scored rows | Characters/call | Median characters/s |
|---|---:|---:|---:|---:|---:|
| Target only | 110,592 | 110,592 | 110,592 | 1.000 | 3,456 |
| GBV | 110,612 | 29,508 | 688,568 | 3.749 | 2,323 |
| Count-conditioned | 110,613 | 27,179 | 634,402 | 4.070 | 2,583 |
| Posterior | 110,607 | 26,919 | 628,105 | 4.109 | 2,688 |

[Speculative runs](generation.csv) used shuffled method order with one BLAS thread. The [target-only run](target.csv) was separate on the same shared CPU. Times include decoding, verification, drafting and cache updates, excluding prompt prefill. Timing is sensitive to concurrent work. The GBV comparison uses this common implementation, and no claim is made about the authors' original serving code.

The posterior method used about 8.8% fewer calls than GBV at similar output length. Each speculative call scores over 23 rows on average. The small target alone was faster in this implementation. More accepted tokens per call do not establish a latency gain.

### Fused CPU implementation

The previous decoder crossed the Python/C++ boundary at every level, built the tree mask in Python, and performed the backward sweep there. [The fused implementation](fused.cpp) draws drafts, merges prefixes and writes the packed attention mask in one native call. After the same NumPy Transformer scores the tree, a second call performs **all** selection and backward sampling. [The driver](fused.py) reuses buffers and updates the cache. All three speculative methods share this change.

We repeated the generation comparison with four paths of depth six and at least 4,096 characters per run, now shuffling **all four methods** within each of nine checkpoint–prompt pairs. The target-only decoder was unchanged. Prefill is excluded. The fused driver consumes random numbers in fixed blocks, so generated trajectories differ from the longer experiment.

| Method | Characters | Target calls | Scored rows | Characters/call | Median characters/s |
|---|---:|---:|---:|---:|---:|
| Target only | 36,864 | 36,864 | 36,864 | 1.000 | 2,635 |
| GBV | 36,892 | 9,782 | 228,100 | 3.771 | 3,727 |
| Count-conditioned | 36,880 | 8,996 | 210,026 | 4.100 | 4,303 |
| Posterior | 36,890 | 8,915 | 208,011 | 4.138 | **4,377** |

In the [interleaved runs](fused.csv), the posterior decoder was faster than target-only on 9/9 pairs, with a median within-pair throughput ratio of **1.511×**. It beat GBV on 6/9 (median ratio 1.204×) and count-conditioned on 6/9 (1.052×). A median of ratios can differ from a ratio of medians. All three speculative methods benefited in the comparison against target-only. The modest differences between speculative methods are noisy on this shared CPU. These runs establish feasibility for this small decoder. They do not isolate the timing effect of fusion across runs or predict GPU throughput.

Replaying the same random draws through the two implementations for at least 2,048 characters per speculative method on checkpoint 10 gave identical packed token lists, retained nodes and output characters. Each vocabulary probability differed by less than $10^{-5}$.

### What survived longer generation?

We reran the fused decoder to at least **8,192 characters** per pair. The same prompts and random seeds extend the earlier sequences, so these are timing repetitions with longer trajectories, not nine additional independent prompts. The [longer runs](fused-long.csv) give the following comparisons. Throughput ratios are computed within each checkpoint–prompt pair before taking the median.

| Comparison method | Characters/call | Median characters/s | Posterior throughput divided by comparison | Pairs faster with posterior |
|---|---:|---:|---:|---:|
| Target only | 1.000 | 2,510 | 1.550 | 8/9 |
| GBV | 3.752 | 3,440 | 1.123 | 6/9 |
| Count-conditioned | 4.102 | 4,208 | 0.954 | 2/9 |
| Posterior | 4.141 | 3,798 | 1 | — |

Against count-conditioning, marginalizing the count saved 173 of 17,980 target calls at nearly equal output length. The timing comparison **reversed**. The gain of about 1% in characters per call leaves room for only about 1% more time per call before the throughput advantage disappears. Both the arithmetic of the selector and CPU scheduling can matter at this scale. The experiment supports retaining duplicate continuations much more clearly than paying extra for the full count distribution.

### Reproduction

Use Python, NumPy, SciPy, a C++17 compiler and the [Tiny Shakespeare text](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt). From this directory on Linux run

~~~sh
export OPENBLAS_NUM_THREADS=1
g++ -O3 -std=c++17 -fPIC -shared step.cpp -o step.so
python replay.py /tmp/shakespeare.txt
python oracle.py
python benchmark.py /tmp/shakespeare.txt
python benchmark.py /tmp/shakespeare.txt --generate 12288
python benchmark.py /tmp/shakespeare.txt --target 12288
g++ -O3 -std=c++17 -fPIC -shared fused.cpp -o fused.so
python fused.py /tmp/shakespeare.txt ./fused.so replay
python fused.py /tmp/shakespeare.txt ./fused.so 4096
python fused.py /tmp/shakespeare.txt ./fused.so 8192 fused-long.csv
~~~

[replay.py](replay.py) enumerates all marked tuples in rational arithmetic on 120 small random problems. The largest discrepancy from the compiled joint token/count law was $2.23\times10^{-16}$ or less. Sequential KV replay of retained nodes over 64 blocks per checkpoint differed by at most $2.03\times10^{-6}$ in token probability. The separate [offline study](theory.md#measuring-the-gap) compares four selectors on 256 complete trees.
