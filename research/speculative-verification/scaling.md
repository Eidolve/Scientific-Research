# Vocabulary scaling of the C++ verifier

On a synthetic 128,000-token distribution with eight iid drafts, the
[explicit mark implementation](verifier.cpp) gains **12.84 percentage
points** of hit probability over recursive rejection. It spends an extra
**74.98 ms per row** on this CPU. If each hit saves a fixed $L$ milliseconds
and other costs cancel, it pays for itself only for
$L>(t_{\rm mark}-t_{\rm recursive})/(h_{\rm mark}-h_{\rm recursive})$,
about **584 ms** here. A higher hit rate alone does not establish faster
decoding. [Grouping likelihood ratios](grouping.md) reduces the same estimated threshold to 2.88 ms at 1,024 groups while keeping the exact target law.

| Vocabulary | Draft support | Drafts | Mark hit % | Recursive hit % | Mark ms | Recursive ms |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | Full | 4 | 83.56 | 72.23 | 0.769 | 0.006 |
| 4,096 | Full | 8 | 93.17 | 80.29 | 1.208 | 0.010 |
| 32,000 | Full | 4 | 83.20 | 71.93 | 9.477 | 0.044 |
| 32,000 | Full | 8 | 92.93 | 80.08 | 16.058 | 0.081 |
| 128,000 | Full | 4 | 82.91 | 71.66 | 58.510 | 0.176 |
| 128,000 | Full | 8 | 92.72 | 79.88 | 75.269 | 0.285 |
| 128,000 | 128 | 4 | 40.71 | 39.50 | 0.878 | 0.352 |
| 128,000 | 128 | 8 | 43.05 | 41.96 | 0.871 | 0.636 |

The [full table](scaling.csv) also includes truncated drafts at the smaller
vocabularies. Truncating and renormalizing the draft changes its law. This
reduces time spent sorting and constructing marks, but for these heavy
tails it sacrifices more hits than the verifier recovers.

**Setup.** For each of six seeds and zero-based index $i$, use
$p_i\propto (i+5)^{-1.12}e^{X_i}$ and
$q_i\propto (i+5)^{-1.01}e^{Y_i}$, with independent normal draws of
standard deviation 0.85 and mean zero. The target always has full support.
These are synthetic probability rows, without a language model. Each
method receives the same 32 fresh draft tuples per seed after a warmup.
The means cover 192 timed calls per setting with alternating method order
on one thread of an AMD EPYC 7763, GCC 14.2. Times include rebuilding the
plan and sampling the final token. They exclude constructing the laws,
drawing proposals and uniforms, and computing theoretical hit rates.
Recursive rejection stops on acceptance and reuses its residual buffer.

**Numerical comparison.** The reported hit rates are law averages. A
separate long-double prefix scan evaluates the maximum hit probability.
Across all cases, the largest absolute deviations of the returned winner
mass from one and the overlap $\sum_i\min(p_i,\mathrm{win}_i)$ from
the optimum were below $1.0\times10^{-13}$ and $2.0\times10^{-14}$,
respectively. This comparison concerns the reported law.
Recursive hit rates use $r_0=p$, $r_{j+1}=(r_j-q\sum_i r_{j,i})_+$
and $1-\sum_i r_{k,i}$.

~~~sh
g++ -O3 -std=c++17 scaling.cpp verifier.cpp -o /tmp/scale_bench
/tmp/scale_bench > scaling.csv
~~~

[scaling.cpp](scaling.cpp) uses fixed seeds. Random distribution transforms
can vary across C++ standard libraries. Wall times vary with system load.
