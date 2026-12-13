# Removing the vocabulary sort without biasing the output

At $V=128{,}000$ the [full sparse sampler](scaling.md) spent 75.27 ms per row with eight drafts in a synthetic stress experiment. The obstacle was constructing a full ordering and score plan, including for tokens absent from the tuple. We can perform the construction on a histogram instead. **The approximation affects how often we reuse a draft. The output law remains exactly the original target in real arithmetic.**

## A finite bound

Let $H^*$ be the optimal probability that a token with law $p$ is present among $k$ iid proposals from $q$. Divide $[0,k)$ into $B$ equal intervals and put ratios $r_i=p_i/q_i\ge k$ and tokens with $q_i=0$ in a final group. Use one pass to compute group probabilities $P_g,Q_g$.

1. Map each proposed token to its group. Run the [exact score construction](README.md) on $P,Q$, stopping at the winning **position** before correction. Write $b_g$ for the winning group law.
2. Return to the original token at that position. The selection used only group identities and independent randomness. Its token law is $a_i=b_g q_i/Q_g$ in groups with positive $Q_g$, and zero elsewhere.
3. Keep token $i$ with probability $\min(1,p_i/a_i)$, otherwise sample from the normalized positive part of $p-a$. This gives exactly $p$. The probability of a direct keep is $H_{\rm keep}=\sum_i\min(a_i,p_i)$. A replacement can still be present in the tuple. Count these by checking the output against the original ids.

**Theorem.** With $H$ the probability of any hit,

$$
H^*-\frac{k}{4B}\ \le\ H_{\rm keep}\ \le\ H\ \le\ H^* .
$$

**Proof.** Grouping can only increase the optimal hit probability. Every original coupling projects to a group coupling that preserves every previous hit. The group optimum equals $\sum_g\min(P_g,b_g)$. For a finite interval with positive mass let $R$ be the ratio of a random token drawn from $q$ conditional on this group, and $c=b_g/Q_g$. The contribution to the gap between the group optimum and the keep probability is

$$
Q_g\{\min(\mathbb E R,c)-\mathbb E\min(R,c)\}
\le \tfrac12 Q_g\mathbb E|R-\mathbb E R|
\le Q_g\, k/(4B).
$$

The first inequality follows by expanding the minimum with an absolute value and using the triangle inequality. The second follows from Cauchy–Schwarz and the variance bound for an interval of width $k/B$. In the tail, $b_g\le\Pr(g\text{ is proposed})\le kQ_g$, so every positive-$q$ token has $a_i\le p_i$ and there is no loss. Zero-$q$ tokens also have $a_i=0$. Summing proves the bound.

The same argument gives the sharper data-dependent bound $\tfrac12\sum_g Q_g\,\mathbb E_g|R-\mathbb E_g R|$ over finite groups. More generally a nonuniform histogram incurs at most one quarter of its $q$-weighted finite interval widths. An implementation can choose $B$ before seeing the drafts. Choosing groups based on the sampled proposals would require a different proof.

With constant-cost powers, time is $O(V+B\log(B+1)+k\log(B+1))$. Using $B=\lceil k/(4\epsilon)\rceil$ makes the worst-case loss at most $\epsilon$. The C++ implementation uses $O(B+k)$ extra space on a keep if the caller does not request the winner law. On a rejection it allocates a length-$V$ residual. It could use two scans instead. It never discards target tail mass.

## Throughput and the cost of a miss

Using the [same six heavy-tailed laws](scaling.md) with full proposal support, 128,000 tokens and eight drafts, the optimal hit rate was 92.7181%. Each timing is the mean over 192 single-row calls. The binned implementation returns a token without writing all winner probabilities during timing. A separate pass computes keep probabilities. The full-sort reference stores the winner law. Relative times describe these implementations and include both effects.

| Finite groups | Mean direct keep | Largest gap to optimum, pp | Binned ms | Recursive ms |
|---:|---:|---:|---:|---:|
| 16 | 87.4073% | 5.720 | .821 | .272 |
| 64 | 91.4012% | 1.452 | .521 | .295 |
| 256 | 92.3861% | .346 | .753 | .305 |
| 1,024 | 92.6471% | .077 | .658 | .290 |

Here pp denotes percentage points. The recursive method has 79.8752% hit probability. At 1,024 groups the observed excess cost of .367 ms divided by the guaranteed-by-overlap mean hit improvement of .12772 gives about **2.88 ms per additional hit**. If a reusable token saves a constant amount of future work and everything else cancels, the mean savings need to exceed this figure for a gain based on direct keeps alone. For 64 groups the corresponding figure is about **1.96 ms**. These thresholds depend on the timings, the distributions and the assumption about future work. The nonmonotone timings are one reason to measure again on the intended hardware. No model execution is included. [All 48 measurements](binned.csv) cover three vocabulary sizes, two support choices, two widths and four histograms.

On the [trained model distributions](grouped.csv), the same procedure gave the following mean probabilities across three seeds and 4,096 shared test windows. These are direct keeps calculated from the law. Sampled hits and keeps are also reported in the file.

| Drafts | 16 groups | 64 | 256 | 1,024 | Full optimum |
|---:|---:|---:|---:|---:|---:|
| 4 | 90.3600% | 91.1244% | 91.2252% | 91.2346% | 91.2355% |
| 8 | 93.1055% | 95.1363% | 95.4871% | 95.5297% | 95.5346% |

These small models have only 65 vocabulary items. This experiment isolates how much the grouping loses on actual predictions. The large-vocabulary rows are synthetic.

## Reproduce

Follow the [corpus instructions](README.md#reproduce), then run from this directory. [binned.cpp](binned.cpp) includes the shared score implementation. The `verify_binned` ABI accepts a null winner-law buffer. The flag indicates keeping the winner, so the caller must check membership for reuse after a correction.

~~~sh
export OPENBLAS_NUM_THREADS=1
for b in 16 64 256 1024
do
  g++ -std=c++17 -O3 -DBENCH_BINNED -DBIN_COUNT=$b scaling.cpp binned.cpp -o /tmp/scale$b
  /tmp/scale$b > /tmp/binned$b.csv
  g++ -std=c++17 -O3 -fPIC -shared -DBIN_COUNT=$b binned.cpp -o /tmp/b$b.so
done
python3 grouped.py /tmp/shakespeare.txt models /tmp
~~~

The published `binned.csv` concatenates the four synthetic runs with the bin count prepended. [grouped.py](grouped.py) writes `grouped.csv` and compares every held-out keep probability to the full prefix optimum.
