# Learning which tokens to cover with four proposals

The best table for one draft need not be the best one for four. We can train directly on the probability of rejection under the [optimal iid verifier](README.md), using only target probabilities. No categorical draws or gradients through the sampler are required.

## A convex objective in probabilities

Let $x$ be the full context visible to the target and $z(x)$ the information available to the draft. For each value $z$, learn one probability vector $q_z$. Let the teacher distribution $p_x$ be fixed. The empirical objective is the mean of

$$
\ell_k(p_x,q_{z(x)})=\max_{S\subseteq[V]}\{q_{z(x)}(S)^k-p_x(S)\}.
$$

Convexity of a nonnegative mass raised to $k\ge1$ and closure under maxima give convexity over the product of probability simplices. This follows directly from the [known optimal value](https://arxiv.org/abs/2502.18779). Neural parametrization need not preserve convexity. A maximizing prefix $S$ in ascending $p_i/q_i$ order gives a valid subgradient in the probabilities,

$$
g_i=k q(S)^{k-1}\mathbf 1(i\in S).
$$

Indeed the selected term is tight and its tangent minorizes the full loss. When the loss vanishes we may use the empty cut and gradient zero. At $k=1$ the loss equals total variation. At larger $k$ a proposal assigned to the same well-covered region repeatedly can cost more than its individual error would suggest.

**A counterexample to training for the wrong width.** Half the contexts require token A with certainty and half require B with certainty. For equal frequencies every distribution on the two tokens is optimal at one slot. At $k>1$, the loss $(q_A^k+q_B^k)/2$ uniquely selects a balanced draft. More generally for deterministic teachers with frequencies $f_i$ the loss is $\sum_i f_i(1-q_i)^k$. For $k>1$ its minimizing probabilities satisfy

$$
q_i=\left[1-(\lambda/(kf_i))^{1/(k-1)}\right]_+,
$$

for positive frequencies with the constant chosen to sum to one, with zero mass on unused tokens. This follows from equal marginal gain on the active coordinates and the one-sided derivative at zero. For $f=(.8,.2)$, the one-slot optimum puts everything on A, while four slots give $q_A=\sqrt[3]{4}/(1+\sqrt[3]{4})\approx .614$. Forward KL would give .8. This predicts a possible reversal in model rankings as the verification budget changes.

## Controlled experiment

[distill.py](distill.py) uses the [three trained Transformers](README.md#language-experiment). Each table observes only the last two characters. For each seed, draw 24,576 training starts without replacement, 4,096 validation starts and the same 4,096 test starts as in the verification experiment. Distill distributions, not hard labels. Each table has $65^3$ entries. Unseen suffixes always retain the interpolated training-count estimate.

* **Forward KL** averages teacher probabilities within each suffix.
* **Reverse KL** normalizes the geometric mean.
* **Squared Hellinger** normalizes the squares of the mean square roots. Maximizing the average affinity proves this formula by Cauchy–Schwarz.
* **Cut loss** averages the current subgradients per suffix and takes a multiplicative update proportional to $q\exp(-3\bar g/\sqrt t)$, starting at the count table. Report the average of the 80 pre-update iterates. This is a finite optimization run with no claim that every empirical minimum was attained.

All four learned tables receive the same tuning grid. For a suffix seen $m$ times, mix the estimate with the count table using weight $m/(m+s)$ for the learned estimate, with $s\in\{0,4,16,64\}$. Then raise probabilities to a power from $0.70,0.85,1,1.15,1.30,1.45$ and renormalize. Select by validation optimal four-draft acceptance. Count-only gets the same power grid. All three seeds chose the same settings per method. The teacher passes including validation and test took 26.3–26.8 seconds per model. The 80 cut updates took 14.5–14.9 seconds more on this CPU, with model runs in parallel on one BLAS thread each. The other learned tables need only one aggregation after the teacher pass. Inference uses the same lookup across all methods.

| Table | $s$, power | Raw hit at 4 | Tuned hit at 4 | Recursive at 4 | Hit at 1 | Distinct at 4 | Draft NLL |
|---|---|---:|---:|---:|---:|---:|---:|
| Counts | —, .85 | 91.235% | 91.600% | 85.733% | 65.947% | 2.995 | 2.092 |
| Forward KL | 4, .85 | 91.360% | 91.968% | **86.158%** | 66.674% | 2.992 | 2.090 |
| Reverse KL | 64, .85 | 87.981% | 90.940% | 85.192% | 67.224% | 2.934 | 2.093 |
| Hellinger | 64, .85 | 90.064% | 91.642% | 85.923% | **67.310%** | 2.950 | **2.079** |
| Cut loss | 4, 1 | **92.224%** | **92.400%** | 85.686% | 62.828% | 2.975 | 2.166 |

Only the raw column omits tuning. Distinct is the expected number $\sum_i[1-(1-q_i)^4]$ of child states to score. Draft NLL uses observed next characters in nats. The target distribution of the final generation remains fixed under every exact verifier. The table measures analytical acceptance on teacher-forced inputs. [Per-seed results](distill.csv) retain all raw and tuned comparisons.

**The decisive change is the verifier.** With optimal verification, the cut-trained table improved on tuned forward KL by 0.425, 0.417 and 0.453 percentage points across seeds. It required slightly fewer distinct children. With recursive rejection, forward KL won by 0.472 percentage points on average. Using only one draft widened the deficit to 3.85 points. So fitting this objective can pay for itself only in a compatible inference system. Even the four-slot gain over tuned forward KL is about 0.22% of $1+H$ emitted tokens per call, before charging for extra training. This is much smaller than the gain from changing the verifier itself.

[LK losses](https://arxiv.org/abs/2602.23881) study acceptance-oriented draft training. [Beyond the Point Mass](https://arxiv.org/abs/2610.28355) compares distributional losses for acceptance length, motivating the forward KL and affinity comparisons. [Draft calibration](https://arxiv.org/abs/2611.33111) motivates separating model quality from tuning. Here the optimized event is a hit within an **unordered iid sibling set** given exact verification. We have not tested multi-step block generation, learned neural drafts or serving throughput for these tables.
