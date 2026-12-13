# What a selector can and cannot guarantee

Use the notation in the [main paper](README.md). A **winner path** is one of the drafted paths, chosen before the final reverse pass. Write $b_v$ for the probability it visits prefix $v$ and $a_v$ for the probability of visiting and accepting that prefix, excluding the correction token. At the root $a=b=1$. A fixed winner law admits the block budgets

$$
0\le a_{vi}\le a_v p_v(i),\qquad a_{vi}\le b_{vi}.
$$

These are the single-path constraints of [Thomas et al., Theorems 3.3 and 4.6](https://arxiv.org/pdf/2602.16961). The reverse sweep realizes the largest feasible values, setting each child to the minimum of its two upper bounds. The expected block length, including the correction, is $\sum_v a_v$.

## One step with an inherited budget

Condition on reaching $v$ in the winning path. Write $s=a_v/b_v$. Let $M$ be the surviving path count, with probability generating function $G$. The $M$ next tokens have independent law $q$ given $M$. Each child has cap $c_i=s p_i$. If $w_i$ is the local winner probability, the score is $\sum_i\min(c_i,w_i)$.

For a set $S$, all candidates fall in $S$ with probability $G(q(S))$. Thus the unavoidable excess is at least $\max_S[G(q(S))-c(S)]$. The [sparse score construction](../speculative-verification/README.md) attains it also for $s<1$. In detail, omit zero proposal masses and sort remaining tokens by increasing $c_i/q_i$, keeping the $p_i/q_i$ order when $s=0$. With cumulative proposal masses $x_j$, the initial winner masses are $w_j=G(x_j)-G(x_{j-1})$, with $x_0=0$ and indices starting at one. Slopes $v_j=w_j/q_j$ are nondecreasing by convexity.

Starting with diagonal token-score masses, queue each earlier deficit $i$ and fill it from later excess $j$ by swapping $\delta/(v_j-v_i)$ of diagonal mass between those two score bins, where $\delta$ is the smaller of the remaining excess and deficit. A swap moves $\delta$ winner probability from $j$ to $i$. For every participating pair, $v_i<c_i/q_i\le c_j/q_j<v_j$. Hence the sum of swaps involving token $i$ never exceeds $q_i$, by dividing its total change by the smallest possible slope gap, at least $|v_i-c_i/q_i|$. Equal slopes cannot trade.

The total discarded excess after the scan is the maximum initial cumulative excess of any prefix, including the empty prefix. This follows by tracking cumulative excess as discarded excess minus waiting deficit. Every prefix is a set in the lower bound, proving equality. This proof only uses nonnegative caps. Since the winner masses sum to one, subtracting the discarded excess from one gives the optimal next accepted mass at this inherited state,

$$
1-\max_S[G(q(S))-s p(S)] = \min_T\left[s(1-p(T))+1-G(1-q(T))\right].
$$

The second form takes $T$ to be the complement of $S$. Taking $S$ to be the full vocabulary shows that the accepted mass cannot exceed $s$. When $s=0$ the value is zero. Conditioning additionally on the realized count cannot improve this optimum. A sum of per-count maxima is at least the maximum of the weighted sum. The inequality can be strict. For instance, let $s=1$, $q=(1/2,1/2)$, $p=(5/8,3/8)$ and counts one and two equally likely. Always selecting the first type when present realizes $p$ exactly. Requiring the target separately at each count gives best mean acceptance $15/16$.

## Two levels dominate greedy ratio ranking

**Theorem.** For depth two, the posterior method has expected block length at least that of the lexicographic $p/q$ greedy multi-path block verifier (GBV), with identical iid proposals and tie order. The argument also works for a random initial width independent of the drafts.

Before any exchanges, score order at the root is the GBV order. Consider one diagonal exchange that moves $\delta$ winner mass from a surplus token $j$ to a deficit token $i$. Let $c_{i,r}$ be the unconditional mass of winning $i$ with $r$ copies of $i$ present.

* Every $c_{i,r}$ weakly increases. Conditional on the count, the positions occupied by $i$, and the initial width, the score at each $i$ position shifts stochastically upward. At each other position the score conditional on a non-$i$ token shifts downward. Independent monotone couplings preserve or create an $i$ win, with the same first-position tie rule.
* Every $c_{j,r}$ weakly decreases by the reverse argument. Other tokens' count-specific winning probabilities stay fixed because both their own mark law and the aggregate mark law on their complement are unchanged.

After a root win on $i$, the largest possible unconditional second hit mass there equals

$$
h_i=\min_S\left[a_i(1-p_i^{\rm next}(S))+
\sum_r c_{i,r}\left(1-(1-q_i^{\rm next}(S))^r\right)\right].
$$

This is the one-step result above, multiplied by the root winner mass, with $S$ ranging over next tokens. Every coefficient of $a_i$ or $c_{i,r}$ is in $[0,1]$. Thus $h_i$ cannot decrease. The surplus token's accepted mass $a_j$ stays fixed, while the sum of its count-specific mass decreases is $\delta$. Its $h_j$ drops by at most $\delta$. The first-step gain is exactly $\delta$, paying for the entire possible second-step loss. Iterating the exchange and using the optimal second step proves the claim, since GBV uses just one feasible second-step policy.

**Why the guarantee ends at two.** Take two paths of depth three. At the root, $q(A)=1/2$, $p(A)=3/5$, with the remaining mass on $B$. After either symbol, the target next token is always $X$. The draft supplies $X$ with probability $3/4$ after $A$ and zero after $B$. The last token is deterministic and common to both laws.

GBV chooses $A$ whenever possible, with mass $3/4$. Its first accepted mass is $3/5+1/4=17/20$. Both paths start with $A$ with probability $1/4$. Therefore $AX$ wins with mass $(3/4)(3/4)+(1/4)(3/4)(1/4)=39/64$, enough to accept $3/5$ on each of the next two levels. Total length is $3.05$.

Our method matches the entire first marginal. The double-$A$ event still has mass $1/4$, so $AX$ wins with probability $(3/5)(3/4)+(1/4)(3/4)(1/4)=159/320$. Total length is $1+1+2(159/320)=2.99375$. Deliberate oversupply can pay dividends on multiple later levels. This is a strict counterexample to global optimality.

## The best selector without inspecting future draft draws

Suppose all transition tables are known, but the selector must choose the next winning token before seeing any unread draft suffixes. It retains every path with that token and can use fresh randomization. The selector may know the target and draft tables off the realized paths. The terminal block verifier can use the entire selected path. We call this an adapted selector. This information model differs from restricting access to off-path probability tables.

**Proposition.** The following linear program optimizes this class exactly. At each prefix $v$, let $x_{v,m}$ be its winning mass with $m$ surviving paths. Only $x_{\varnothing,k}=1$ is positive at the root. For each histogram $h$ of $m$ iid draws from $q_v$, introduce nonnegative flow $y_{v,m,h,i}$ on tokens with $h_i>0$. Impose

$$
\sum_{i:h_i>0} y_{v,m,h,i}= x_{v,m}\Pr_{q_v,m}(h),\qquad
x_{vi,r}=\sum_{m,h:h_i=r} y_{v,m,h,i},\qquad b_v=\sum_m x_{v,m}.
$$

Maximize $\sum_v a_v$ with the block budgets above. Necessity follows by conditioning. For sufficiency, on observing the histogram choose $i$ proportionally to $y_{v,m,h,i}$. The unread suffixes are still independent given the selected token and count. Induction realizes every occupancy. No additional memory of the earlier path order or scores can improve the LP objective.

For **two drafts**, no histogram variables are necessary. Let $Q_v$ be the probability a single draft reaches $v$. The mass with two survivors is exactly $Q_v^2$, since both paths have to share $v$, in which case the selector is forced to follow it. All other winners at $v$ have one survivor. Use the block budgets, conservation of $b$, $b_v\ge Q_v^2$, and

$$
\sum_{i\in S} b_{vi}\le b_v q_v(S)+Q_v^2 q_v(S)(1-q_v(S))
$$

for every child subset $S$. These are precisely the coverage bounds for a mixture of one and two candidates. They are sufficient by the score construction with demand $b_{vi}/b_v$, and the next two-survivor mass is forced independently of the particular scores. To find a violated inequality it suffices to scan prefixes sorted by decreasing $b_{vi}/q_v(i)$, putting zero proposal masses first. The right side is concave in $q_v(S)$, so at a most violated set its tangent yields a linear maximization attained by such a prefix. Equivalently the negative of the right side is convex, and the tangent lower bound is exact at that set. This gives polynomial separation in the size of the explicit tree.

### Avoiding enumeration of histograms at larger widths

For each state $(v,m)$, take the $mV$ possible outcomes $(i,r)$ with $1\le r\le m$. A realized histogram offers exactly the outcomes $(i,h_i)$ with $h_i>0$. Instead of carrying the histogram, carry a distribution on **priority orders of outcomes**. Each order sends the mass of state $(v,m)$ to the first available outcome. This representation is exact. For any linear objective on the outcomes, the best histogram-dependent choice is the available outcome of highest weight. Sorting by weight implements that choice by a single order. Thus the convex hulls of these two finite policy sets have identical support functions and coincide.

The transition probabilities and best order for arbitrary weights can be calculated without listing histograms. For a set $T$ of outcomes, the probability that at least one of them is available is

$$
C_m(T)=1-m![z^m]\prod_{i=1}^V
\sum_{\substack{0\le r\le m\\(i,r)\notin T}}
\frac{q_v(i)^r z^r}{r!}.
$$

The product enumerates precisely the multinomial counts avoiding $T$. Truncate every factor and intermediate product after degree $m$. Along an order, the successive increments of $C_m$ are its transition probabilities. Direct multiplication costs $O(Vm^2)$ per prefix of the order. This supplies a polynomial pricing algorithm for the flow LP with a column per state and priority order. Indeed the reduced benefit of a column is a constant plus the expected child dual value, optimized by the ordering above. This is polynomial in the size of an explicitly supplied tree and in the path count. It does not make access to an entire language model tree cheap. The small numerical examples use the more direct histogram formulation.

### Measuring the gap

[oracle.py](oracle.py) compares the histogram program to the two-draft constraints, the online selectors and a verifier allowed to inspect all sampled suffixes. The last solves [Thomas et al., Theorem 4.6](https://arxiv.org/pdf/2602.16961) using leaf variables and the same sorted-prefix separation on $b(S)\le 1-(1-Q(S))^k$. Given its optimal leaf law, the one-step score construction can select a path by treating entire leaves as token types. The price is access to the explicit leaf table, exponential in depth for a full vocabulary tree.

Each row averages 64 complete trees with independent uniform-simplex transitions for target and draft at every node. Scores are expectations over all proposals computed by recursion or linear programming, including one correction token.

| Vocabulary | Depth | Paths | GBV | Posterior | Adapted optimum | Full optimum |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3 | 2 | 2.76850 | 2.87264 | 2.87462 | 2.91575 |
| 3 | 2 | 2 | 2.21258 | 2.24021 | 2.24129 | 2.25399 |
| 2 | 3 | 4 | 2.97676 | 3.25342 | 3.27014 | 3.33264 |
| 3 | 2 | 4 | 2.35532 | 2.52395 | 2.53836 | 2.57544 |

The two-draft formulation and explicit histogram program differed by at most $1.75\times10^{-8}$ in the floating-point solves. The full optimum exceeded the adapted optimum by over $10^{-7}$ in 199 of 256 cases. This experiment measures the cost of committing before seeing future draws. It is separate from the on-path language benchmarks.
