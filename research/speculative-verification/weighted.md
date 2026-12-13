# Which accepted tokens are worth the most?

Suppose a hit on token $i$ saves $w_i\ge0$ units of work. A token with a reusable continuation can be more valuable than one that ends a draft path. We seek a joint distribution of $k$ iid drafts from $q$ and one output with law $p$, maximizing the expected saved work. The value depends only on the hit token. Gains depending on the realized draft tuple require a different problem.

With $p=(.43,.47,.10)$, $q=(.20,.20,.60)$, $k=2$ and $w=(3,1,2)$, two optimal hit-rate policies give different utility.

| Priority | Hit masses by token | Hit probability | Expected gain |
|---|---|---:|---:|
| Decreasing $p_i/q_i$ | $(.28,.36,.10)$ | .74 | 1.40 |
| Decreasing $w_i$ | $(.36,.28,.10)$ | .74 | 1.56 |

The first two tokens together occur with probability $.64$. Each occurs on its own or together with other tokens with probability $.36$. The more valuable token can receive the entire $.36$, leaving $.28$ for its competitor.

## Optimal allocation

Write $D$ for the set of proposed tokens and $Y$ for the final token. Define

$$
a_i=\Pr(Y=i,\ i\in D),\qquad
c(T)=\Pr(D\cap T\ne\varnothing)=1-(1-q(T))^k.
$$

Any verifier has $0\le a\le p$ and $a(T)\le c(T)$ for every token subset $T$. Together these imply

$$
a(S)\le h(S)=\min_{T\subseteq S}\big[p(S\setminus T)+c(T)\big].
$$

Order tokens $i_1,\ldots,i_V$ by decreasing gain. Let $S_j$ be the first $j$ tokens, with $S_0=\varnothing$. Choose

$$
a_{i_j}=h(S_j)-h(S_{j-1}).
$$

**This choice maximizes utility and simultaneously maximizes hit probability.** Here is a proof including achievability.

1. Coverage $c$ is monotone and submodular, since for any realized set $D$ the indicator of hitting it has diminishing returns. The function $h$ is monotone by restricting a minimizing subset to a smaller domain. It is submodular by taking minimizers for two sets, using their union and intersection as competitors and applying submodularity of $c$. The two modular $p$ terms sum to the same number on either side.
2. The increments are nonnegative and at most $p_{i_j}$ by keeping the previous minimizer. For any subset $B$, diminishing returns lets us bound the sum of its increments by taking each increment with just the preceding elements of $B$ present. Hence $a(B)\le h(B)\le c(B)$.
3. With $w_{i_{V+1}}=0$, the objective is $\sum_{j=1}^V(w_{i_j}-w_{i_{j+1}})a(S_j)$. Every coefficient is nonnegative. Our increments attain all the prefix bounds, including $a(S_V)=h(S_V)$.
4. Use the [score construction](README.md) with demand $a$ in place of $p$ to choose a winning draft with marginal $b$. Indeed $a(T)\le c(T)$ means no suffix of the score order requires more mass than its original winning probability, so all deficits can be filled. Tokens with $q_i=0$ have $a_i=0$. The resulting $b$ dominates $a$. Coupling the winner maximally with $p$ gives hit mass at least $\min(b_i,p_i)\ge a_i$ for each token. Their sum cannot exceed $h(S_V)$, so every inequality is tight. Even a residual draw cannot create an additional hit of positive probability.

## Computing all prefixes with two sorts

The gain priority and the ratio order may disagree completely. Recomputing $h$ from scratch at all prefixes costs quadratic time even after sorting.

Define $M_j$ as the inclusion-wise largest maximizer over $T\subseteq S_j$ of

$$
F(T)=p(T)-c(T)=p(T)+(1-q(T))^k-1.
$$

These largest maximizers exist and form a nested chain. Indeed $F$ is supermodular. For maximizers at $i\le j$, the intersection is feasible at $i$ and the union at $j$. Supermodularity forces both to be optimal. Taking $i=j$ proves existence by unions. Taking $i<j$ gives nesting.

A single optimizer can be found by scanning in decreasing $p_i/q_i$ and keeping the **last** maximizing prefix. To see why, fix the optimizing draft mass $x=q(M_j)$. Replacing the convex function $(1-z)^k$ by its tangent at $x$ gives a lower bound exact at the optimizer. Thus $M_j$ maximizes the linear score with coefficients $p_i-k(1-x)^{k-1}q_i$. All positive coefficients must be included. Any missing zero coefficient could be added without decreasing the original value, so the largest maximizer includes those as well. This explains the ratio order, including tokens with $q_i=0$ placed first. The same argument works after forcing an initial set of draft mass $b$, using $(1-b-z)^k$.

Start with $M_0=\varnothing$ and compute $M_V$ by one scan. At interval $[l,r]$ keep just $q(M_l)$ and the list $M_r\setminus M_l$ in ratio order.

- At midpoint $j$, the optimizer must contain $M_l$ and stay inside $M_r$. Scan only list entries already available at $j$. This determines $M_j\setminus M_l$.
- Partition the list stably. The selected entries go to $[l,j]$, the others to $[j,r]$. The right interval also inherits the selected draft mass in its forced set.
- An empty list leaves all its token caps $p_i$ unchanged. At a leaf $r=l+1$, a nonempty difference $B=M_r\setminus M_l$ must contain the new token $i_r$. Otherwise the larger optimizer was already available. Its allocation is $c(M_r)-c(M_l)-p(B\setminus\{i_r\})$ by subtracting the two ranks.

Each token enters at most one child at a level. The scans use $O(V\log V)$ arithmetic operations with a constant-cost power operation, and the active lists use $O(V)$ space. Exact rational powers have additional bit cost. Calculating powers by repeated squaring costs $O(\log(k+1))$ multiplications per call.

[Thomas and Pal, Theorem 6.2 and Lemma 6.3](https://arxiv.org/pdf/2511.15898) derive an arbitrary-order greedy formula for the outer transport problem. Their cumulative-minimum shortcut chooses an order aligned with likelihood ratios. Here gain order is prescribed independently. The recursion specializes the general idea of splitting a box-constrained submodular optimization problem by weight, as in [Shioura et al., §4](https://doi.org/10.1007/s10107-014-0814-9). The ratio scan makes each split linear, and the winning-draft construction realizes the resulting allocation.

## Reproduce

~~~python
from fractions import Fraction as F
from weighted import allocation
from verify import plan

p = [F(43,100), F(47,100), F(1,10)]
q = [F(1,5), F(1,5), F(3,5)]
a = allocation(p, q, 2, [3, 1, 2])
bins, winner, residual = plan(p, q, 2, demand=a)
assert a == [F(9,25), F(7,25), F(1,10)]
assert [min(x,y) for x,y in zip(p, winner)] == a
~~~

The allocator uses the Python standard library. For an independent comparison run `python weighted.py` with SciPy installed. The reference LP has one variable for each ordered draft tuple and output token, one equality per tuple fixing its iid probability, and one equality per token fixing its target probability. Its objective awards the token gain if the token appears anywhere in that tuple. On 64 generated instances with $2\le V\le5$ and $1\le k\le4$, the largest absolute difference between the rational allocation value and the floating-point HiGHS optimum was $1.51\times10^{-14}$. All subset coverage inequalities were also checked with rational arithmetic.
