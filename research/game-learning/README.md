# Learning a hidden extensive-form game from paired sequence gradients

**When does a short sequence of policy evaluations contain the entire game?** In an extensive-form game with $R$ private types and a known forest of public terminal sequence pairs, $R$ deliberately chosen two-sided gradient queries identify every hidden payoff block when the local probe matrices are invertible. Section 3 constructs such probes when the private type persists and initial decisions have at least two actions. For arbitrary dense blocks this is optimal in paired queries for full identification. On cycles we characterize the ambiguity exactly and identify which new policies can still be evaluated.

On standard Leduc hold’em, three queries in each direction followed by a sequence-form linear program give a full best-response gap of $1.39\times10^{-15}$ chips per hand. The same approach works on three enlarged or standard trees with hidden randomized terminal payoffs. Under noisy observations our best design on these particular games uses **six one-sided queries** at three ranks. It uses the same number of returned vectors and achieves a smaller median gap than three paired queries.

This is a model-based learning result with known sequence constraints and public support. A query returns all entries of a sequence gradient, including at unreached actions. A sample of one hand, a scalar reward or a policy gradient through logits does not supply that information.

## 1. From self-play to identification

[Cogentic's fictitious play paper](https://github.com/google-research/google-research/blob/master/cogentic_research_papers/fictitious_play_convergence/Fictitious_Play_Convergence.pdf) constructs slow, tie-free simultaneous fictitious play trajectories. That result concerns a prescribed update rule. We ask which aspects of the unknown game are already determined by the feedback. We change the query policy and exploit publicly known sparsity. No claim here changes the convergence bound for fictitious play.

We use [first-order matrix-game feedback](https://arxiv.org/abs/2304.12768) with [sequence-form constraints](https://doi.org/10.1006/game.1996.0050). Write the payoff as $x^T A y$ with nonnegative realization plans satisfying $E_x x=e_x$ and $E_y y=e_y$. Each plan records probabilities contributed by that player along each of their own action sequences. The oracle returns $Ay$ and $A^T x$. We count calls on each side separately.

The public support is a bipartite graph with one vertex per public sequence on each side. Each edge $ij$ allows an arbitrary $R\times R$ block $A_{ij}$ of payoffs including chance weights. Unlisted blocks vanish. The assumption concerns the locations of possible terminal pairs. Payoffs, private transfers and chance weights are hidden from the learner.

Related work on [sparse derivative recovery](https://arxiv.org/abs/2505.07308) uses two-sided compression and substitution on acyclic graphs. [Payoff sparsification](https://arxiv.org/abs/2112.03804) accelerates multiplication by a known extensive-form game. Here probes must be feasible policies. Our results concern the information left after probing, how to design these policies and how to combine noisy observations.

## 2. Identifiability and the role of cycles

Stack $R$ queries as columns. At each incident left or right vertex write $X_i,Y_j$ for the corresponding $R\times R$ slices. Assume these are invertible. Define

$$
G_i=\sum_j A_{ij}Y_j,\quad H_j=\sum_i A_{ij}^T X_i,
\quad F_{ij}=X_i^T A_{ij}Y_j.
$$

The observations give the row sums $P_i=X_i^TG_i$ and column sums $Q_j=H_j^T Y_j$ of the unknown edge matrices $F_{ij}$.

**Theorem 1.** With $e$ edges, $v$ incident vertices and $b$ connected components on these vertices, the dimension of the unidentified payoff space is $R^2(e-v+b)$. Consequently a forest permits exact identification.

**Proof.** Sign the right sums negatively to get an oriented incidence system for each scalar entry. On a spanning forest the edge values are uniquely recovered by taking a leaf's residual, assigning it to the incident edge and subtracting it at the other endpoint. The last equation per component is redundant. Each non-tree edge supplies one free parameter per entry, equivalently an alternating circulation around the corresponding fundamental cycle. The change of coordinates from $A$ to $F$ is invertible block by block.

Conversely, fewer than $R$ queries on each side leave a nonzero rank-one perturbation $uv^T$ on any one unrestricted edge. Choose $u$ orthogonal to all probes at $i$ and $v$ orthogonal to all probes at $j$. Previous observations are unchanged, including for adaptive queries on that transcript. This lower bound is for identification. Computing an equilibrium alone can require less information.

**Which extra policies are predictable?** A new right plan $y$ has uniquely determined $Ay$ exactly when $Y_j^{-1}y_j$ is constant among the right vertices of every simple cycle. Indeed a circulation with arbitrary matrix $D$ changes the transformed gradient at a cycle vertex by $D(Y_j^{-1}y_j-Y_{j'}^{-1}y_{j'})$ up to sign. Simple cycles span the ambiguity. The left condition is symmetric. Thus one can reuse different signed combinations of past probes in different parts of a game as long as the resulting plan remains feasible and the cycle equalities hold.

**One cycle of length $2l$.** After $h$ extra paired queries, form the span of differences of transformed right vectors within each query along the cycle. Write its dimension as $r_y$, and similarly $r_x$ on the left. The remaining ambiguity has dimension $(R-r_x)(R-r_y)$ because $D$ must kill the right span and its transpose must kill the left span. If extra probe slices can vary on an open set independently, generic ranks are $\min(R,h(l-1))$ on both sides. This follows by taking differences from one reference vertex and choosing successively independent columns. Therefore $\lceil R/(l-1)\rceil$ extra paired queries suffice and fewer cannot identify all blocks given the initial invertible probes. [cycle.py](cycle.py) builds the full observation operator for feasible policies with one extra off-support action. For $R=5$ the measured nullities were

| Cycle length | 0 extra | 1 | 2 | 3 | 4 | 5 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 25 | 16 | 9 | 4 | 1 | 0 |
| 6 | 25 | 9 | 1 | 0 | 0 | 0 |
| 8 | 25 | 4 | 0 | 0 | 0 | 0 |

## 3. Feasible probes and noise

Suppose the private type persists, action sets are identical across types and each initial decision admits at least two actions. In query $t$ at every initial decision, type $t$ takes a designated action. Other types use the same fixed positive distribution over the remaining actions. All subsequent decisions use positive probabilities independent of type and query. Each sequence slice is a positive scalar times $I$ or $J-I$, where $J$ is all ones. Both have smallest singular value one before scaling for $R\ge 2$. The entire batch can be submitted in parallel.

**Choosing the allocation.** Within this family maximize the worst smallest singular value over all sequences. To give each descendant at least one unit of scalar reach, a sequence needs demand

$$
D(v)=\max\left(1,\max_{h:\,\mathrm{parent}(h)=v}\sum_{a\in h}D(a)\right).
$$

Each later information set independently divides the parent's mass. Summing child demands is necessary and proportional splitting suffices, proving the recursion by induction. At an initial set with designated action $a$, the required mass is $\max(D(a),\sum_{b\ne a}D(b))$. Designating a largest demand minimizes this expression, with the other actions split proportionally. The worst singular values on Leduc increase from $1/18$ to $1/11$ for the first player and from $1/8$ to $1/4$ for the second. This objective controls the norm of the inverse probe matrices. It does not directly minimize equilibrium error.

**Fusing both sides.** With independent equal-variance Gaussian noise in each scalar gradient coordinate, the maximum likelihood fit on a tree is least squares. The only compatibility constraint on the observations per component is $\sum_i P_i=\sum_j Q_j$. Solve one Sylvester equation per component

$$
\left(\sum_i X_i^T X_i\right) Z + Z\left(\sum_j Y_j^T Y_j\right)
=\sum_i P_i-\sum_j Q_j.
$$

Then replace $P_i$ by $P_i-X_i^T X_i Z$ and $Q_j$ by $Q_j+Z Y_j^T Y_j$ before eliminating leaves. To see optimality, the corrections in the original gradient coordinates are $-X_i Z$ and $Y_j Z^T$. These are the negative adjoint of the compatibility map applied to the multiplier $Z$. They are orthogonal to its kernel and give compatibility by the displayed equation, hence minimize squared error. Both coefficient matrices are positive definite. [probes.py](probes.py) solves the equation by symmetric eigendecompositions.

## 4. Experiments

[leduc.py](leduc.py) enumerates the full two-round game using rank observations. There are two copies per rank, ante one, up to two bets or raises per round in increments two then four, one public card between rounds, player one acting first each round. Chance samples without replacement. A pair beats any unpaired rank. At three ranks this is [Leduc hold’em](https://poker.cs.ualberta.ca/publications/schauenberg.msc.pdf) with 288 information sets and value $-0.085606424078$ for player one. We also increase ranks to five and nine. In the transfer variants each terminal and private rank pair receives an independent uniform zero-sum transfer bounded by the smaller contribution, with generator seed 10. The learner observes only the public edge list and realization constraints before the first query.

The public graphs have 139, 229 and 409 edges. Their components are single edges or two-edge stars. We compare to a strong one-sided design specific to this structure. Whenever two right leaves share a left center, the leaves are sibling fold and call actions. Two batches send their combined probability entirely to the first then the second, retaining all other action probabilities. This separates their contributions. Single-neighbor rows use least squares across both batches. The $2R$ one-sided calls meet the dimension lower bound for a row with two unrestricted blocks. This baseline has the same total vector count as $R$ two-sided probes.

We evaluate all strategies against unrestricted best responses in the true game, including when the oracle is noisy. The reported duality gap is $\max_{x'} (x')^T A y - \min_{y'} x^T A y'$, in chips per hand. The evaluation is held outside the learners. Identification methods solve the sequence-form LP of the inferred game via SciPy HiGHS. We extract both plans from one primal-dual solve. Self-play uses simultaneous fictitious play with one uniform initial observation, alternating [CFR+](https://arxiv.org/abs/1407.5042) with linear averaging and [predictive CFR+](https://arxiv.org/abs/2007.14358) with previous local regret prediction and quadratic averaging. Each iteration uses one vector in each direction. The CFR variants can adapt the second call to the first.

### Exact feedback

We give self-play 1,024 iterations. [results.csv](results.csv) also records gaps at $R$, 32 and 256. Neither self-play nor the LP is tuned to the observed outcomes.

| Game | Matrix side | FP | CFR+ | Predictive CFR+ | Paired + LP | One-sided + LP |
|---|---:|---:|---:|---:|---:|---:|
| 3 ranks | 336 | .125 | .000484 | .00148 | 1.39e-15 | 2.30e-15 |
| 5 ranks | 910 | .0793 | .000499 | .000473 | 2.35e-15 | 1.46e-15 |
| 9 ranks | 2,898 | .0606 | .000877 | .000670 | 5.16e-15 | 3.21e-15 |
| 3 + transfers | 336 | .143 | .000963 | .000953 | 2.08e-15 | 2.44e-15 |
| 5 + transfers | 910 | .0841 | .000294 | .000185 | 2.75e-15 | 2.30e-15 |
| 9 + transfers | 2,898 | .0624 | .000498 | .000289 | 1.50e-15 | 2.14e-15 |

Near-zero gaps are at numerical precision. The central cost is the LP. Across three timed runs, median seconds on the standard 3/5/9-rank games were 0.037/0.079/0.946 for paired recovery including the LP, 0.020/0.075/0.941 for one-sided recovery including the LP, and 0.019/0.068/1.004 for an LP given the true matrix directly. Timing excludes common tree construction and evaluation. The small reversal at nine ranks is within timing and LP-path variability. If the payoff matrix is already known, solve directly. The query result is useful when gradients are available but hidden transfers or expensive payoff generation preclude direct access.

### Noisy feedback

The table gives median true-game gap over 20 seeds at independent Gaussian standard deviation $10^{-6}$ per returned coordinate. Random policies use independent Dirichlet(1) probabilities. Coded probes use uniform continuation unless balanced. Leaf elimination without fusion drops redundant observations.

| Observation design | 3 ranks | 5 ranks |
|---|---:|---:|
| Random, paired + fusion | .001088 | .002397 |
| Random, one-sided | .001014 | .000829 |
| Coded, paired leaves only | .000109 | .000223 |
| Coded, paired + fusion | .0000790 | .000154 |
| Balanced, paired + fusion | .0000563 | .000118 |
| Coded, one-sided | **.0000483** | **.0000937** |

Balancing lowers the gap versus unbalanced fusion on 20/20 and 19/20 matched draws. The deterministic one-sided design wins against balancing on 16/20 and 17/20 draws. A known forest gives an identification guarantee. The geometry of feasible policies and the noise model determine which design is useful at finite precision. The experiment covers two noise benchmarks at one scale, with no sampled-trajectory or neural policy results.

## Reproduce

Run from this directory with NumPy and SciPy installed (measured with NumPy 2.3.5 and SciPy 1.17.0).

```sh
python3 cycle.py
python3 benchmark.py
```

The benchmark writes [results.csv](results.csv), including individual runs, per-side call counts, gap, value, relative matrix error and elapsed time. The three repeated exact LP runs measure timing, with deterministic numerical results.
