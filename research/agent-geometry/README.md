# When do distributed predictions require a shared random seed?

Suppose each agent must return predictions on its own data, as if one ensemble member had been drawn for the whole batch. Every agent can reproduce its marginal distribution locally. Reproducing the **joint** distribution has a communication cost that depends on which differences between models the local predictions reveal.

This note derives that cost in two regimes. If every shard identifies the random draw, we obtain a sharp law for how fast agreement fails below the required communication budget. When individual predictions conceal the draw, we give an exact compression algorithm on trees satisfying a recoverability condition. In five splits of the digits dataset this algorithm reduces online communication by **32.17–32.90%** for 1,024 prediction agents, preserving every joint outcome.

## 1. Three prices for the same shared index

Let the agents occupy an even $L\times L$ unit grid. All agents must receive the same random bit. The following three quantities have different operational meanings.

| Quantity per bit | General grid | $4\times4$ grid, seven bits |
|---|---:|---:|
| Euclidean spectral price of the shared label | $2(L-1)$ | 42 |
| Minimum asymptotic length in graph-tensor restrictions on these sites | $L^2/2$ | 56 |
| Minimum classical communication in bit-distance units | $L^2-1$ | 105 |

The first row is [OpenAI's Euclidean prices theorem](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/build/intro.tex). The tensor $\Delta_S(q)=\sum_j\bigotimes_{i\in S}e_j$ costs $W(S)\log_2 q$, with $W$ half the hull perimeter in the plane. Adding interior recipients does not change this functional.

For the second row we allow independent binary edge tensors and arbitrary local linear maps over the complex numbers, in the asymptotic rate sense. [Vrana and Christandl](https://arxiv.org/abs/1603.03964) show that the shared-label extraction rate from a graph tensor equals its minimum cut. Each singleton cut therefore requires at least one wire per output bit. Each wire contributes to two singleton cuts and costs at least one. Conversely, place a cycle through all vertices with density half a wire per output bit on each edge. A unit-edge Hamiltonian cycle exists: go across the first row, snake through the remaining rows excluding the first column, then return up the first column. The minimum cut meets the bound. The 56 in the table is an asymptotic cost scaled by seven.

For the third row we allow classical agents independent private random tapes and arbitrary local computation. They communicate on a fixed schedule of noiseless directed bit transmissions between pairs. An undirected edge capacity counts both directions together. The protocol designer chooses directions and order, but cannot encode information for free by varying the schedule. No free broadcast, external relay or random seed shared before the protocol is available. A transmitted bit costs the distance between its endpoints. Section 4 proves the classical minimum is the minimum spanning tree (MST) length per bit.

**The precise transfer.** Any such exact classical protocol gives a graph-tensor restriction. For every fixed transcript, the local tensor entry is the probability over a site's private tape that the site sends all indicated outgoing bits and produces its specified output, given its incoming transcript. Multiplying and summing over internal bit labels gives the joint law by independence and causality. A nonzero scalar factor on the diagonal tensor is immaterial. Thus spectral monotonicity gives a necessary inequality for exact simulation. General local linear maps need not be implementable by this classical protocol. We use a separate probabilistic proof for approximation.

## 2. A sharp communication law below consensus

Fix any finite undirected graph with $n$ agents, integral bit capacities $c_e$, and a target uniform $m$-bit string common to all agents. For a partition $\pi$ into $k$ nonempty parts, let $c(\pi)$ be the capacity crossing between parts. Include the one-part partition. Define

$$
D(h)=\max_\pi\{(k-1)h-c(\pi)\},\qquad
T(m)=\max_\pi\frac{(k-1)m-c(\pi)}{k}.
$$

Let $p_z$ be the probability that every output equals $z$. We distinguish two objectives.

* **Unbiased agreement.** Maximize the probability of agreement subject to the agreed label being uniform conditional on agreement. The exact optimum is $2^{-D(m)}$. The construction also gives every agent a uniform marginal.
* **Distributional overlap.** Maximize $\alpha=\sum_z\min(p_z,2^{-m})$, equivalently one minus total variation from the ideal joint law. The optimum obeys
  $2^{-\lceil T(m)\rceil}\le\alpha^*\le 2^{-T(m)}$. The exponent is exact when $T(m)$ is integral and in the limit when $m$ and the capacities scale together.

Uniform marginals alone do not force an unbiased agreed label. For example, choose a uniform label among four, then let a second agent deterministically swap labels 1 and 2 and leave the others fixed. Both marginals are uniform, but agreements use only labels 3 and 4. Neither objective assumes that agents can detect agreement locally. A protocol producing a constant shared string has perfect agreement but overlap only $2^{-m}$.

[Venkatesan and Anantharam](https://people.eecs.berkeley.edu/~ananth/1999-2001/Venkatesan/NetworkCR.pdf) established network common randomness capacity and a strong converse for discrete memoryless channels. We focus on fixed noiseless bit budgets. The contributions developed here are the two distinct finite-budget exponents, their method-of-types extension and the prediction protocols. We make no claim of priority over all distributed simulation literature.

### Converse by conditioning

Consider any event $A$ of probability $2^{-t}$ on which every party outputs the same $Z$. The event can use an auxiliary acceptance coin just for the analysis. Contract each partition part to one party. Under the conditional law given $A$, the total correlation of the private tapes of these $k$ parties is at most $t$. Indeed, the relative entropy of the conditioned tapes against their original product law is at most $t$ by data processing. It equals total correlation plus the individual marginal divergences.

Total correlation is the sum of individual entropies minus joint entropy, or equivalently divergence from the product of marginals. Retain the whole local view at each party. Appending a bit to the receiving view increases total correlation by at most one, because the bit is already determined by the sending view. Intra-part messages cost nothing in this inequality. Local output maps can only decrease total correlation. The final shared output has total correlation $(k-1)H(Z\mid A)$, hence

$$
(k-1)H(Z\mid A)\le c(\pi)+t. \tag{1}
$$

One can take the tapes to be finite random choices of deterministic response tables, since the alphabets and schedule are finite.

For unbiased agreement take $A$ to be agreement, with conditional entropy $m$. For overlap retain a fraction $\min(1,2^{-m}/p_z)$ of the agreements on each $z$ of positive mass. Then $2^{-t}=\alpha$. The conditional maximum atom is at most $2^{-m+t}$, so the entropy is at least $m-t$. Substitution in (1) gives the two converses.

### Attainment by forests

Replace each edge by $c_e$ labelled copies. For $h$ independent bit positions, choose $h$ edge-disjoint forests on the multigraph, retaining isolated vertices. At each bit position, each component independently generates a fair coin at a root and sends it along its tree. A layer with $b$ components agrees with probability $2^{-(b-1)}$. Conditional on all agreements the common string is uniform.

The [matroid union rank formula, Theorem 4](https://math.mit.edu/~goemans/18438F09/lec12.pdf) applied to $h$ graphic matroids gives the maximum number of used edges as

$$
\min_{F\subseteq E}\{|E\setminus F|+h(n-\#\mathrm{components}(F))\}
=\min_{\pi}\{c(\pi)+h(n-k)\}.
$$

The first side uses the multigraph. For any $F$ the component partition gives a lower bound on its expression. Conversely include all edges within each partition part. The component count is at least $k$, proving the reverse inequality. Thus the minimum sum of component deficits $b-1$ is exactly $D(h)$. This also gives a constructive algorithm by [shortest augmenting paths](https://math.mit.edu/~goemans/18438F09/lec13.pdf).

For unbiased agreement use $h=m$. For overlap, inject the $2^h$ possible strings into the target alphabet. The overlap is $2^{-\max(D(h),m-h)}$. Set $h=m-\lceil T(m)\rceil$, giving $D(h)\le m-h$. Reducing the active alphabet can increase overlap while introducing selection bias.

[agreement.py](agreement.py) implements both the forest construction and independent enumeration of partition bounds for small graphs. For three pairs of agents with seven bits within each pair and one bit between consecutive pairs, a seven-bit target has $D(7)=12$ and $T(7)=4$. At three active bits the optimal overlap is $1/16$. Unbiased agreement has optimum $1/4096$.

## 3. Nonuniform shared policies

For a fixed finite probability law $P$ of full support, suppose we want all agents to output the same sequence of $N$ independent draws from $P$. Edge $e$ carries $\lfloor N c_e\rfloor$ bits. For any distribution $Q$ on this alphabet put

$$
L(Q)=-\sum_x Q(x)\log_2 P(x)=H(Q)+D_{\rm KL}(Q\Vert P).
$$

Use $T$ with the real per-draw capacities $c_e$. Then the exact overlap exponent is

$$
\lim_{N\to\infty}-\frac1N\log_2\alpha_N^*
=\min_Q\max\{D_{\rm KL}(Q\Vert P),T(L(Q))\}. \tag{2}
$$

**Proof.** In a type class $Q$ every target sequence has mass $2^{-NL(Q)}$. Retained overlap in that type is bounded by its total target probability, at most $2^{-ND_{\rm KL}(Q\Vert P)}$. Apply (1) to the retained overlap of this type alone, replacing $m$ by $NL(Q)$. This gives the other exponent. There are polynomially many types.

Conversely choose types approaching a minimizer and write $E_Q$ for the maximum on the right. Use $h=N(L(Q)-E_Q)-O(\log N)$ active bits rounded down, truncated at zero. The type contains at least $2^{NH(Q)}/(N+1)^{|\mathrm{supp}(P)|}$ strings by the multinomial type bound. Taking the logarithmic correction large enough allows an injection. The forest deficit for $h$ is at most $N E_Q+O(1)$, by the definition of $T$. The selected target mass is $2^{h-NL(Q)}$, giving the matching exponent. Continuity completes the proof.

For computation, it suffices to consider $Q_\beta(x)\propto P(x)^\beta$, $1\le\beta\le\infty$. A larger cross entropy than $H(P)$ cannot improve on $P$. For each smaller attainable cross entropy the tilted law maximizes entropy by nonnegativity of divergence to that tilt, so it minimizes divergence to $P$ at fixed $L$. Along the path, divergence increases and $T(L)$ decreases weakly. Use bisection up to their intersection, or the limiting uniform distribution over the most likely labels. On the three-pair graph with rates one within pairs and one quarter between pairs, [agreement.py](agreement.py) gives exponents 0.5 for $(.5,.5)$ and 0.029841 for $(.9,.1)$, and zero for $(.99,.01)$.

## 4. Optimal cost on physical sites

Now allow the protocol to allocate the bit capacities over a connected network of nonnegative edge lengths. For integer $0\le t\le m$, the minimum cost achieving **overlap at least $2^{-t}$** is the total length of $m-t$ copies of an MST after deleting the $t$ longest edge copies from their union, or all if fewer. For **unbiased agreement at least $2^{-t}$**, use $m$ copies instead, again deleting the $t$ longest. The latter rule holds for any nonnegative integer $t$.

Indeed for each threshold $s$ take the partition into the $k(s)$ components of edges of length at most $s$. By (1), bits traveling farther than $s$ number at least

$$
\big((k(s)-1)h-t\big)_+,\qquad h=m-t\text{ or }m.
$$

Integrate over $s$. Kruskal's algorithm puts exactly $k(s)-1$ longer edges in an MST. Removing the longest copies thus attains the integrated lower bound at every threshold. Use the surviving forests as in Section 2. Perfect unbiased agreement costs $m$ MST lengths.

For an even grid with $n=L^2$ vertices and budget $mn/2$ equal to the asymptotic tensor cost, the exact **asymptotic** overlap exponent per bit is $1/2-1/n$. Unbiased agreement has exponent $n/2-1$. The singleton partition gives the lower bounds and the forest construction gives equality after scaling by a common denominator. Thus even the optimal tensor restriction budget can yield exponentially poor classical coordination.

## 5. Compressing observable predictions

The distinction between coherent and independent model samples matters in [joint predictive decision making](https://arxiv.org/abs/2107.09224) and [bootstrap exploration](https://arxiv.org/abs/1507.00300). Here we measure the communication needed to implement a given joint law. We do not evaluate regret or improve predictive accuracy.

Fix the input batches and trained models. For a random model $W$ the target outputs are $Y_i=f_i(W)$. When each $f_i$ is injective on the model support, local decoding recovers the common model. Thus the distributional overlap optimum equals that for the model label, by data processing in both directions. For unbiased agreement, require a uniform model conditional on the output vector being valid, meaning it equals one of the joint model predictions. For the converse apply (1) on this event directly.

**Exact tree protocol for non-injective outputs.** Suppose the communication graph is a tree and, for every edge cut, at least one side's output tuple determines the entire realized tuple. Then orient the tree from a root such that the upstream side of every edge determines the whole tuple. For a downstream component $B$ with $d_B$ different output tuples of positive probability, the minimum fixed bit budget on its incoming edge is

$$
\left\lceil\log_2 d_B\right\rceil.
$$

All these edge minima can be attained simultaneously. With $N$ independent repetitions and vanishing total variation, the limiting per-draw budget on that edge is $H(Y_B)$.

**Proof.** For each cut with only one determining side, the root must be in that side. Any two required sides intersect. Otherwise the complement of one would contain the other determining side. These connected subtrees of a tree have a common vertex: root the tree temporarily anywhere, and choose the deepest among their nearest-to-root vertices. The path to an intersection with each other subtree contains that chosen vertex inside the other subtree. When there are no requirements any root works.

The root samples the full outcome and transmits only the class index of each child's downstream tuple. That index determines the local output and child indices recursively. For the converse flatten the output law across the edge. Because the complement determines $Y_B$, its different downstream values have disjoint nonempty supports on the other side, so matrix rank is $d_B$. A protocol sending $b$ bits across that edge gives at most $2^b$ rank-one summands by factoring private-tape probabilities for each fixed crossing transcript. This proves exact optimality even with interaction.

For repetitions the mutual information across the cut under the target is $NH(Y_B)$. Under vanishing total variation it changes by $o(N)$ by entropy continuity on finite alphabets. Each crossing bit increases mutual information by at most one. Conversely encode typical downstream tuples at rate $H(Y_B)+\varepsilon$ and use a default code for exceptions. The union of atypical events has vanishing probability on a fixed tree.

### Experiment on disjoint image shards

[predict.py](predict.py) trains a 128-tree bootstrap random forest for each of five stratified splits of [scikit-learn's handwritten digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), with 773 training and 1,024 held-out images. The draw is a uniformly chosen **individual tree**. The average tree accuracy was 71.84% and the forest classifier averaged 96.54%. The latter is a separate deterministic prediction rule.

For disjoint groups of 64 held-out images, all 80 local prediction tables across five splits distinguished all 128 trees. Putting the 16 agents per split on a $4\times4$ grid therefore realizes the seven-bit example in Section 1 using observable predictions alone. With 57 bit-distance units the best overlap is $1/8$, while the highest probability of a valid outcome with unbiased conditional model identity is $2^{-48}$. With no communication and independent model draws all 16 agents retain exact local marginals but agree with probability $2^{-105}$.

For the finer task give one image to each of 1,024 agents connected as a complete binary heap with unit edge lengths. Each of the root's two child subtrees distinguished all members in every split. Thus each edge's upstream complement identifies the draw. The tables in the protocol were constructed bottom up from the digit and the two child class indices. Top-down decoding reproduced all $5\times128\times1024=655{,}360$ predictions.

| Split | Send member ID on every edge | Exact optimum | Vanishing-error block rate | Decoder table payload |
|---:|---:|---:|---:|---:|
| 0 | 7,161 | 4,847 | 3,322.38 | 587,959 |
| 1 | 7,161 | 4,840 | 3,286.54 | 581,378 |
| 2 | 7,161 | 4,805 | 3,276.36 | 575,895 |
| 3 | 7,161 | 4,857 | 3,307.52 | 584,042 |
| 4 | 7,161 | 4,841 | 3,309.06 | 585,840 |

All figures are bits, with the first three columns per draw. Tables are fixed for these models, assignments and inputs. Payload counts four bits per digit and the required fixed-width child indices per table row, excluding headers. Online cost excludes setup, computation, data movement to prepare tables, and model distribution for the member-ID baseline. If queries change on every draw, the setup cost may dominate. A shared random seed supplied out of band also changes the problem.

**What survives setup?** Suppose the root already knows the prediction matrix and ships each decoder once along the tree. Charging each payload bit for every hop gives 3,589,828–3,677,782 bit-hops. For comparison, a literal table of 128 four-bit digits per site indexed by member ID needs 4,200,448 bit-hops. The compressed protocol stores more total bits but places larger tables near the root. This comparison assumes fixed-width table entries for both protocols and does not establish optimal setup. If the member-ID decoder is already installed for free, recovering the entire setup cost from online savings takes 1,524–1,590 draws, depending on split. Repeated fixed-input sampling matters in this regime.

## Reproduce

Run from this directory. The network examples use the Python standard library. The prediction measurements used NumPy 2.3.5 and scikit-learn 1.8.0.

```sh
python3 agreement.py
python3 predict.py
```

[predictions.csv](predictions.csv) includes every split, the number of identifying shards for seven shard sizes, the edge costs and an additional comparison with forwarding four-bit digits individually from the root. The data and code are local to the experiment. The asymptotic and finite communication claims follow from the proofs.
