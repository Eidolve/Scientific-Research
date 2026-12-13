# How the shape of a mask changes the cost of matrix multiplication

How many field operations are needed to evaluate a prescribed set of dot products? Even when two masks have **the same degree at every labeled row and column**, their arithmetic exponents can differ by $5/96$. We give the two masks below.

The main result is a weighted lower bound for arbitrary masks. It makes independent rectangular multiplication optimal in the exponent whenever a cover uses tiles of density $n^{-o(1)}$ and touches each vertex $n^{o(1)}$ times. Tiles can overlap and may contain holes. The lower bound allows arbitrary algebraic sharing across tiles.

**Application.** [Exact masked softmax attention](attention.md) inherits the same exponents with width equal to the larger of the query and value widths, even for nested exponential circuits that output only the weighted values.

**Experiment.** [Cache compression on three trained models](cache.md) examines a concrete exception to input independence. Grouping repeated first-layer tokens before selection reduces held-out distribution KL by 32.5% at identical head budgets.

## Model and prior results

Fix a field. A bipartite mask $G=(U,V,E)$ requests

$$
C_{ik}=\sum_{j=1}^d A_{ij} B_{jk},\qquad (i,k)\in E.
$$

Entries of the inputs are independent variables. The mask is known when the division-free arithmetic circuit is designed. Count field additions, subtractions and multiplications and require formal identities, including over finite fields. Write $T(G,d)$ for the coefficient tensor of this bilinear map. Its asymptotic rank $\widetilde R(T)=\lim_{k\to\infty}R(T^{\otimes k})^{1/k}$ satisfies $\widetilde R\le R$. A circuit with $s$ multiplications gives $R\le 2s$ by keeping bidegrees $(0,0),(1,0),(0,1),(1,1)$ and introducing at most two new linear-form products at each multiplication.

We use the exact rectangular exponent from [Vassilevska Williams, Theorem 1](https://people.csail.mit.edu/virgi/rectangularmultopt.pdf), also specified in [OpenAI's formalization](https://github.com/openai/math/blob/main/lean/docs/107.md). It builds on the [square result](https://github.com/openai/math/tree/main/preprints/The-matrix-multiplication-exponent-is-nine-fourths-November-24-2026) and [rectangular upper bounds](https://arxiv.org/abs/2610.30054). For dimensions $n^x,n^y,n^z$, sort the exponents as $u\ge v\ge w\ge0$. Then

$$
\Omega(x,y,z)=u+v+\frac{[(u+v)w-uv]_+^2}{4uvw},
$$

where the last term is zero for $w=0$. Define $K(a,d,c)=\exp\Omega(\log a,\log d,\log c)$ for real sizes at least one. Logs are natural.

[Schönhage](https://doi.org/10.1137/0210032) and [Vrana](https://arxiv.org/abs/2408.15728) study extracting matrix products from partial multiplication tensors. Our question goes in the direction of determining the cost of a specific mask. We retain the shared dimension $d$ separately from the edge count and combine many overlapping subgraphs in one bound.

## Theorem 1. A fractional packing lower bound

Choose any finite family of nonempty tiles $I_t\times J_t$ with side lengths $a_t,c_t$, and densities $\rho_t=|E\cap(I_t\times J_t)|/(a_t c_t)>0$. Choose weights $\lambda_t\ge0$ so that each row and each column belongs to tiles of total weight at most one.

For any supporting vector $(p,q,r)\in[0,1]^3$ satisfying $px+qy+rz\le\Omega(x,y,z)$ for all nonnegative $x,y,z$,

$$
\boxed{\displaystyle
\widetilde R(T(G,d))\ \ge\
\sum_t\lambda_t\,\rho_t^{\max(p,r)} a_t^p d^q c_t^r .}
$$

For example, take $p=r=(1+t)/2$ and $q=1-t^2$ for $0\le t\le1$. By symmetry and convexity, $\Omega(x,y,z)\ge\Omega(s,y,s)$ with $s=(x+z)/2$. The latter equals $\max_{0\le t\le1}[(1+t)s+(1-t^2)y]$. Applied to one tile containing the whole mask, this gives for $m=|E|\ge1$

$$
\widetilde R(T(G,d))\ge K(\sqrt m,d,\sqrt m).
$$

This bound is exact for a square of $m$ edges, even if isolated vertices are added.

### Proof

**Independent rectangles.** For any direct sum of rectangular multiplication tensors,

$$
\widetilde R\left(\bigoplus_i\langle a_i,d_i,c_i\rangle\right)
\ge\sum_i a_i^p d_i^q c_i^r.
$$

Here are details justifying the use of a common supporting vector. By [Strassen's spectral theorem, reviewed in §4](https://doi.org/10.4230/LIPIcs.CCC.2026.36), asymptotic rank is the maximum of normalized, additive, multiplicative, restriction-monotone spectral points. A spectral point on a rectangular product has value $a^P d^Q c^R$, since the three independent indices are pairwise identity tensors. Each identity has value a nondecreasing multiplicative function of its size between one and that size, hence a power with exponent in $[0,1]$ by comparison of large integer powers.

The maximum of $Px+Qy+Rz$ over these points is $\Omega(x,y,z)$. Indeed, for logarithms of integer dimensions this is the rank-to-arithmetic exponent equivalence. One direction follows by bilinearizing circuits on tensor powers. In the other direction, recursively apply a fixed rank decomposition of a large tensor power to blocks. Each linear combination costs at most a fixed constant times the largest child matrix size, which at depth $j$ is bounded by the corresponding power of the base rank by flattening. This costs at most a linear factor in the recursion depth beyond the rank power. Padding intermediate sizes and taking larger base powers gives the equivalence. Approximation by scaled integer logarithms extends it to real shapes by homogeneity and continuity.

Thus $\Omega$ is convex, and a maximizing vector exists for every shape. For the direct sum, put $v_i=(\log a_i,\log d_i,\log c_i)$, $w=(p,q,r)$, and $b_i=\exp(w\cdot v_i)$. Choose one spectral vector $W$ maximizing at $\sum_i b_i v_i$. Then $\sum_i\exp(W\cdot v_i)\ge\sum_i b_i[1+(W-w)\cdot v_i]\ge\sum_i b_i$. This proves the direct sum inequality even if $w$ itself was only known to satisfy the stated inequalities.

**Tiles with holes.** For a single tile of size $a\times c$ with $e>0$ edges, group positive row degrees in dyadic intervals $[D,2D)$. Some group of $A$ rows has $AD\ge e/(2(1+\lfloor\log_2 c\rfloor))$. Color the columns using

$$
C=\max\{1,\lfloor D/(2\log(2ac))\rfloor\}
$$

colors. If $C>1$, independent uniform colors give failure probability at most $AC\exp(-D/C)<1$ that any selected row misses any color. For $C=1$ the conclusion is immediate. Identify all input column vectors of one color and retain one output per row and color. This restricts the tile to $\langle A,d,C\rangle$ with $AC\ge e/L$, where $L=8(1+\lfloor\log_2 c\rfloor)\log(2ac)$. Therefore

$$
A^p C^r\ge a^p c^r(e/(acL))^{\max(p,r)}.
$$

For vertex-disjoint tiles, discard all other outputs and apply these substitutions independently. Apply the direct sum inequality. The logarithmic loss disappears by using the same argument on the $k$-th tensor power, whose mask has edges exactly when all coordinates are edges. The product tiles are still vertex-disjoint, their densities multiply, and the largest $L$ is $O((k+1)^2)$ for a fixed family. Taking $k$-th roots proves the unweighted inequality for disjoint tiles. This argument also bounds a disjoint tile using its number of edges and any *larger* ambient side lengths $a,c$, since $e^{\max(p,r)} a^{p-\max(p,r)} c^{r-\max(p,r)}$ decreases weakly with either side length.

**Overlap.** Give each positive-weight tile an independent exponential clock of rate $\lambda_t$. Assign each covered vertex to its earliest incident tile. A particular edge in tile $t$ keeps both endpoints there with probability at least $\lambda_t/2$, since the total rate of tiles incident to either endpoint is at most two. Let $f_t$ be the retained fraction of that tile's edges. Apply the disjoint bound using the original ambient sides and density $f_t\rho_t$, omitting empty tiles. Since $f_t^{\max(p,r)}\ge f_t$ for $f_t>0$, expectation proves the claimed bound with a factor $1/2$. On tensor powers use all product tiles with product weights, which still obey the vertex constraints. The sum becomes its $k$-th power while the factor stays $1/2$. Taking roots removes it. $\square$

## Theorem 2. When independent tiles attain the exact exponent

Let all dimensions be polynomial in $n$. Suppose tiles cover $E$ and have nonnegative weights $w_t$ with total weight at least one on every requested edge. Define

$$
S=\sum_t w_t K(a_t,d,c_t).
$$

If the maximum vertex load $\Delta=\max_v\sum_{t\ni v}w_t$ and inverse minimum tile density $1/\rho_*$ are $n^{o(1)}$, then the minimum circuit size is $S n^{o(1)}$ for nonempty masks.

**Lower bound.** Group tiles by dyadic side lengths into $O(\log^2(2n))$ bins. In the heaviest bin by contribution to $S$, choose a supporting vector attaining $\Omega$ at the logs of the bin's lower endpoints and the actual inner width. Its monomial loses at most a factor four anywhere in the bin, since every slope lies in $[0,1]$. Use $\lambda_t=w_t/\Delta$ in Theorem 1. This yields $\widetilde R\ge \rho_* S/(4\Delta\cdot\text{number of bins})$.

**Upper bound.** Sample each tile independently with probability $\min(1,3w_t\log(2m))$. A union bound over $m$ edges and Markov's inequality give a cover with sum of costs at most $6S\log(2m)$. Compute each full product and select one copy of each requested output. The exponent upper bound is uniform over polynomial sizes by rounding the three base-$n$ logarithms up on a fixed mesh of spacing $\epsilon$, using finitely many algorithms, then taking $\epsilon$ arbitrarily small. This proves the claim. Ordinary unweighted covers need no sampling.

For example, an arbitrary interval per row decomposes into at most two dyadic intervals per scale. Group equal intervals into tiles. Each row belongs to $O(\log n)$ tiles and each column to at most one per scale. The same argument works for axis-aligned boxes on a fixed-dimensional grid using products of dyadic intervals. By cyclically permuting tensor factors the rank bound also applies to a sparse input times a dense matrix. In that orientation tile contributions must be added, so the same upper bound follows directly for edge **partitions**.

## Sharp dependence on the number of entries

Take $n$ active rows and columns, $d=n^{h+o(1)}$ with $h\ge0$, and $m=n^{1+b+o(1)}$ with $0\le b\le1$. Set $s=(1+b)/2$.

| Extremum of the arithmetic exponent | Value | Attaining mask |
|---|---|---|
| Minimum over all masks | $\max\{1+h,\Omega(s,h,s)\}$ | One square of side $n^s$ plus a matching on unused vertices |
| Maximum over masks satisfying Theorem 2 | $1-b+\Omega(b,h,b)$ | $n^{1-b}$ disjoint squares of side $n^b$ |

The minimum follows from Theorem 1 on the whole mask and the two input flattenings of rank $nd$. The indicated construction meets both bounds up to subpolynomial factors. Round block sizes to integers and use a final partial block if necessary.

For the maximum, consider a dyadic bin with total weight $n^{k+o(1)}$ and side exponents $x\ge y$. Vertex load and edge density give $k+x\le1$ and $k+x+y\le1+b$ in the limit. Its cost exponent satisfies

$$
k+\Omega(x,h,y)\le 1+\min(0,b-y)+\Omega(y,h,y)-y.
$$

Here we used the slope bound of one. The right side is maximized at $y=b$ because $\Omega(y,h,y)$ has slope between one and two in $y$. This applies along any convergent subsequence of the heaviest bin. Disjoint equal squares attain the bound by Theorem 2. Sliding windows of width $n^b$ attain it too. They contain disjoint full squares of comparable width and are covered by full or neighboring blocks of that width, so the direct upper bound and the disjoint lower bound coincide.

At $h=1$ the two expressions become $\max(2,1+s+s^2/4)$ and $2+b^2/4$. Their gap peaks at $b=4\sqrt{2}-5$, where it is about $0.107864$. Whether arbitrary masks can exceed the stated maximum remains open here.

### Same degrees, different exponents

Let $n=L^4$ and $d=n$. Each side has $L^3$ vertices of degree $L^3$ and $L^4$ vertices of degree $L^2$, labeled in this order. Both masks have $2L^6$ edges.

| Wiring | Vertex-disjoint rectangles | Exponent |
|---|---|---|
| Like degrees | One $L^3\times L^3$ and $L^2$ copies of $L^2\times L^2$ | $\max(121/64,1/2+25/16)=33/16$ |
| Unlike degrees | $L$ copies of $L^2\times L^3$ and $L$ transposed copies | $1/4+169/96=193/96$ |

Thus even the two labeled degree sequences together miss a factor $n^{5/96+o(1)}$. The normalized dimension $n+L^3$ has the same exponent as $n$.

Run `python3 masks.py` to construct both masks, compare every labeled degree, compute the exponents with rational arithmetic, and enumerate all clock orders on an overlapping cover and reproduce a rectangular restriction with holes. These are arithmetic exponents. They do not predict finite GPU timings.
