# Arithmetic of the output

Use the [two-encoder model](README.md). Every term is a product of arbitrary functions on complementary halves of $x_1,\ldots,x_k,y_1,\ldots,y_k$ in cyclic order, and each term may choose a different offset. The target is $f(x,y)=(-1)^{x\cdot y}$. We compare the final sum entrywise modulo $2^q$. Individual factors need not be integers.

## Exact computation with a wrapping accumulator

**Theorem 2.** Write $M_q(k)$ for the least width whose final score agrees with $f$ modulo $2^q$ at every input. For $k\ge2$ and integer $q\ge2$, with absolute implicit constants,

$$
\boxed{\log_2 M_q(k)=\Theta\!\left((q-1)\log_2\!\left(1+\frac{k}{q-1}\right)\right).}
$$

In addition $\sqrt k\le M_2(k)\le\min_{1\le g\le k}(\lceil k/g\rceil+2g-1)$. Modulo two the target is constant.

The theorem compares residue values. The decoder cannot apply an arbitrary nonlinear threshold to a real answer. Exact congruence implies integrality of the score itself.

### Upper bound

Expand

$$
\prod_{i=1}^k(1-2x_i y_i)
\equiv\sum_{S\subseteq [k],\,|S|<q}
(-2)^{|S|}\Big(\prod_{i\in S}x_i\Big)\Big(\prod_{i\in S}y_i\Big)\pmod{2^q}.
$$

This uses a single layout and at most $\sum_{j<q}\binom{k}{j}$ products. For $s=q-1\le k/2$ the sum is at most $(ek/s)^s$, by bounding the partial sum with $(1+s/k)^k(k/s)^s$. Otherwise the trivial $2^k$ suffices.

### A direct modulus-4 circuit

Pad with trailing zeros to $g$ consecutive blocks of length $h=\lceil k/g\rceil$, writing $X_j,Y_j$ for block $j$. Start with $1-2\langle\sum_j X_j,\sum_j Y_j\rangle$. This costs $h+1$ terms across the original two strings. At each block boundary immediately before $j=2,\ldots,g$, add

$$
2\left\langle\sum_{i<j}X_i,Y_j\right\rangle
+2\left\langle\sum_{i<j}Y_i,X_j\right\rangle.
$$

The first summand is a function of the $x$ prefix and $y$ suffix only. The second reads their complement. Each costs one product with a constant partner. This removes every cross-block interaction, leaving $1-2\sum_j\langle X_j,Y_j\rangle$, correct modulo four. Taking $g$ of order $\sqrt k$ proves the upper estimate.

The lower estimate uses the actual offsets present in a score. At most $M$ offsets split the circle of $k$ paired positions into at most $M$ arcs. On an arc of length $l\ge k/M$ no used layout changes orientation, with the antiperiodic convention across the seam. If the arc crosses the seam, exchange $x_i,y_i$ on its wrapped portion. This preserves the target and places the entire arc on a common split up to a global side exchange per term. Set all other inputs to zero. The remaining matrix across the two strings has rank at most $M$.

Restrict $x$ to zero and the $l$ unit vectors and $y$ to those unit vectors. Subtract the zero row from each unit row and divide by $-2$. The result is integral and congruent to $I_l$ modulo two. Its determinant is odd. Thus $M\ge l$, proving $M\ge\sqrt k$ for every $q\ge2$.

### Turning one bit of precision into an address

We now need a stronger bound for growing $q$. Choose integers $2\le r<q$ and $m=\lfloor k/r\rfloor\ge2$. Partition the first $rm$ pairs into $r$ contiguous blocks of length $m$ and fix unused bits to zero. In each block restrict $x$ to zero and the $m$ unit vectors. Restrict $y$ to the $m$ unit vectors.

**Effect on the splits.** A cyclic half-window splits the interior of at most one block. All other blocks already follow a single-switch layout at block scale. At the split block partition the input domain according to which original side sees each unit vector's nonzero coordinate. Assign zero on the $x$ side to one fixed side by convention. On each of the two cases where $x$ and $y$ addresses go to opposite sides, the term is a single product across a block layout. In each same-side case, expand in the $y$ address by fixing its value on that side and multiplying by the address indicator on the other side. The two same-side cases use disjoint sets of $y$ addresses and hence at most $m$ products in total. The conditions on $x$ are local. Either orientation of this one boundary block preserves the single-switch property. Thus every term expands to at most $m+2$ products.

**Effect on the output.** In each block take differences of the $x$ rows against the zero row, then divide by $-2$. This local linear operation preserves all the resulting split ranks. In the target block a unit pair contributes $1-2\delta_{ab}$, so the transformed target is $Y=\prod_{j=1}^r\delta_{a_j b_j}$. The divisible error remains divisible by $2^{q-r}$, hence the transformed score is integral and congruent to $Y$ modulo two.

Use the [OpenAI theorem on modular approximation of shared labels](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex). For this integral congruence, $\mathcal P(Z)\ge\mathcal P(Y)$ exactly. This is [equation (1)](README.md) with $\eta=0$, $r$ pairs, alphabet $m$, and $J=r$. Subtract $\log_2(m+2)$ from its right side for the expansion cost.

For $s=q-1$ take $r=\min(s,\lfloor k/2\rfloor)$. As $r$ tends to infinity the resulting lower bound is at least

$$
(2/\pi-o(1))\,r\log_2 m,
$$

uniformly for $m\ge2$. Indeed $a=O(\log r/r)$ and the expansion costs only $O(\log m)$. This has the asserted order. For $s\le k/2$, $\log m$ is comparable to $\log(1+k/s)$. For $s>k/2$, both expressions in the theorem have order $k$. For bounded $r$, the earlier $\sqrt{k}$ width bound gives the required logarithmic order, including $r=1$.

## Simultaneous rounding and wrapping errors

The exact result above does not assume bounded coefficients. The following extension permits small real errors as well, under a different precision regime.

Take $b\in\mathbb Z_{\ge0}$ and $q\in\mathbb Z$ with $q>k$. Let $A$ have entries in $2^{-b}\mathbb Z$, and allow any integral tensor $J_0$ such that

$$
\|f-A-2^q J_0\|_F\le\epsilon\,2^k .
$$

Apply the unnormalized Walsh matrix on each $y$ coordinate and divide by $2^k$. This sends $f$ to the equality tensor $Y$, sends $A$ to a tensor $Z$ with denominator dividing $2^{b+k}$, and leaves the wrap error divisible by $2^{q-k}$. It preserves the relative Frobenius error. For the **Modular approximation of shared labels** theorem set

$$
\alpha=\log_2(1+3\epsilon),\qquad \beta=\frac{b+k}{b+q},
\qquad \theta=1-\alpha-\beta .
$$

Suppose $\theta>0$. At fixed $\beta$, the entropy penalty increases with $\alpha$. For $\alpha>0$,

$$
\frac{d}{d\alpha}\frac{H_2(\theta,\alpha,\beta)}{\theta}
=-\frac{(1-\beta)\log_2\alpha+\beta\log_2\beta}{\theta^2}\ge0,
$$

where $H_2$ is Shannon entropy in bits. Continuity covers $\alpha=0$. Thus we may use the upper bound $\epsilon$ in place of the attained error. [Equation (1)](README.md) holds for any switch budget, with

$$
\eta=\frac{-\theta\log_2\theta-\alpha\log_2\alpha-\beta\log_2\beta}{\theta},
$$

using $0\log 0=0$. The reason no dimension-dependent term is needed here is that the origin lies on every target wire. Routing the two endpoints through the origin costs exactly their original distance. The geometric excess $\chi$ in the theorem is therefore zero. Replacing the entropy by a generic dimension-dependent error would lose much of this bound.

At 1,024 bits with $b=8,\ q=2048,\ \epsilon=0.02$ the penalty is approximately 3.2034. This gives $\log_2 M\ge480.56$ with one switch. The smaller-modulus bounds of Theorem 2 require exact congruence. The noisy calculation does not extend them to fixed low-bit precision.
