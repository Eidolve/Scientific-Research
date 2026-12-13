# Parity prediction with two encoders and a choice of input splits

Given two uniform independent bit strings $x,y$ of length $k$, predict

$$
f(x,y)=(-1)^{\sum_{i=1}^k x_i y_i}.
$$

One way to build a score is to put the $2k$ tokens on a ring in the order $x_1,\ldots,x_k,y_1,\ldots,y_k$. Encode a window of $k$ consecutive tokens, separately encode its complement, and take a dot product. Sum over any number of windows at **arbitrary offsets**. How much does shifting the windows buy? What changes if the final accumulator wraps?

At $k=1024$, the following bounds hold for the sum of the dot-product dimensions.

| Available input splits | Required output | Bound on total width |
|---|---|---:|
| All cyclic half-windows | Real score with cosine at least 0.8 | $>2^{499}$ |
| All cyclic half-windows | Integer score agreeing modulo 4 | $32\le M\le90$ |
| All cyclic half-windows | Integer score agreeing modulo $2^{64}$ | $>2^{97}$ |
| All cyclic half-windows | Step $2^{-8}$, modulo $2^{2048}$, RMS error at most 0.02 | $>2^{480}$ |
| Independent orientation of 16 aligned blocks | Exact real score | $<2^{351}$ |

These are bounds on representations. The large-width rows are evaluated analytically without constructing tensors of those sizes. The modulus-4 construction is explicit and short. The large modulus illustrates a mathematical regime. The widths do not measure total computation or coefficient magnitude.

Three results explain the table.

- Allowing $B$ switches of input assignment gives a log-width of order $k/\sqrt B$ over a growing range of $B$. We derive a sine-window inequality for the lower bound and use integer crossing identities for the upper bound.
- With one switch, the exact modulo-$2^q$ log-width is of order $(q-1)\log_2(1+k/(q-1))$ for every $q\ge2$. The proof uses a restriction to one-hot addresses. Modulo 4 the width itself is of order $\sqrt k$. See [Arithmetic of the output](modular.md).
- Even though every ordinary flattening can be handled by some window at rank cost at most two in the usual rank comparison, mixing all the windows requires exponential width for any fixed positive real correlation.

## Model and result

Each scalar product term has form $g(z_\sigma)h(z_{-\sigma})$, where $\sigma\in\{-1,1\}^k$ and $z_\sigma$ picks $x_i$ if $\sigma_i=1$ and $y_i$ otherwise. The factors are arbitrary real functions. A score $A$ sums $M$ such products, with any coefficients absorbed into the factors. An encoder can implement any local computation, including gates depending on its own inputs. Neither side gets a function of all the inputs before the product.

Extend $\sigma$ by $\sigma_{i+k}=-\sigma_i$. Count switches by

$$
b(\sigma)=\#\{1\le i\le k:\sigma_i\ne\sigma_{i+1}\}.
$$

This is odd. With at most one switch we recover exactly the cyclic half-windows. More generally allow $b(\sigma)\le B$, $1\le B\le k$. Up to exchanging sides there are $J=\sum_{j\le B,\ j\ {\rm odd}}\binom{k}{j}$ possible splits, since the switch positions determine the signs up to a global flip.

**Theorem 1.** Let $M(k,B,\gamma)$ be the least width giving absolute cosine at least $\gamma>0$ with $f$, using the uniform distribution. For fixed $0<\gamma\le1$ and $B^2(\log k)^{3/2}=o(k)$,

$$
\left(\frac{2}{\pi}-o(1)\right)\frac{k}{\sqrt B}
\ \le\ \log_2 M(k,B,\gamma)
\ \le\ (\sqrt2+o(1))\frac{k}{\sqrt B}.
$$

For $B$ a power of two the upper constant improves to $1$. The upper bounds compute $f$ exactly. The lower bounds also hold when each encoder sees real vectors in place of bits and the target is a product of inner products, as specified below.

For a score taking values in $\{-1,1\}$, accuracy at least 90% implies cosine at least 0.8. A relative RMS error at most $\epsilon<1$ implies cosine at least $\sqrt{1-\epsilon^2}$ by projection onto the score line. Accuracy of the sign of an unbounded real score alone gives neither guarantee.

### What a single flattening misses

Consider any partition of the $2k$ tokens, with $s$ of them on one side. If $a$ matched pairs are split, the target matrix has rank $2^a$ by the Walsh identity. For a given window let $l,r$ count the $s$ tokens in the window and its complement. One product term in that layout can attain rank

$$
2^{\min(l,k-l)+\min(r,k-r)}
$$

by choosing independent full-rank matrices. Sliding the window to its complement changes $l-r$ to its negative in increments of at most two. Hence some offset has $|l-r|\le1$. The exponent there is at least $\min(s,2k-s)-1\ge a-1$. Comparing the target rank with the largest possible term rank in this flattening therefore gives a ratio at most two. Even using all these ordinary rank inequalities at once, assigning two units of capacity to each of the $k$ offsets satisfies every inequality.

## A finite bound for an arbitrary collection of splits

All logs below are binary. First consider the equality tensor $Y=\prod_{i=1}^k\delta_{x_i y_i}$ for alphabet size $d\ge2$. For parity, apply the orthogonal matrix $H/\sqrt2$ to each $y$ leg, where $H_{uv}=(-1)^{uv}$. This takes $f$ to $2^{k/2}Y$ for $d=2$, preserving angles and each split's matrix rank. The inverse operation also preserves these ranks.

For the vector-input variant, take the $2k$ inputs to be independent centered isotropic random vectors of dimension $d$, and require square-integrable factors. Orthogonally project the score onto the products of one coordinate per input. The target $\prod_i\langle x_i,y_i\rangle$ already lies there, with coefficient tensor $Y$. Each local product projects to rank at most one on its split, by independence. Projection retains the inner product with the target and cannot increase the score norm.

Choose unit vectors $u_i$ in a real Euclidean space. Put $x_i$ at $u_i$ and $y_i$ at $-u_i$. Define

$$
R=\min_{\sigma\ {\rm allowed}}\left\|\sum_i \sigma_i u_i\right\|,\quad
W=\sqrt{2\pi}\,\mathbb E\max_i|\langle G,u_i\rangle|,\qquad G\sim N(0,I).
$$

We use the **Euclidean flats for modular comparison**, **Flat diagonal law** and **Correlation with shared labels** theorems of [OpenAI, Arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex). In the paper's notation, $\mathcal P(Y)=2k\log d$. A score tensor $Z$ with cosine $\gamma$ satisfies

$$
2k\log d\ \le\ \mathcal P(Z)+W\eta,\qquad \eta=\log(\gamma^{-2}).
$$

Coincident terminals may be grouped, or separated by arbitrarily small perturbations and the numerical bounds passed to the limit. The [two-error variant](modular.md) changes only $\eta$.

Group terms by split, giving at most $J$ summands. A summand of rank $m_\sigma$ uses two hubs at $\pm t v$ for $t>0$, with $v$ the unit direction of $\sum_i\sigma_i u_i$ (arbitrary if zero). Each leg sends its alphabet to the corresponding hub, and the two hubs share one index of size $m_\sigma$. This represents every matrix of that rank on the split by contracting its two factors. The wire cost is at most

$$
\begin{aligned}
2\log d\sum_i\|\sigma_i u_i-tv\|+2t\log m_\sigma
&\le 2k\log d\sqrt{1-2tR/k+t^2}+2t\log M .
\end{aligned}
$$

The inequality is Cauchy–Schwarz. Contraction leaves trivial factors at the hubs, removable before summing. Direct sum followed by local addition costs at most $W\log J$ above the maximum, uniformly over the spectral functionals. This step combines summands of *different* layouts.

Set $\rho=R/k$ and $a=W(\log J+\eta)/(2k\log d)$. For $0\le a<1$,

$$
\boxed{\log M\ \ge\
k\log d\left[(1-a)\rho-\sqrt{(1-\rho^2)a(2-a)}\right].} \tag{1}
$$

Indeed, dividing by $2t$ gives the supremum over $z=1/t>0$ of $(1-a)z-\sqrt{(z-\rho)^2+1-\rho^2}$ times $k\log d$. Differentiating gives (1), with endpoints by limits. A negative bound can be replaced by zero. This argument also works using any smaller $R$ and larger $W$ for which $a<1$.

## The sine-window inequality

Take $h=\lfloor k/B\rfloor$. Extend the standard basis by $e_{i+k}=-e_i$ and set

$$
z_j=\frac{\sin(\pi(j+1/2)/h)}
{\sqrt{\sum_{l=0}^{h-1}\sin^2(\pi(l+1/2)/h)}},\quad
u_i=\sum_{j=0}^{h-1}z_j e_{i+j}.
$$

Each $u_i$ has unit length. For a shift of $s$ positions, at most $Bs$ starting points see a switch along their path, counting multiplicity. Therefore $\sum_{i=1}^k\sigma_i\sigma_{i+s}\ge k-2Bs$. Expanding the norm and using $z_j\ge0$ gives

$$
\left\|\sum_i\sigma_i u_i\right\|^2
\ge \sum_{a,b}z_a z_b(k-2B|a-b|)
\ge B\,z^\top K z,\quad K_{ab}=h-2|a-b|.
$$

The matrix $K$ has eigenvector $z$ with eigenvalue $\csc^2(\pi/(2h))$. To see this, take the $h$-by-$h$ sign matrix $D$ with $D_{ij}=1$ for $j\ge i$ and $-1$ otherwise, indices starting at zero. Then $K=D^\top D$. On the orthogonal Fourier basis $v_j=\omega^j$, $\omega^h=-1$, geometric summation gives $Dv=2v/(1-\omega)$. The real sine vector comes from the lowest-frequency conjugate pair. Consequently

$$
R\ \ge\ \sqrt B\csc\!\left(\frac{\pi}{2\lfloor k/B\rfloor}\right).
$$

For $B=1$ this is **optimal among unit-vector placements in the displayed bound**. The possible sign rows are exactly $D$ up to row signs, now of order $k$. For any matrix $U$ whose rows are the $u_i$, the smallest squared row norm of $DU$ is at most $\|DU\|_F^2/k\le\|D\|_{\rm op}^2$. The sine construction attains it. The $2k$ terminals form a regular polygon for $k\ge2$, so $W=2k\sin(\pi/(2k))$ by the planar half-perimeter law.

For general $B$, a Gaussian exponential-moment bound gives $W\le2\sqrt{\pi\ln(2k)}$. Also $\log J=O(B\log k)$. Under the growth hypothesis in Theorem 1, $a=o(1/B)$ for fixed cosine, proving the lower estimate by (1).

## Upper construction and comparison with prior work

Choose the largest power of two $D\le B$ and split the $k$ bits into $D$ consecutive groups of length $\lceil k/D\rceil$, padding the last positions with zeros as needed. Each group can be oriented independently. Every such sign sequence has at most $D$ switches including the endpoint. Grouped equality now has $D$ labels of size $n=2^{\lceil k/D\rceil}$.

[Pokutta, Exact-energy crossing decompositions and balanced fusion, Theorem 2 and (9)](https://lemmata.iol.berlin/energy-shell-crossings) gives integer factors with total width at most

$$
2^{D-1}\,2^{\sqrt D[\log n+O(\log\log n+1)]}.
$$

It builds on [Khoruzhii's finite fermionic crossing](https://lemmata.iol.berlin/crossing-decomposition). Apply the unnormalized Walsh matrix to each grouped $y$ leg to obtain parity, keeping integrality. Restrict to the original coordinates. The log-width is at most $k/\sqrt D+O(D+\sqrt D\log k)$, proving the upper half of Theorem 1.

[Earlier work on neural pooling](https://arxiv.org/abs/1605.06743) uses separation ranks for fixed partitions. [Sra's multiquadratic bounds](https://hexagonmath.org/2611.01066v1) give the spoke-and-hub approach for unrestricted transversal cuts. [Liu's interval argument](https://hexagonmath.org/2611.00994v2) uses polygonal geometry for noncommutative circuits. Here the variable is the number of input-assignment switches across a mixture. The sine bound interpolates between one window and more flexible splits, and the arithmetic argument below identifies what survives output wrapping.

## Computation

Run `python widths.py` with Python 3. The code enumerates the modulus-4 circuit on all 16,384 pairs of 7-bit inputs and checks the sine estimate on all signs through length ten. It then evaluates the finite bounds. For the exact 16-block upper bound at 1,024 bits, the four shell levels are 803, 1816, 3970 and 8473. The program counts distinct odd-part partitions with integer arithmetic and uses only the final logarithm for display. The normalized Gaussian width at one switch and the entropy bounds are evaluated in floating point.

The bounds concern this specified encoder interface. Allowing each local function to read both entries of every matched pair would let it compute the target directly. The cost of evaluating the local factors in the integer upper construction is a separate question.
