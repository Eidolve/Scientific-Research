# The exact two-cut rate region

All logarithms and entropies are in bits. Consider finitely many pairs of distinct input variables, with no variable in two pairs. Their joint input law is a product over **individual variables**. Each variable takes values in a fixed finite set, restricted to positive-probability symbols. For each pair $e=(i,j)$ let $K_e(x_i,x_j)$ be a real score of unit second moment. The response on $n$ independent copies is

$$
Y_n(x)=\prod_{\ell=1}^n\prod_{e=(i,j)} K_e(x_i^\ell,x_j^\ell).
$$

Two fixed cuts $H,V$ partition the variables into plus and minus sides. All copies of a variable are on the same side. The predictor is

$$
Z_n=\sum_{k=1}^{r_H} f_k(x_{H+})g_k(x_{H-})+
    \sum_{k=1}^{r_V} h_k(x_{V+})j_k(x_{V-}).
$$

Features can jointly encode all $n$ copies on their side, without parameter or depth limits. Rates $R_H,R_V\ge0$ impose $\log_2\max(1,r_i)\le n R_i+o(n)$. Width zero permits omitting a branch. Error means the squared norm in the input distribution, so $\|Y_n\|=1$.

For each pair, let $p_e$ list the positive squared singular values of the matrix

$$
A_e(u,v)=\sqrt{\mu_i(u)\mu_j(v)}K_e(u,v).
$$

They sum to one. Assign mass $h_e=H(p_e)$ to the pair. Sum masses into four numbers.

| Symbol | Contribution |
|---|---|
| $a$ | Both cuts separate the pair and agree on which endpoint is positive |
| $b$ | Both separate it and disagree on the positive endpoint |
| $u$ | Only $H$ separates it |
| $v$ | Only $V$ separates it |

Pairs inside one side of both cuts may be handled locally. Set $C_H=u+a+b$, $C_V=v+a+b$. For any nonnegative masses define the closed region $\mathcal R(a,b,u,v)$ by the union of the three alternatives

$$
\begin{aligned}
R_H&\ge C_H,\quad\text{or}\\
R_V&\ge C_V,\quad\text{or}\\
R_H&\ge u,\quad R_V\ge v,\quad
(R_H-u)^2+(R_V-v)^2\ge2(a^2+b^2).
\end{aligned}
$$

**Theorem 1.** Inside this region a predictor exists with squared error tending to zero. Outside, the supremum absolute cosine tends to zero exponentially for any prescribed width sequences at those rates. In particular the least squared error tends to one. The same rate region therefore solves every fixed target error strictly between zero and one.

The curved boundary concerns two different ways to split the data. If $a$ or $b$ vanishes, it adds no new tradeoff. If $a=b=h$ and $u=v=0$, the first two alternatives each need $2h$ on one route. The third permits equal rates $\sqrt2 h$.

## 1. Flat labels

Start with pairs that are identity matrices of dimensions $d_e(n)$ with $\log d_e(n)=n h_e+o(n)$. Divide their product by its norm when measuring error. Multiplying the entire tensor by any nonzero scalar does not affect ranks or prices.

**Construction.** A product of identities has cut rank equal to the product of dimensions separated by the cut. This proves the first two alternatives. For the third, combine all the $a$ labels into one multi-index, and likewise for $b$. Within each group, the positive ends lie on the same sides of both cuts. The [shifted crossing theorem](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/build/curvature.tex) gives a sum of two tensors of respective cut log-rates at most

$$
\sqrt{a^2+b^2+\delta},\qquad \sqrt{a^2+b^2-\delta}.
$$

There is a $\delta$ fitting both budgets after reserving $u$ and $v$ precisely when the squared budgets sum to at least $2(a^2+b^2)$. Endpoints follow by taking limits. Tensor both terms with all exclusive labels. Only one cut pays for each exclusive label. Dimensions with rate zero cost $o(n)$ log-width. The cited construction gives some dimensions of the required exponential rates. Padding these rates by an arbitrarily small positive amount then projecting to the required indices handles any prescribed dimensions. Let the padding tend to zero sufficiently slowly. Ranks never increase under these projections.

**A geometric obstruction.** Represent a separated pair by antipodal endpoints on the unit circle. Give the first group direction $p$ from negative to positive in the $H$ orientation and the second group direction $q$ in that orientation. For $V$ the second direction changes sign. Choose $p\cdot q=c$. Put the exclusive pairs parallel to the corresponding resultant with the sign required by their separating cut. If a resultant is zero use any direction for its exclusive pairs. Unseparated pairs contribute zero to that cut's signed sum. Write

$$
D_H(c)=u+\sqrt{a^2+b^2+2abc},\qquad
D_V(c)=v+\sqrt{a^2+b^2-2abc}.
$$

Outside the region, there is $c\in[-1,1]$ with **both** $D_i(c)>R_i$. Indeed both single-route maxima exceed their budgets. If either residual budget is negative, maximize the other. For nonnegative residuals and $ab>0$ solve the two strict linear inequalities in $2abc$ obtained by squaring. Their open intervals overlap exactly because the sum of squared residuals is too small. Each individual interval reaches the allowed segment. The case $ab=0$ is immediate.

Put $w=2\sum_e\log d_e$ and ignore pairs local to both routes by projecting onto their target factors. For a rank-$r_i$ term on cut $i$, use two auxiliary centers at $\pm t z_i$ with $z_i$ the unit direction of its resultant. Give each terminal a wire of dimension $d_e$ to its side's center. A wire of dimension $r_i$ between the centers supplies the decomposition index. Local contractions at the centers can form arbitrary factors. For fixed small $t>0$, the wire length formula of [Euclidean prices](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/build/intro.tex) gives, uniformly over the compatible Euclidean systems,

$$
H(Z_i)\le w-2tn D_i(c)+2t\log r_i+O(nt^2)+o(n).
$$

This is the expansion of $\|x-tz\|=1-t\langle x,z\rangle+O(t^2)$ at each terminal. An exclusive pair within one side of the other cut has opposite endpoints, so its first-order terms cancel there. Extra sites lie in a disk of diameter two. Its normalized mean width is $\pi$, so taking the sum of the two branches costs at most $\pi$ extra by the direct-sum rule. With the two strict gaps above, fix $t$ small enough to force the supremum price of $Z$ below $w-\Omega(n)$. Coincident terminals can be grouped. A vanishing branch can simply be dropped.

**Why a fixed error is covered.** Use [Arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex), theorem *Modular approximation of shared labels*, with the real, zero-modular-error clause and the existence of a modular plane from the same paper. For $Y$ the unnormalized product of identities, $\epsilon=\|Y-Z\|_F/\|Y\|_F<1/3$, $\alpha=\log_2(1+3\epsilon)$ and $W$ the hull width, it gives

$$
(1-\alpha)(w-\mathcal P_2(Z))\le \alpha\chi+W h_2(\alpha).
$$

Here $\mathcal P_2$ is the supremum price and $\chi$ is the excess cost of connecting every terminal to a common center over the target wire cost. For antipodal pairs the origin attains exactly $w$. Thus $\chi=0$ even with a very large alphabet. Any fixed error below $1/3$ permits only $O(1)$ price loss. This contradicts the linear deficit. The looser bound proportional to the log of the ambient dimension would not give this conclusion for gaps tending to a small constant in rate.

**From arbitrary correlation to small error.** Let $Y$ now have unit norm. Normalize a nonzero predictor to have inner product one with $Y$. For cosine magnitude $\gamma$, its squared distance to $Y$ is $\gamma^{-2}-1$. Independently for each pair choose a uniform signed permutation and apply the same matrix at both endpoints. Averaging over signs kills entries with unequal labels in a pair. Averaging over permutations projects the remaining equal-label entries uniformly onto $Y$. Every such transformation preserves each cut rank. The mean of $m$ independent transforms has expected squared distance $(\gamma^{-2}-1)/m$, and each branch rank is at most $m$ times its original value. Some realization attains this error or less.

If both rates have slack $\eta>0$ below the simultaneous obstructions, a cosine at least $2^{-n\eta/4}$ permits reduction to relative error at most $1/6$ with log-width increase at most $n\eta/2+O(1)$. A strict gap remains. This proves exponential decay. The same argument with fixed $\gamma$ costs only a constant factor in width.

**Sharper finite estimate.** The averaging in the preceding paragraph is the single-copy version of the proof of *Correlation with shared labels* in the same arithmetic paper. Its theorem applies directly here. After removing labels of size one, each surviving label has two distinct antipodal sites. Use only the terminal sites for the score tensor, contracting away the auxiliary centers before summation. If $W$ is the terminal hull width then

$$
w\le\mathcal P_2(Z)+W\log_2(\gamma^{-2}).
$$

This gives an immediate exponential bound on the squared cosine from any linear price deficit. It can also be much stronger at finite sizes. For the square in the [visual example](README.md), the single-copy route uses $m=\lceil36(\gamma^{-2}-1)\rceil+1$ terms. Its lower bound subtracts $W[1+h_2(\alpha)/(1-\alpha)]$ in the numerator of the displayed finite bound there and $\log_2 m$ **after** division by $2t$, with $\alpha=\log_2(1+3/6)$. The direct inequality replaces these two costs with $W[1+\log_2(\gamma^{-2})]$ in the numerator alone. We use the direct form in the numerical calculation.

## 2. Nonuniform pair kernels

Multiplication by the square roots of the marginal probabilities converts prediction error to Frobenius error. It factors across all cuts. Perform the SVD locally on each endpoint and project away null directions. The result is a product of weighted diagonal pairs with coefficients $\sqrt{p_e(j)}$. The inverse construction is local on the positive input support.

Group each pair's $n$ singular indices into sequences of a fixed empirical distribution $\tau_e$. Restrict *both* endpoints to that type. Such a restriction is local on every cut and the target block is a scalar multiple of a flat product of labels. Its dimensions and fraction of squared target mass satisfy

$$
\log d_e=nH(\tau_e)+O(\log n),\qquad
\log w_\tau=-n\sum_e D(\tau_e\Vert p_e)+O(\log n).
$$

These follow by counting multinomial coefficients, with constants depending on the fixed supports. There are polynomially many type tuples. The target blocks are orthogonal. The projected predictor can also have entries outside these blocks, which only increase the error.

Inside the rate region, retain types with $\|\tau_e-p_e\|_1\le n^{-1/4}$ for every pair. Their total mass tends to one. Apply the flat construction on each retained block and add the resulting predictors. All widths fit up to $2^{o(n)}$ since the limiting entropies are the same. More explicitly, any failure of uniformity over a shrinking neighborhood would yield a sequence of offending dimensions with those limiting rates, contradicting the padding argument. Adding polynomially many blocks has no effect on log-rates.

Outside the region choose a fixed small neighborhood where both strict geometric deficits persist. The flat correlation bound is uniformly exponential on those blocks. The total target mass outside is exponentially small by the type estimate. For a unit predictor, sum the block inner products by Cauchy–Schwarz using the orthogonal projections. This bounds the full cosine by the maximum near-type cosine plus the square root of the exceptional mass. Finally the class permits scalar rescaling, so the optimal squared error is one minus the squared supremum cosine. This proves the theorem.
