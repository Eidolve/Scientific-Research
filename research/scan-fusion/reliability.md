# Reliability and the cost of cancellation

Use the predictors, product input law and width region of [Theorem 1](theory.md). For distributions $\tau_e$ on the positive squared singular supports, compute the four masses using $H(\tau_e)$ and call the resulting region $\mathcal R_\tau$. Write $D_\tau=\sum_e D(\tau_e\Vert p_e)$.

## 1. Exact error exponent

**Theorem 2.** The supremum achievable exponent $\liminf_n -n^{-1}\log_2\|Y_n-Z_n\|^2$ at rate pair $R$, with subexponential slack in widths, is

$$
E(R)=\inf_{\tau:\ R\notin\mathcal R_\tau}D_\tau
$$

with the empty infimum equal to infinity.

**Proof.** Fix any strictly infeasible tuple and approximate it with length-$n$ types. Since the rate region is closed in the rates and masses jointly, infeasibility persists. On the corresponding block the strong converse in [Theorem 1](theory.md) for flat labels forces relative squared error at least $1-o(1)$. The block has squared mass $2^{-nD_\tau+o(n)}$. Taking the infimum gives the converse.

For achievability include **every** feasible type exactly, skipping all other blocks. The total discarded probability is at most the polynomial type count times $2^{-nE(R)}$. A single rate slack tending to zero suffices for all included blocks. Otherwise for some positive fixed excess there would be offending included types along a subsequence. Take a convergent further subsequence. Its limiting masses are feasible by closedness. The flat construction with padding works along that subsequence within the fixed excess, a contradiction. Summing over polynomially many type tuples contributes $o(n)$ extra log-width. This also handles an empty discarded set.

The statement optimizes at exponential scale and permits choosing the subexponential factors. It does not assert the same exponent for every rounding of a boundary width.

### A rare-mode asymmetry

Take two crossing factors with identical binary spectra $(1-p,p)$ and equal rates $R$. For type frequencies $x,y$, feasibility is $H(x)^2+H(y)^2\le R^2$. The two single-route alternatives do not enlarge it. For $p=2^{-16}$ choose $R=\sqrt2 H(1/32)\approx .283723$.

If forced to look only for symmetric failures, the least divergence on the frontier is $2D(1/32\Vert p)\approx .598798$. But choosing $x=p$ and $y=.0494$ already crosses the boundary at divergence below .507. Therefore the dominant obstruction cannot be symmetric even though both inputs and budgets are symmetric. A numerical bracket for the true exponent is $[.50624810,.50624815]$.

For $p<1/2$, reflecting any frequency above $1/2$ and increasing any frequency below $p$ to $p$ cannot hurt the minimization. Reduce the remainder to the boundary by continuity. By symmetry take $x\le y$. There $y=H^{-1}(\sqrt{R^2-H(x)^2})$ decreases with $x$, using the increasing branch of binary entropy. On each interval use the left endpoint for $D(x\Vert p)$ and the right endpoint for $D(y\Vert p)$ to lower-bound their sum. Direct grid evaluations give upper bounds. [rates.py](rates.py) uses 32,768 intervals and floating-point bisection. The [reported brackets](rates.csv) exclude roundoff allowances. The asymmetric example requires only the larger explicit .507 versus .598 comparison.

## 2. A different region under gain fluctuations

Let $A_H,A_V$ be the two additive components. Suppose they are multiplied by $1+\xi_i$, where the gains are independent of the inputs, centered in their errors, mutually uncorrelated and have **fixed positive** variances $\sigma_i^2$. For unit target the expected squared loss is

$$
\mathcal L=\|Y-A_H-A_V\|^2+
\sigma_H^2\|A_H\|^2+\sigma_V^2\|A_V\|^2 .
$$

**Theorem 3.** Under the same log-rate convention the infimum limiting loss is

$$
\left(1+\sum_{i\in\{H,V\}:R_i\ge C_i}\sigma_i^{-2}\right)^{-1}.
$$

In particular, if both cuts individually miss their threshold, the best limiting risk is one, even in the interior of the noiseless attainable region.

**Proof.** For cut $i$ let $P_i(r)$ be the sum of the largest $r$ squared singular values of the target in that flattening. SVD and Cauchy–Schwarz imply

$$
|\langle A_i,Y\rangle|\le\|A_i\|\sqrt{P_i(r_i)}.
$$

The squared spectrum is the product law of the crossing pairs' squared spectra over all copies. For $R_i<C_i$ choose $R_i<r'<C_i$. Outside an exponentially small mass, each spectral atom has probability at most $2^{-nr'}$ by a bounded independent lower-tail estimate on self-information. Thus $P_i(r_i)$ is exponentially small. Any bounded-risk sequence has bounded component norms, so its projection onto $Y$ from such a cut vanishes.

Project all terms in the objective onto the target line. With $a_i=\langle A_i,Y\rangle$, the resulting lower bound is $(1-\sum a_i)^2+\sum\sigma_i^2 a_i^2$ with vanishing contributions from individually infeasible cuts. Its minimum is the displayed expression. Conversely each feasible cut can approximate $Y$ alone by a typical spectral truncation. Weight the retained approximants by the optimizer $a_i=\sigma_i^{-2}/(1+\sum_{\rm feasible}\sigma_j^{-2})$. This attains the bound including on the rate boundaries.

**Finite consequence.** If $\|Y-A_H-A_V\|\le\epsilon<1$, then

$$
\sum_i \sigma_i^2\|A_i\|^2\ \ge\
\frac{(1-\epsilon)^2}{\sum_i P_i(r_i)/\sigma_i^2}.
$$

This follows by applying Cauchy–Schwarz to the sum of the two projection bounds. At flat equal diagonal dimensions $2^n$ the individual crossing cut rank is $2^{2n}$. At equal noiseless-optimal rates $\sqrt2$, equal gain standard deviations must therefore be at most $2^{-n(1-1/\sqrt2)+o(n)}$ to keep risk bounded for a fixed nontrivial nominal fit. This is a necessary scale. No matching numerical stability of the shifted construction is assumed.

For **identical** gain fluctuations the added term instead becomes $\sigma^2\|A_H+A_V\|^2$. Inside the noiseless region the limiting optimal risk is then $\sigma^2/(1+\sigma^2)$, attained by scalar shrinkage of a noiseless approximant. Thus the decisive perturbation is relative error **between branches**. This gain model does not describe every quantization or rounding scheme.

**All fixed gain covariances.** Write $\Sigma$ for the covariance of $(\xi_H,\xi_V)$, including singular cases. If $\operatorname{Var}(\xi_H-\xi_V)>0$, then $M=\mathbf1\mathbf1^T+\Sigma$ is positive definite. A vector in its kernel would have to be proportional to $(1,-1)$, which has strictly positive variance by assumption. Bounded risk controls both branch norms since $\|A_H+A_V\|^2\le 2+2\|Y-A_H-A_V\|^2$ and the variance penalty is bounded. The same vanishing projection argument applies. With $S=\{i:R_i\ge C_i\}$ the projected quadratic reduces to $1-2\mathbf1^T a_S+a_S^T M_{SS}a_S$. Consequently the optimal limiting risk is

$$
1-\mathbf1^T M_{SS}^{-1}\mathbf1 ,
$$

with value one for empty $S$. Use signed coefficients $M_{SS}^{-1}\mathbf1$ on the individual approximants for achievability. This also covers one noiseless branch or perfectly anti-correlated noise. The only remaining case has identical centered errors almost surely, treated above. Hence an arbitrarily small **fixed** differential variance eliminates the exponent advantage when neither branch is individually feasible.
