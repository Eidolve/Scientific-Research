# Allocating width across two noisy tensor contractions

How many products should go through the noisier computation? In one solvable family, **one seventh**. At a total budget of $7d^2/16$, a dot product and the six coordinates of an exterior product per pair of four-dimensional blocks attain the global optimum. The comparison allows arbitrary nonlinear functions at each end of every product.

| Allocation to the two branches | Relative RMS error | What is known |
|---|---:|---|
| $1:6$ | 9.968152% | Attained global minimum |
| $1:1$ | at least 10.646735% | Lower bound, even allowing fractional budgets in the bound |
| $6:1$ | 12.176155% | Attained minimum for this split |

The table uses analytically chosen gain standard deviations of 10% and approximately 0.7974613%. These are population calculations. No training run or device measurement is involved. The proof works for every $d$ divisible by four, with an integer equal split when $8\mid d$.

## The crossing problem

Let $x,z$ have dimension $p$ and $y,w$ dimension $q$. All four random vectors are independent, centered and have identity covariance. Set $N=pq$. We seek to predict

$$
f=(x^\top z)(y^\top w), \qquad \mathbb E f^2=N.
$$

The two available groupings give branches

$$
U=\sum_{i=1}^m u_i(x,y)v_i(z,w),\qquad
V=\sum_{j=1}^n p_j(x,w)q_j(z,y)
$$

with arbitrary real square-integrable local functions. Width counts scalar products across the prescribed cuts. Local computations and data movement have separate costs. A third grouping that computes the two target inner products directly would change the problem.

A gain error acts on each whole branch, after summation. The two errors are centered, independent of the inputs and uncorrelated with one another, with positive respective variances $a,b$. The objective is

$$
R=\frac{1}{N}\mathbb E\big[((1+\eta_1)U+(1+\eta_2)V-f)^2\big].
$$

The crossing construction in [Claude's 3-SAT paper, Appendix B](https://github.com/anthropics/formal-math/tree/main/eth) and [Khoruzhii's finite fermionic construction, §3–5](https://lemmata.iol.berlin/crossing-decomposition) address exact algebraic representations. [Sra's work on partial-transpose rank](https://hexagonmath.org/2611.01066v1) relates their asymptotics to [OpenAI's tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex). Exact cancellation alone leaves the two pre-summation energies undetermined. Here we minimize prediction error including both energies. The proofs below use finite-dimensional real linear algebra.

## A bound for each split, with an equality condition

Take $m,n>0$ with $m+n<N$. Put $u=m/N$, $v=n/N$ and

$$
L=\big(\sqrt{u(1-v)}+\sqrt{v(1-u)}\big)^2.
$$

**Theorem 1.** Every such predictor satisfies

$$
\boxed{R\ \ge\ R_*=\frac{a(1-v)+b(1-u)+ab}{L+a+b+ab}.}
$$

Write $\Gamma$ for partial transposition on the second factor, so $(\Gamma B)_{ij,kl}=B_{il,kj}$. Equality is possible exactly when real orthogonal projections $P,Q$ of ranks $m,n$ satisfy

$$
\frac{P-uI}{\sqrt{u(1-u)}}+\Gamma\frac{Q-vI}{\sqrt{v(1-v)}}=0. \tag{1}
$$

Thus feasibility of equality is independent of both noise levels. Only the gains of the optimal predictors change. Equation (1) is restrictive. [Theorem 2 and the stability estimate](rigidity.md) show that if $m^3\le N$, equality forces $n=(N-\sqrt{mN})/2$. For $m^3<N$ they also give an explicit excess loss at every other partner width.

### Proof

Project each branch onto the orthonormal family $x_i y_j z_k w_l$. Independence makes each projected product rank at most one in its native grouping. In the first grouping the target is $I$ and the branches are matrices $A$ and $C=\Gamma B$, where $\operatorname{rank}A\le m$ and $\operatorname{rank}B\le n$. All such matrices are attainable by bilinear features via rank factorization. Use $\langle X,Y\rangle=\operatorname{tr}(X^\top Y)/N$ and its induced norm throughout this proof. Projection leaves the risk

$$
R=\|A+C-I\|^2+a\|A\|^2+b\|C\|^2+R_\perp,
$$

where $R_\perp\ge0$ is the same quadratic cost on the discarded components with zero target.

Choose rank-$m,n$ orthogonal projections $P,Q$ containing the column spaces of $A,B$ respectively. Set

$$
r=\langle A,I\rangle,\quad s=\langle C,I\rangle,\quad
A_0=A-rI,\quad C_0=C-sI,\quad
k=\sqrt{(1-u)/u},\quad \ell=\sqrt{(1-v)/v}.
$$

Since $\langle P,A\rangle=r$, the Pythagorean identity gives

$$
\|A_0\|^2=k^2 r^2+\|A-rP/u\|^2.
$$

The corresponding formula for $C_0$ uses $\ell,s,\Gamma Q,v$. Partial transposition preserves inner products and fixes $I$.

Define

$$
H=(1+a)/u,\quad J=(1+b)/v,\quad e=k\ell-1,\quad D=HJ-e^2,
\qquad r_*=(J+e)/D,\quad s_*=(H+e)/D.
$$

Here $e>0$ and $D>0$. These are the unique minimizers of $1-2r-2s+Hr^2+Js^2-2ers$, whose minimum $1-r_*-s_*$ simplifies to $R_*$. To prove that the scalar optimization bounds the original problem, take

$$
\lambda=\frac{k r_*}{\ell s_*},\quad
c_1=1+a-1/\lambda,\quad c_2=1+b-\lambda.
$$

Both coefficients are positive. For instance, the sign of $c_1$ is the sign of

$$
(1+a)k(J+e)-\ell(H+e)=(1+a)b k(1+\ell^2)+a\ell e>0.
$$

Interchange the branches for $c_2$. Completing squares gives the exact identity

$$
\begin{aligned}
R-R_*={}&R_\perp+\|A_0/\sqrt\lambda+\sqrt\lambda C_0\|^2\\
&+c_1\|A-rP/u\|^2+c_2\|C-s\Gamma Q/v\|^2\\
&+(r-r_*+s-s_*)^2\\
&+(a+c_1 k^2)(r-r_*)^2+(b+c_2\ell^2)(s-s_*)^2 .
\end{aligned} \tag{2}
$$

Indeed, splitting off the first squared norm leaves $c_1\|A_0\|^2+c_2\|C_0\|^2$ in the centered variables. The remaining scalar quadratic differs from the one above by $-(kr/\sqrt\lambda-\sqrt\lambda\ell s)^2$, which has zero value and gradient at $(r_*,s_*)$. This proves (2).

Equality therefore requires $A=r_*P/u$ and $B=s_*Q/v$, with zero discarded components. The first squared norm vanishes precisely under (1). Conversely these matrices realize equality whenever (1) holds.

### Common drift and equal variances

For an additional common additive gain error of variance $t$, uncorrelated with the other errors and independent of the inputs, use the same result with $a,b$ divided by $1+t$. Divide both resulting branch outputs by $1+t$. Completing the square in $U+V$ gives the new optimal risk as $[t+R_{\rm opt}(a/(1+t),b/(1+t))]/(1+t)$.

If $a=b$ and $u+v$ is fixed, the numerator of $R_*$ is fixed and $L$ is maximal at $u=v$. The resulting bound is $a/(a+u+v)$. At equal widths, one way to achieve (1) is to use a bilinear sum-of-squares identity with orthogonal coefficient rows of equal norm, in both cuts. Examples come from [Hurwitz–Radon matrices](https://arxiv.org/abs/1506.01502).

## Solving the allocation problem

Fix $u+v=S<1$. The function

$$
L=S-2t+2\sqrt{t(1-S+t)}, \qquad t=u(S-u)
$$

is strictly concave in $u$ on $[0,S]$. The function of $t$ is strictly increasing and concave, and $u(S-u)$ is strictly concave. The bound continues to hold at the endpoints as a relaxation. For example when $m=0$, the best risk is $1-v/(1+b)$ by rank truncation, which is at least the displayed bound at $u=0$.

For any proposed positive risk $R_0$, the numerator of $R_*$ minus $R_0$ times its denominator is strictly convex. A zero with zero derivative hence gives the unique global minimizer. Extra channels can always be left unused, so optimizing with total width exactly $SN$ covers all smaller budgets.

Take $S=7/16$. At $u=1/16,\ v=6/16$ we have $L=5/8$ and $dL/du=1$ along the budget line. Stationarity reduces to $R_*=a-b$. For any $a>0$, choose $b$ as the positive root of

$$
(1+a)b^2+(25/16+a-a^2)b-a^2=0 .
$$

The root lies in $(0,a)$. This gives a full curve of noise levels with the same unique optimal split. The table uses $a=1/100$.

### An attaining circuit

In a $d_0$-dimensional block, let $\Omega=\sum_i e_i\otimes e_i$ and let $F$ exchange tensor factors. Take

$$
P=\Omega\Omega^\top/d_0,\qquad Q=(I-F)/2.
$$

Since $\Gamma P=F/d_0$, these projections satisfy (1) at ranks $1$ and $d_0(d_0-1)/2$. The corresponding features are the dot product and the normalized minors $(x_i w_j-x_j w_i)/\sqrt2$ for $i<j$. In particular the two raw outputs for $d_0=4$ are

$$
U_{\rm raw}=(x^\top y)(z^\top w)/4,\quad
V_{\rm raw}=\tfrac12\sum_{i<j}(x_iw_j-x_jw_i)(z_i y_j-z_j y_i).
$$

Multiply them by $r_*/u$ and $s_*/v$ respectively. For dimensions divisible by four, partition $x,z$ and $y,w$ into blocks of four and sum over every pair of blocks. Each pair occupies its own coordinate subspace preserved by $\Gamma$, so (1) survives the direct sum. Swapping the two projections also satisfies (1), giving the last row of the table with recalibrated gains.

## Reproduction and scope

Run the following in this directory with Python 3 and NumPy.

~~~bash
python crossing.py
~~~

The program evaluates the bound against the full coefficient matrices of the circuit, contracts the actual local features on sample inputs, and checks (2) for nonsymmetric low-rank matrices. The table comes from exact second moments evaluated in floating point. The gain distribution beyond its covariance never enters.

The result determines the optimum on all realizable splits and gives a quantitative obstruction on some others. It leaves open a classification of all projection pairs satisfying (1) and the asymptotic width required when independent drift decreases with dimension.
