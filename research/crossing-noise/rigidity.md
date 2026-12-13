# When a narrow branch forces the width of its partner

Use the notation and positive variances of [Theorem 1](README.md). In this note $\|\cdot\|_F$ is the ordinary Frobenius norm, while $\|\cdot\|$ without subscript still divides it by $\sqrt N$.

**Theorem 2.** Suppose $m+n<N=pq$ and the lower bound in Theorem 1 is attained. Then

$$
m^3\le N\quad\Longrightarrow\quad n=\frac{N-\sqrt{mN}}2 .
$$

The statement also holds with $m,n$ exchanged. For $p=q=d$, a nonsquare $m\le d^{2/3}$ therefore prevents equality at *every* compressed split. For example, at $d=16$, widths $m=2,3,5,6$ are all excluded. The widths $m=1,4$ do work, with $n=120,112$ respectively. Apply the dot and exterior product construction to blocks of sizes 16 and 8.

The argument uses two incompatible bounds on the rank of the same matrix after regrouping indices.

## Proof

Put $X=\Gamma P$ and

$$
\nu=\sqrt{\frac{u(1-u)}{v(1-v)}},\qquad
Y=uI-\nu(Q-vI),\qquad h=2u+\nu(2v-1),\qquad c=u(1-h).
$$

Condition (1) is $X=Y$. The two eigenvalues of $Y$ are $\alpha=u+\nu v$ and $\beta=u-\nu(1-v)$. They have sum $h$ and product $-c$. Since $u+v<1$, we have $\beta<0<\alpha$ and $c>0$. In particular $1-h>0$.

Let $P=\sum_{i=1}^m \operatorname{vec}(U_i)\operatorname{vec}(U_i)^\top$, with orthonormal real $p\times q$ matrices $U_i$ under the ordinary Frobenius product. Direct index contraction gives

$$
X^2=\sum_{i,j=1}^m U_iU_j^\top\otimes U_i^\top U_j .
$$

Its two partial traces are $S_p=\sum_i U_iU_i^\top$ and $S_q=\sum_i U_i^\top U_i$, the same as those of $X$. Taking the two partial traces of $X^2=hX+cI$ yields

$$
S_p=(m/p)I_p,\qquad S_q=(m/q)I_q.
$$

For a matrix $Z$ on the product space let $\mathcal R(Z)_{ik,jl}=Z_{ij,kl}$. This rearrangement sends tensor products to outer products. If $h\ne0$, the columns of $\mathcal R(X)$ lie in the span of the $m^2$ vectorized $U_iU_j^\top$, since this span already contains the vectorized $I_p$ by the first trace identity.

On the other hand, $\mathcal R(X)$ equals $\sum_i U_i\otimes U_i$ up to a column permutation. Its operator norm is at most $\sqrt{\|S_p\|_{\rm op}\|S_q\|_{\rm op}}=m/\sqrt N$. Indeed, factor the sum as the block row of $U_i\otimes I_p$ times the block column of $I_q\otimes U_i$. Its squared Frobenius norm is $m$, so its rank is at least $N/m$. Thus $h\ne0$ implies $m^3\ge N$.

### Why the boundary $m^3=N$ is also excluded for $h\ne0$

Here is a stricter finite-size constraint. Set $g=\min(2\alpha,-2\beta,|h|)$. If $h\ne0$, then

$$
\frac Nm\ \le\ 1+(m^2-1)\left(1-\frac{g^2}{4u}\right)^2 .
$$

To see this, consider the map $\Phi(B)=\sum_i U_i B U_i^\top$, with matrix $\sum_i U_i\otimes U_i$. The trace identities pair the normalized identity matrices as left and right singular vectors with singular value $m/\sqrt N$. All remaining singular vectors can be taken traceless.

Take a remaining singular value $\sigma m/\sqrt N$, with traceless left and right singular matrices $A,B$ rescaled to Frobenius norms $\sqrt p,\sqrt q$. Then

$$
\sum_i\|A U_i-U_i B\|_F^2
=2m-2\operatorname{tr}(A^\top\Phi(B))=2m(1-\sigma).
$$

The same identity holds for $A^\top,B^\top$ since $\Phi$ commutes with transposition. Write $X=(\sum_i U_i\otimes U_i^\top)F$ where $F$ swaps the two factors. Orthonormality of the $U_i$ gives

$$
\|(A\otimes I)X-X(I\otimes B)\|_F^2
=\|(I\otimes B)X-X(A\otimes I)\|_F^2
=2m(1-\sigma).
$$

Subtract the two matrices inside these norms. With $W=A\otimes I-I\otimes B$, their difference is $WX+XW$. In an orthonormal eigenbasis of $X$, each entry of $W$ gets multiplied by $2\alpha$, $2\beta$ or $h$. Hence

$$
2N g^2=g^2\|W\|_F^2\le\|WX+XW\|_F^2\le8m(1-\sigma).
$$

This bounds every remaining normalized singular value by $1-g^2/(4u)$. Summing squares using the rank bound gives the claimed inequality. In the case $m^3=N$ with $m>1$, it contradicts $h\ne0$ since $g>0$. The case $m^3=N=1$ admits no positive compressed split.

If $h=0$, then $X^2=uI$. Taking the trace of $X$ gives $m=(N-2n)\sqrt u$, as claimed.

### The case of a single product

If $m=1$, both trace identities require $p=q=d$ and $U_1=O/\sqrt d$ for an orthogonal $O$. Rotating the first local coordinates brings $P$ to $\Omega\Omega^\top/d$. Then $Q$ is uniquely the negative spectral projector of $\Gamma P$, namely $(I-F)/2$ in those coordinates. This classifies all attaining one-product branches, up to local orthogonal changes of basis and feature factorizations.

## A quantitative penalty

The same argument is stable. For $m^3<N$ and $h\ne0$, define

$$
T=\frac{|h|(\sqrt m-m^2/\sqrt N)}{1+|h|m(\sqrt p+\sqrt q)/(2(1-h))},
\qquad K=\sqrt m+\max(|\alpha|,|\beta|).
$$

With $k,\ell,r_*,s_*,\lambda,c_1,c_2$ as in Theorem 1,

$$
\boxed{
R-R_*\ \ge\
\frac{k\ell r_*s_*}{1+1/(\lambda c_1)+\lambda/c_2}
\cdot\frac{T^2}{K^2 N u(1-u)} >0 .}
$$

This is an explicit lower estimate. The constant need not be optimal.

**Step 1.** Choose $P,Q$ from the column spaces as in the proof of Theorem 1, without assuming equality. Set $E=X^2-hX-cI$, $D_0=\|E\|_F$. The two partial traces now show

$$
\|S_p-(m/p)I_p\|_F\le \sqrt q\,D_0/(1-h),\quad
\|S_q-(m/q)I_q\|_F\le \sqrt p\,D_0/(1-h).
$$

The preceding block factorization and the tangent line bound for the geometric mean give

$$
\|\mathcal R(X)\|_{\rm op}\le
\frac m{\sqrt N}+\frac{\sqrt p+\sqrt q}{2(1-h)}D_0.
$$

Let $\Pi$ project onto the span of the vectorized $U_iU_j^\top$. Then $(I-\Pi)\mathcal R(X^2)=0$. The matrices $(I-\Pi)\mathcal R(X)$ and $(I-\Pi)\mathcal R(I)$ are orthogonal because the partial trace $S_p$ belongs to that span. Consequently

$$
D_0\ge |h|\,\|(I-\Pi)\mathcal R(X)\|_F
\ge |h|\big(\sqrt m-m\|\mathcal R(X)\|_{\rm op}\big).
$$

Substituting yields $D_0\ge T$. But $E=X(X-Y)+(X-Y)(Y-hI)$ gives $D_0\le K\|X-Y\|_F$.

**Step 2.** Define $\widehat P=(P-uI)/\sqrt{u(1-u)}$ and $\widehat Q=(Q-vI)/\sqrt{v(1-v)}$. The residual $A-rP/u$ is orthogonal to both $I$ and $P$. The analogous statement holds for $C-s\Gamma Q/v$. Thus (2) bounds the sum of

$$
\|A_0/\sqrt\lambda+\sqrt\lambda C_0\|^2,\quad
c_1\|A_0-kr_*\widehat P\|^2,\quad
c_2\|C_0-\ell s_*\Gamma\widehat Q\|^2
$$

by $R-R_*$. The triangle and weighted Cauchy–Schwarz inequalities give

$$
k\ell r_*s_*\,\|\widehat P+\Gamma\widehat Q\|^2
\le (1+1/(\lambda c_1)+\lambda/c_2)(R-R_*).
$$

Now use $\|X-Y\|_F^2=N u(1-u)\|\widehat P+\Gamma\widehat Q\|^2$ and Step 1.
