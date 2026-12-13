# Sharp query bounds for a Gaussian perturbation

Let $\phi$ denote standard Gaussian measure on $\mathbb R^d$. A target
has density $1+\epsilon h$ relative to $\phi$, with $h$ smooth of compact
support and orthogonal to polynomials of degree at most two. This keeps
mass, mean and covariance fixed. Each such $h$ is admissible for all
sufficiently small $|\epsilon|$. Write $h_n$ for its projection on Gaussian
Hermite polynomials of total degree $n$, and set

$$
\|h\|_s^2=\sum_{n\ge3}n^{2s}\|h_n\|_{L^2(\phi)}^2,
\qquad 0\le s\le 1/2.
$$

The standard case $s=0$ bounds the relative density perturbation in
$L^2$. At $s=1/2$ the norm is the $L^2$ norm of its gradient.

## The oracle and the risk

Set $Y_t=tZ+\sqrt{1-t^2}G$, with independent target draw $Z$ and Gaussian
$G$. The exact endpoint map $X_T$ solves the probability-flow ODE from
$X_0(z)=z$. A rule starts at the same $z$ and queries its velocity $v$
at $k$ times $t_i\in[0,T]$, $0<T\le1$. The queried positions equal
$z$ at the Gaussian base. For example, use the explicit stages

$$
V_i=v(t_i,z+\sum_{j<i}A_{ij}V_j),\qquad
\widehat X_T=z+\sum_{i=1}^k B_iV_i.
$$

Matrices $A_{ij},B_i$ and times may depend on $T$. They are independent
of the starting sample and target. Smooth dependence on past velocities
is allowed if their zero-input values are sample independent and all query
times remain admissible. The response risk is the supremum over
$\|h\|_s\le1$ of the lower limit as $\epsilon\to0$ of error divided by
$|\epsilon|$. The error may be either paired $L^2(\phi)$ displacement
or the quadratic Wasserstein distance between output and true marginal.
The lower limit is taken separately for each direction. A uniform second-order
remainder over this class is not assumed.

**Theorem.** For either error and every $d\ge1$, the infimum risk is

$$
E_k(T,s)=\inf_{t_i\in[0,T],\ b_i\in\mathbb R}
\sup_{n\in\mathbb Z,\ n\ge3}
n^{1/2-s}\left|\frac{T^n}{n}-\sum_{i=1}^k b_i t_i^{n-1}\right|.
\tag{1}
$$

At the data endpoint the sharp logarithmic rate is

$$
-\log E_k(1,s)=\pi\sqrt{(1+2s)k}+O_s(\log k).
\tag{2}
$$

The constructive upper bound in (2) uses only positive coefficients.
It can evaluate every velocity in parallel at the initial point. Temporal
dependencies start mattering at second order in perturbation size.

## 1. Reduction to discrete approximation

The density ratio of $Y_t$ is $1+\epsilon P_t h$, where
$P_t h(x)=\mathbb E[h(tx+\sqrt{1-t^2}G)]$. Conditioning the derivative
of $Y_t$ on $Y_t=x$, or differentiating the Gaussian kernel, gives

$$
v(t,x)=\frac1t\nabla\log(1+\epsilon P_t h)(x).
$$

Use continuous extensions at zero and one. For smooth compactly supported
$h$, $\nabla P_t h=tP_t\nabla h$ and the spatial derivative of
$v$ is uniformly $O_h(\epsilon)$, as is $v$ itself. The smooth flow
therefore transports $\phi$ to the stated marginals by the continuity
equation, including the endpoint by continuity.
The Gaussian generating function $\exp(u^\top x-\|u\|^2/2)$ shows that
$P_t h_n=t^n h_n$. Orthogonality and Gaussian integration by parts give
$\|\nabla h_n\|_2^2=n\|h_n\|_2^2$ with distinct levels orthogonal.

The velocity vanishes at the base. Changing its evaluation position or
time by a quantity tending to zero leaves its first variation unchanged.
The formula for $P_t\nabla h$ and dominated convergence justify this also
at the endpoints in $L^2$. For $B_i=b_i I$, the first variation of the
paired map difference is therefore the gradient field

$$
D=\sum_{n\ge3}\left(\frac{T^n}{n}-\sum_i b_i t_i^{n-1}\right)\nabla h_n .
$$

Its maximum norm is exactly the supremum in (1). If a nonzero effective
endpoint weight makes this unbounded, the supremum is infinite. Single
Hermite directions can be approached by compactly supported smooth
functions. Multiply by cutoffs on increasing balls and correct the finite
set of low moments with fixed compact test functions. Their moment matrix
is invertible by taking low polynomials times one positive interior
cutoff. This approximation converges in Gaussian $H^1$, controlling
both norms and all first variations for fixed rules.

For scalar weights the limit exists. The same initial noise provides a coupling, hence the marginal response
is at most $\|D\|_2$. For the reverse direction test any transport
coupling with a smooth compactly supported potential $f$. The difference
of expectations is $\epsilon\langle\nabla f,D\rangle+o(|\epsilon|)$.
Taylor's inequality on an optimal coupling bounds its absolute value by

$$
W_2(\|\nabla f\|_{L^2(\phi)}+o(1))
+\tfrac12\|D^2 f\|_\infty W_2^2.
$$

Here $W_2=O_h(|\epsilon|)$ by the paired upper bound. Gradients of
compact potentials approximate $D$ by truncation of the Hermite expansion
and spatial cutoffs. Taking the supremum proves equality.

For general matrices, fix a unit vector $e$ and approach the single
normalized Hermite polynomial of $e^\top x$ of degree $n$. Test with
the gradient of this same polynomial, using cutoffs as above. Its
projection sees exactly $b_i=e^\top B_i e$ in (1). Taking the supremum
over degrees proves the lower bound for these rules. Scalar weights
already attain the same infimum.

## 2. A sharp upper bound from positive sums

Put $\alpha=1/2+s$ and $C=\pi\sqrt{2\alpha}$. We approximate $1/x$
with weight $x^{1-\alpha}$ for real $x\ge1$, which suffices for all
integer modes. The proof adapts the parabolic placement and Cauchy
matrix ideas described by [Moya](https://aixiv.online/abs/2612.02979)
for the unweighted continuous problem. No conclusion of that preprint
is required.

Take $L=C\sqrt{k}-2\log k$, $a=1/\sqrt2$, $b=\sqrt{k+1/2}$ and

$$
u(y)=\exp((Cy-L)/\alpha),\qquad
f_x(y)=(C/\alpha)u(y)e^{-xu(y)}.
$$

The integral of $f_x$ over the real line equals $1/x$ by substitution.
Our approximation is

$$
S_k(x)=\sum_{j=1}^k\frac{f_x(\sqrt j)}{2\sqrt j}.
$$

This has the form in (1) with $t_j=e^{-u(\sqrt j)}$ and
$b_j=C u(\sqrt j)t_j/(2\alpha\sqrt j)$.
For $y=r+iv$ with $|v|<\pi\alpha/(2C)$, maximizing
$z^{1-\alpha}\exp(-z\cos(Cv/\alpha))$ over $z\ge0$ gives

$$
x^{1-\alpha}|f_x(y)|
\le K_\alpha e^{Cr-L}\cos(Cv/\alpha)^{-(1-\alpha)}.
\tag{3}
$$

Thus the left real tail up to $a$ costs $O_\alpha(e^{-L})$.
The right tail from $b$ is even smaller, since its weighted size
is $x^{-\alpha}e^{-xu(b)}$ and $u(b)\ge k^{2/\alpha}$.

For completeness, integrate $\pi\cot(\pi y^2) f_x(y)$ counterclockwise
around $[a,b]\times[-i\sigma,i\sigma]$, where
$\sigma=\pi\alpha/(2C)-k^{-1/2}>0$ for large $k$.
Division by $2\pi i$ gives $S_k$ by residues. Replace the cotangent
factor $\cot(\pi y^2)$ by $-i$ on the upper horizontal edge and $+i$
on the lower. The two leading integrals are the average of the integrals
of $f_x$ from left to right on those edges. Shifting them to the real
axis adds only vertical edge integrals. On both vertical sides the
cotangent stays bounded because the real part of $y^2$ is a half-integer minus
$v^2$ with $|v|\le1/(2\sqrt2)$. At the left edge (3) costs at most a
polynomial in $k$ times $e^{-L}$. At the right,
$u(b)\cos(Cv/\alpha)\gtrsim k^{2/\alpha-1/2}$. Retaining half the
negative exponential in (3) makes this contribution negligible.

The cotangent replacement errors are $O(e^{-4\pi r\sigma})$ by its
exponential formula. Since $4\pi\sigma=C-4\pi/\sqrt k$, the growth
$e^{Cr}$ in (3) is canceled up to a bounded factor throughout
$[a,b]$. Horizontal lengths and the inverse cosine cost only polynomial
factors. The resulting uniform error is at most
$\exp(-C\sqrt k+O_\alpha(\log k))$.

## 3. A matching lower bound on integer modes

Put $m=k+1$ and $\lambda=C/\alpha$. Choose integer sample indices

$$
x_i=\left\lceil m^2\exp(\lambda(\sqrt m-\sqrt i))\right\rceil,
\qquad 1\le i\le m.
$$

They are distinct for large $m$. Only integer modes $n=x_i+x_j$ will
be used. Let $D_{ii}=x_i^{(1-\alpha)/2}$ be diagonal and form
$B=D[1/(x_i+x_j)]D$. Substituting the sum from (1) produces a matrix
of rank at most $k$ since each positive node contributes an outer
product and a zero node contributes zero. If (1)'s supremum is $E$,
each entry of the difference has magnitude at most $E$ because
$\sqrt{x_ix_j}\le x_i+x_j$. Consequently
$1/\|B^{-1}\|_2\le m E$.

The Cauchy matrix is positive definite by its Laplace integral. Dividing
the principal cofactor by the Cauchy determinant gives

$$
(B^{-1})_{ii}=2 x_i^\alpha
\prod_{j\ne i}\left(\frac{x_i+x_j}{x_i-x_j}\right)^2.
$$

For $H(t)=\log\coth(t/2)$, the logarithm of the product is
$2\sum_{j\ne i} H(|\log x_i-\log x_j|)$. Rounding changes each log
index by at most $m^{-2}$. The smallest unrounded gap is at least
$\lambda/(2\sqrt m)$ and $|H'(t)|=1/\sinh t\le1/t$, so the sum changes
by $O_\alpha(m^{-1/2})$ at most. For the unrounded indices, monotonicity
on either side of $i$ gives

$$
\sum_{j\ne i} H(\lambda|\sqrt j-\sqrt i|)
\le \int_0^\infty H(\lambda|\sqrt y-\sqrt i|)\,dy
\le \frac{4\sqrt i}{\lambda}\int_0^\infty H(t)\,dt+O_\alpha(1).
$$

The last step substitutes $t=\lambda|\sqrt y-\sqrt i|$ and uses
$\int_0^\infty t H(t)\,dt<\infty$.
Expanding $H(t)=2\sum_{\ell\ge1,\ \ell\ \mathrm{odd}}e^{-\ell t}/\ell$
gives integral $\pi^2/4$. The log product is therefore bounded above
by $2\pi^2\sqrt i/\lambda+O_\alpha(1)=C\sqrt i+O_\alpha(1)$.
Meanwhile $\alpha\log x_i=C(\sqrt m-\sqrt i)+O(\log m)$. The terms in
$\sqrt i$ cancel. Since $\|B^{-1}\|_2\le\operatorname{tr}B^{-1}$,
the claimed lower bound follows. In particular restricting attention
to discrete Hermite degrees has not improved the exponent.

## 4. Four-query finite bounds

Suppose a candidate has signed weighted errors of alternating sign and
magnitude at least $a>0$ at nine increasing integer degrees. Any strictly
better rule of error below $a$ must differ from the candidate by an
exponential sum with alternating signs on those nine degrees. It needs
at least eight distinct zeros on the intervening real intervals. A
nonzero sum of at most eight exponentials with distinct real exponents
has at most seven zeros. To see this, divide by the first exponential,
differentiate, and use Rolle's theorem inductively. Repeated nodes combine and zero
nodes vanish. This proves the lower bound even for signed coefficients.

For $s=0$, [minimax.py](minimax.py) evaluates the signed numerator
$T^n-n\sum b_i t_i^{n-1}$ at fixed decimal rational coordinates.
Each power is rounded downward at scale $10^{50}$ after multiplication.
At degree $n$ the accumulated error in a power is less than
$n\,10^{-50}$ since all bases are at most one. Integer square roots
bound division by $\sqrt n$. The code bounds the absolute error for
all degrees through 40,000, then uses the triangle inequality at the
first omitted degree. Both $T^n/\sqrt n$ and each
$\sqrt n\,t_i^{n-1}$ decrease from there, the latter because
$(n+1)t_i^2\le n$. These upper bounds and the nine signed lower bounds
give the enclosures in [schedules.csv](schedules.csv). Floating-point
root finding only proposes the rational coordinates.
