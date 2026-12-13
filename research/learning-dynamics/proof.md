# Four calls from a Gaussian start

Consider the probability-flow equation associated with

$$
Y_t=t Z+\sqrt{1-t^2}\,G,\qquad
G\sim N(0,I),\qquad G\perp Z,\qquad
\mathbb E Z=0,\qquad \mathbb E ZZ^\top=I.
$$

At $t=0$ draw $x(0)=z$ from the Gaussian. We study the deterministic
endpoint at a fixed starting point $z$ as $T\downarrow0$. This is one
integration interval starting at zero. No convergence order for repeated
steps near $t=1$ follows.

**Theorem.** Assume the velocity is smooth near $(0,z)$, as for finite
empirical distributions and the smooth perturbations constructed below.
There is a four-call explicit rule with endpoint error $O(T^9)$.
No rule of the following form with four fixed nodes $c_i\in[0,1]$
and real constants $a_{ij},b_i$ has error $O(T^{10})$ for every smooth,
strictly positive standardized target and every starting point in
dimension at least two.

$$
V_i=v\left(Tc_i,z+T\sum_{j<i} a_{ij}V_j\right),
\qquad \widehat x=z+T\sum_i b_iV_i.
$$

The lower bound allows repeated nodes, arbitrary query order and signed
coefficients. It does not cover adaptive queries, derivative information,
extra target statistics, or operations beyond these scalar combinations.

## Upper bound

The conditional expectation of $dY_t/dt$ given $Y_t=x$ gives the
velocity. Differentiating the expectation of any smooth compactly supported
test function verifies the continuity equation. With $p_t$ the density of
$Y_t$ and $\phi$ the standard Gaussian density, differentiation of the
Gaussian convolution also gives

$$
v(t,x)=\frac{\mathbb E[Z\mid Y_t=x]-t x}{1-t^2}
=\frac1t\nabla\log(p_t(x)/\phi(x)).
$$

At zero, the posterior mean vanishes. Its derivative is
$\operatorname{Cov}(Z)x=x$ by differentiating the posterior weights.
Thus $v(t,x)=t^2 F(t,x)$ with smooth $F$. For the upper bound it suffices
that this factorization holds locally, with bounded derivatives through
order six.

Scale time by $t=Ts$. For the stage equations take $N=4$ and
Gauss–Jacobi nodes $c_i$ and weights $w_i$ for $s^2ds$ on $[0,1]$ in
increasing order. Set $b_i=w_i/c_i^2$, $a_{ij}=A_{ij}/c_j^2$.
Determine the strict lower triangle by

$$
\sum_{j<i}w_i A_{ij}c_i^p c_j^q
=\int_0^1 s^{2+p}\int_0^s t^{2+q}\,dt\,ds
=\frac1{(3+q)(6+p+q)},\qquad p,q\ge0,\ p+q\le N-2.
$$

Here the sum is over **all** ordered pairs $1\le j<i\le N$.
The linear system is invertible for any distinct positive nodes and
nonzero weights. A polynomial in two variables of total degree $N-2$
or less vanishing on all $(c_i,c_j)$ with $j<i$ vanishes identically
on the line $x=c_N$, which contains $N-1$ of the points. Divide by
$x-c_N$ and repeat on the remaining triangle. This proves unisolvence
and hence invertibility of the transposed evaluation matrix.

For $F_s=F(Ts,z)$, the endpoint has expansion

$$
x(T)=z+T^3\int_0^1 s^2 F_s\,ds
+T^6\int_0^1s^2 D_x F_s\int_0^s t^2 F_t\,dt\,ds+O(T^9).
$$

Indeed the displacement is $O(T^3)$ throughout, replacing it by the
first integral up to the current time costs $O(T^6)$, and quadratic
terms in the displacement cost $O(T^9)$ after integration. The explicit
formula has precisely the corresponding discrete expansion, by the
same Taylor argument in its four stages. The first integral needs time
degrees zero through five for error $O(T^9)$, and Gauss–Jacobi integrates
through seven. The double integral needs total degree at most two, exactly
the six equations above. This proves the bound.

## Lower bound using actual diffusion velocities

A generic vector field obstruction need not apply to score fields, whose
components are linked by a common potential. We realize enough independent
moment conditions inside the standardized probability model itself.

Use the probabilists' Hermite polynomials $H_j$, with $H_1(x)=x$.
For any one or two prescribed multivariate Hermite polynomials of degrees
3 through 9, there exist bounded smooth compactly supported functions
$h,k$ with the same respective Gaussian Hermite projections through
degree 9. In fact, multiply all basis polynomials of degrees 0 through 9
by one smooth nonnegative compact cutoff positive on an open ball.
The resulting weighted Gram matrix is positive definite, since a nonzero
polynomial cannot vanish on the ball. Solve the finite linear system for
the desired moments.

The density $\phi(1+\epsilon h+\eta k)$ is strictly positive for small
real $\epsilon,\eta$ and has total mass one, mean zero and covariance
identity because the projections of degrees 0, 1 and 2 vanish.
Under Gaussian noising, a degree-$d$ Hermite component of the density ratio
acquires the factor $t^d$. This follows by conditional Gaussian expectation
of the generating function $\exp(u^\top x-\|u\|^2/2)$ and comparison of
powers of $u$. Equivalently the density ratio becomes the Gaussian average
of the initial ratio at $tx+\sqrt{1-t^2}G$. The expansion through degree
9 and its spatial derivatives are valid locally by differentiation under
this integral, or by Taylor expansion of its Gaussian kernel at zero.

Suppose a rule achieved $O(T^{10})$ universally. Every coefficient of
$T^j$ for $j\le9$ in its error would vanish for all sufficiently small
$\epsilon,\eta$, hence so would every derivative of those coefficients
at zero.

**Single integrals.** A perturbation with component $P$ of degree $d$
gives first variation $t^{d-1}\nabla P$ in the velocity. Thus for every
$3\le d\le9$,

$$
\sum_i b_i c_i^{d-1}=1/d .
$$

Consequently $w_i=b_i c_i^2$ integrates polynomials up to degree six
against $s^2ds$. Four distinct nodes with all $w_i\ne0$ are required.
Otherwise the squared polynomial vanishing on the at most three effective
nodes has degree at most six and positive integral. In particular no node
is zero.

**Ordered pairs.** For each $p=0,1,2,3$ take
$P(x)=x_1 H_{p+2}(x_2)$ of degree $d=p+3$, and
$Q(x)=H_3(x_1)$ of degree three. At mixed order $\epsilon\eta$ the
logarithm of the density ratio contributes the direct velocity term
$-t^{d+2}\nabla(PQ)$. It is integrated exactly by the single conditions.
The remaining terms come from moving the evaluation point. In spatial
component two, $(D^2 Q)\nabla P$ vanishes identically but
$(D^2 P)\nabla Q$ has component
$3(p+2)H_{p+1}(x_2)H_2(x_1)$, a nonzero polynomial.
This isolates the response with the degree-three perturbation applied
first. Matching its coefficient of $T^{p+6}$ forces

$$
\sum_{j<i} b_i a_{ij} c_i^{2+p} c_j^2=\frac1{3(6+p)}
\qquad (0\le p\le3).
$$

Take the linear combination given by
$R(s)=\prod_{i=2}^4(s-c_i)$. The left side vanishes because no earlier
stage enters stage one. On the right, the single conditions evaluate

$$
\frac13\int_0^1s^5 R(s)\,ds
=\frac13\sum_i w_i c_i^3 R(c_i)
=\frac13 w_1 c_1^3 R(c_1)\ne0.
$$

This contradiction proves the lower bound within the stated class.
The same argument obstructs exact ordered moments of degree $N-1$
for any $N\ge3$ when the single quadrature is Gaussian, since
$s^3\prod_{i=2}^N(s-c_i)$ has degree $N+2\le2N-1$.
