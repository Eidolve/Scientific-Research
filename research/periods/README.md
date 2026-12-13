# Two tilted cusps share every coefficient field but obey no joint algebraic ODE

The planar cusp and the hexagon anomalous dimension come from one infinite
Bessel matrix. How much of one function can be recovered from the other?

* **Loop by loop, all of it.** Through any fixed loop order, the coefficients
  of either series generate the same field over the algebraic numbers. Each
  new loop from four onward adds exactly one transcendence degree.
* **By a finite algebraic differential relation, none.** No nonzero polynomial
  in the two series and finitely many of their coupling derivatives, with
  coefficients in $\mathbb C(g)$, vanishes. This also separates the two
  quadratic logarithm coefficients in the six-gluon remainder at the origin,
  assuming the all-order amplitude identification.

These are statements about exact formal series. They permit nonlocal integral
equations, coefficient recursions using growing lists of constants, and
accurate approximations on finite intervals.

**Arithmetic input.** The independence conclusions use the joint algebraic
independence of $\pi,\zeta(3),\zeta(5),\ldots$ stated in OpenAI's
[December 2026 results, family 382](https://github.com/openai/math/blob/main/lean/docs/382.md)
([precise statement](https://github.com/openai/math/blob/main/lean/ComparatorChallenges/HoffmanBasis.lean#L56-L59)).
We take that result as a hypothesis. The coefficient recovery below is an
identity even without it. The differential argument also holds with formal
independent odd moments.

## Which functions?

Use [Basso, Dixon and Papathanasiou, Eqs. (15)–(18)](https://arxiv.org/pdf/2001.05460#page=4).
With $i,j\ge1$, write $a=2\cos^2\alpha$, $b=\sin(2\alpha)$ and $u=b^2$.
The multiplier $t_{ij}$ is $a$ for equal parities and $b$ otherwise.

$$
K_{ij}=2j(-1)^{ij+j}t_{ij}
\int_0^\infty \frac{J_i(2gt)J_j(2gt)}{t(e^t-1)}\,dt,
\qquad
F_\alpha=[(I+K)^{-1}]_{11},
\qquad \Gamma_\alpha=4g^2 F_\alpha.
$$

The cusp uses $\alpha=\pi/4$ and the hexagon uses $\alpha=\pi/3$.
Their $u$ values are $1$ and $3/4$. A return walk in the expansion of
$(I+K)^{-1}$ changes parity an even number of times. Thus all coefficients
depend on the tilt only through $a,u$. Since $K_{ij}=O(g^{i+j})$, there
are finitely many walks at any fixed order.

The earlier [Kotikov–Lipatov weight analysis](https://arxiv.org/abs/hep-th/0611204)
explains the zeta-product structure of the cusp. The tilted kernel and low
loop coefficients are due to Basso, Dixon and Papathanasiou. We use the
largest odd moment to invert the coefficient map. Separating the two
functions as differential objects takes an additional argument about the
poles of the Bessel coefficients, given in [the proof](proof.md).

## One new coordinate per loop

Write $f_L=[g^{2L-2}]F_\alpha$, $z_n=\zeta(n)$ and $k=\overline{\mathbb Q}$.
For algebraic $a$ and $u\ne0$, the exact field for $L\ge4$ is

$$
k(f_1,\ldots,f_L)=
k\bigl(\pi^2,z_3^2,z_3 z_5,z_3 z_7,\ldots,z_3 z_{2L-5}\bigr),
$$

where the list stops at $z_3^2$ for $L=4$. Its transcendence degree under
the arithmetic hypothesis is $L-2$. The first three loops contribute only
$\pi^2$, with $f_1=1$ and $f_2=-2a z_2$.

**Derivation.** The Bessel series, the binomial convolution of their two
coefficients and the Bose integral give

$$
[g^n]K_{ij}=2j(-1)^{ij+j+d}t_{ij} M_{ij}(n)z_n,
\qquad
M_{ij}(n)=\frac{(n-1)!n!}{d!(d+i)!(d+j)!(d+i+j)!},
\quad d=(n-i-j)/2.
$$

The term is zero unless $d$ is a nonnegative integer. In particular every
odd moment requires a parity change and has index at least three. For
$n=2L-5$ the only way to use $z_n$ is on the two-edge walk
$1\to2\to1$, with the other edge supplying $z_3$. Hence

$$
f_L = -\frac{16u}{1+\mathbf 1_{n=3}}
(-1)^{(n-3)/2}M_{12}(n)z_3 z_n
+ \text{terms with smaller odd indices}.
$$

The coefficient is nonzero. Even moments are rational multiples of powers
of $\pi^2$. Every product of two older odd moments can be recovered by
$z_i z_j=(z_3 z_i)(z_3 z_j)/z_3^2$. This proves both inclusions by
induction, and gives a triangular conversion algorithm. Conversely adjoining
$\pi$ and $z_3$ to the displayed field recovers all the indicated individual
moments by an algebraic extension. This gives the transcendence degree.

| Loop $L$ | New product | Coefficient in normalized cusp | Coefficient in normalized hexagon |
|---:|:---|---:|---:|
| 4 | $z_3^2$ | −8 | −6 |
| 5 | $z_3z_5$ | 160 | 120 |
| 6 | $z_3z_7$ | −1,680 | −1,260 |
| 7 | $z_3z_9$ | 18,816 | 14,112 |
| 8 | $z_3z_{11}$ | −221,760 | −166,320 |

## Separation at every derivative order

**Theorem.** For two fixed tilts with $u_1u_2(u_1-u_2)\ne0$ the collection

$$
\left\{\frac{d^m}{dg^m}\Gamma_{\alpha_j}(g)
\;\middle|\;j=1,2,\ m\ge0\right\}
$$

is algebraically independent over $\mathbb C(g)$ under the stated arithmetic
input. The tilts need not be algebraic. [Full proof](proof.md).

The key is to vary a high odd moment $z_n$ in the exact expansion.
A two-edge return and a four-edge return respond with factors $u$ and $u^2$.
At large indices the second response, as a rational function of the index,
has poles missing from the first. Their number grows without bound. A
finite number of derivatives only supplies polynomials of bounded degree,
so it cannot eliminate those poles. The proof applies this separation to
an explicit Jacobian, which rules out nonlinear relations as well.

For $u=0$, the examples $\alpha=0,\pi/2$ give respectively
$2\pi^{-2}\log\cosh(2\pi g)$ and $4g^2$ for $\Gamma$.
Both are differentially algebraic. The argument leaves pairs with equal
nonzero $u$ open.

### Consequence for a six-gluon amplitude

Use Eqs. (4)–(7) of [the six-gluon paper](https://arxiv.org/pdf/2001.05460#page=2).
Its $c_1,c_2$ multiply the two symmetric quadratic forms in the logarithms
of the cross ratios in the remainder. With the paper's all-order
identification,

$$
\Gamma_{\rm oct}=\Gamma_{\rm cusp}-16c_1-8c_2,\qquad
\Gamma_{\rm hex}=\Gamma_{\rm cusp}-4c_1+4c_2.
$$

The coefficient matrix has determinant $-96$. Adjoining $\Gamma_{\rm oct}$
and its derivatives adds finite ordinary transcendence degree because of
the log-cosh formula. The pair $c_1,c_2$ is therefore also differentially
algebraically independent. To see why, a relation of finite order would
let one solve algebraically for a highest derivative of one member from the
other series and a fixed number of derivatives. Differentiating a minimal
relation in characteristic zero gives every higher derivative. Through order
$r$, the pair would then have transcendence degree at most $r+O(1)$,
contradicting $2(r+1)$ for the cusp and hexagon.

## Exact computation

Run `python tilted.py` in this folder with Python 3.10 or newer. It uses
only rational numbers in the standard library. The code expands the
matrix through twelve loops, compares all terms through five loops with
Table I of the six-gluon paper, and extracts the highest odd moment at
every later order through twelve. It separately computes the two response
vectors in the proof, with the following ranks.

| Odd index $p$ | Highest derivative $r$ | Exact rank |
|---:|---:|---:|
| 11 | 2 | 6 of 6 |
| 17 | 4 | 10 of 10 |
| 29 | 8 | 18 of 18 |

The computation illustrates the mechanism. The unbounded-order statement
follows from the pole argument, independently of these finite ranks.
