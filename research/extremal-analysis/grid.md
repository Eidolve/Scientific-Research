# A guaranteed improvement from a single dyadic split

On $[-1/4,1/4]$, let $a=(a_0,\ldots,a_{n-1})$ be the heights of a step function on equal cells. Let $S=\sum_i a_i\ne0$, $A=a*a$ (discrete convolution with zero extension) and $P=\max_j|A_j|$. The normalized peak is

$$
Q(a)=2nP/S^2.
$$

Indeed, each pair of cells contributes a tent. Between grid knots the convolution is affine, and its absolute maximum occurs at a knot. The unnormalized knot values are $A_j/(2n)$ and the integral is $S/(2n)$.

**Theorem.** The following explicit $2n$ heights $b$ preserve the integral and the sign of each cell, with

$$
Q(b)\le(1-\rho)Q(a),\qquad
\rho=\begin{cases}
1/(100n^2)&a_i\ge0\text{ for all }i,\\
1/(32L^2n^2)&\text{arbitrary real heights},
\end{cases}
\quad L=\max\{4,\lceil(2n-1)^{1/4}\rceil\}.
$$

This separates the best score on every fixed equal grid from the continuum infimum. In particular, if $Q_n^*$ is the infimum on that grid and $C$ the corresponding continuum infimum, $Q_n^*\ge C/(1-\rho)$. The estimates are one-sided and do not establish the optimal convergence rate.

## The two kinds of knots

Put $d_i=a_i t_i$ for a small positive affine sequence $t_i$ with slope $\beta$. Set

$$
b_{2i}=a_i-d_i,\qquad b_{2i+1}=a_i+d_i.
$$

Here $\sum b_i=2S$ and all choices below have $0<t_i<1$. Write $D=d*d$ and $T_j=t_{j/2}$ by affine extension. By symmetry, $(a*d)_j=T_j A_j$. The child knots, divided by two to allow direct comparison to $A$, are

$$
\begin{aligned}
(b*b)_{2j+1}/2 &= A_j-D_j,\\
(b*b)_{2j}/2 &=(1/2-T_j)A_j+(1/2+T_{j-1})A_{j-1}+(D_j+D_{j-1})/2 .
\end{aligned}
$$

Thus the tilt has two roles. At old knots it acts only through the quadratic term $-D_j$. At intermediate knots the two coefficients of $A$ are nonnegative and sum to $1-\beta/2$, generating room for the quadratic cost. The identities include the two outermost knots by zero extension, using $T_{-1}$ and $T_{2n-1}$.

## Nonnegative inputs

Take $t_i=1/(10n)+3i/(20n^2)$. Then

$$
A_j/(100n^2)\le D_j\le A_j/(16n^2).
$$

The old knots satisfy the desired bound. The intermediate knots are bounded above by

$$
P\left(1-\frac{3}{40n^2}+\frac{1}{16n^2}\right)=P\left(1-\frac{1}{80n^2}\right).
$$

## Signed inputs

Cancellations in $A$ need not survive multiplication by a varying weight. A global bound for this loss follows from Parseval. For $U(z)=\sum_i a_i z^i$ on the unit circle with normalized measure,

$$
\sum_i a_i^2=\|U\|_2^2\le\|U\|_4^2=\|U^2\|_2=\left(\sum_j A_j^2\right)^{1/2}\le L^2 P.
$$

Center the tilt by taking $y_i=i-(n-1)/2$ and

$$
t_i=\gamma+\beta y_i,\qquad \gamma=1/(4Ln),\qquad \beta=1/(4L^2n^2)=4\gamma^2.
$$

For $0\le j\le2n-2$,

$$
D_j=\left(\gamma^2+\gamma\beta(j-n+1)\right)A_j+\beta^2\sum_{i+k=j}y_i y_k a_i a_k.
$$

Since $|y_i|\le n/2$ and $\sum_{i+k=j}|a_i a_k|\le\sum_i a_i^2$, we obtain

$$
|D_j-\gamma^2 A_j|\le
(\gamma\beta n+\beta^2 n^2 L^2/4)P
=(1/L+1/4)\gamma^2 P\le \gamma^2 P/2.
$$

Consequently the absolute old knots are at most $(1-\gamma^2/2)P$. The absolute intermediate knots are at most $(1-\beta/2+3\gamma^2/2)P=(1-\gamma^2/2)P$. This proves the theorem even on a plateau or at negative peaks.

## Reproduction

Run from this directory with Python 3.8 or later.

```sh
python refine.py
python refine.py 2 1
python refine.py 2 -3 2
```

The first command uses the exact $(n,S,P)$ reported by G. Du for [1a](https://github.com/math-optimization-problems/c1a-sidon-autocorrelation/blob/6e48666980fb0fd65c8fb5dd04ba21a119f833e5/upper-bound-exact/SPEC.md) and [1d](https://github.com/math-optimization-problems/c1d-signed-autocorrelation/blob/c86fb579e9d1d8cbc23da5520a7fedff5c702fb4/upper-bound-exact/SPEC.md). It evaluates $Q(a)(1-\rho)$ as an exact rational. The theorem avoids the need to materialize either child array. For direct evaluation on small inputs, pass space-separated integer heights. A common denominator is cleared in the printed child heights, which leaves the score unchanged.

For example $(2,1)$ has two adjacent maximal knots, so using the same nonzero tilt in both cells would raise the midpoint. The child $(152,168,73,87)$ gives $133/75$ instead of $16/9$, exactly attaining this bound for that input. Direct enumeration of all 17,288 nonzero-sum arrays of lengths one through six over $\{-2,-1,0,1,2\}$ also gave the predicted inequality.

The enumeration can be reproduced from this directory.

```python
from itertools import product
from refine import gain, score, split

count = 0
for n in range(1, 7):
    for a in product(range(-2, 3), repeat=n):
        if sum(a) == 0:
            continue
        signed = min(a) < 0
        b = list(split(a, signed))
        assert score(b) <= score(a) * (1 - gain(n, signed))
        count += 1
print(count)
```

## Relation to previous refinements

[Gebendorfer's XI-R](https://doi.org/10.5281/zenodo.24974169) and [subsequent refinements](https://teorth.github.io/optimizationproblems/constants/1a.html) use dyadic splitting and parameterized tilts. The distinction here is a guarantee uniform over all inputs including signed arrays, with no measured knot gaps, coefficient fitting or starting witness required. The absolute gains from the two published scores are only about $2.14\times10^{-16}$ and $5.09\times10^{-20}$. A fitted split can do much better on a particular input.
