# How much does a missing feature route cost in gradient matching?

A bilinear layer produces a parameter gradient with three factors. Take two examples and compute the inner product of their gradients. Suppose a scalar channel multiplies two features, each of which sees one member of each paired factor. **Requiring both features to see both examples raises the optimal exact width from $n^{\sqrt{3}+o(1)}$ to $n^{2+o(1)}$** for three factors of dimension $n$. A single fixed grouping costs $n^3$.

How much of the lost efficiency can a small bank of features computed separately on each example recover? If that bank has width at most $n^{P+o(1)}$, the optimal exponent for the remaining channels is

$$
L(P)=\sqrt{4-P^2/3},\qquad 0\le P\le\sqrt{3}.
$$

At $P=1$, allowing $n$ separately computed features lowers the other exponent to $\sqrt{11/3}\approx 1.91485$. A budget $n^{o(1)}$ gives the same exponent as deleting that bank entirely. The proof below gives the whole tradeoff for three dimensions $(n^a,n^a,n^c)$ when the first two swaps have a common budget. It also gives a finite bound and a composition rule for independent groups of constraints.

These results use the [OpenAI preprint on Euclidean tensor prices](https://mathcommunity.github.io/oai-math-revised/papers/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf), Theorem 1.1 for lower bounds and Theorem 4.1 for upper bounds. [Sra, Theorem 1.1 and §§2–4](https://hexagonmath.org/pdf/2611.01066v1) treats unrestricted partial-transpose rank, including the $\sqrt{3}$ endpoint. We allow separate budgets and missing cuts. The key changes are an oblique placement of the wires and two successive crossings with unequal ranks.

## 1. The operation being priced

Take a bilinear layer $h_k=\sum_{ij} W_{ijk}x_{1i}x_{2j}$, with upstream derivative $x_3=\partial\ell/\partial h$. Its contribution to the per-example gradient is $x_1\otimes x_2\otimes x_3$. Gradient alignment enters training-data influence estimates such as [TracIn](https://proceedings.neurips.cc/paper/2020/hash/e6385d39ec9394f2f3a354d9d2b88eec-Abstract.html). The target for two examples, generalized to $k$ paired factors, is

$$
T(x,y)=\prod_{i=1}^k\langle x_i,y_i\rangle,\qquad
x_i,y_i\in\mathbb F^{N_i}.
$$

For training take $\mathbb F=\mathbb R$. Over any field the brackets denote the coordinate pairing. Inputs are independent variables. A route is a sign vector $s\in\{-1,1\}^k$ up to simultaneous negation. Write $z_i(s)=x_i$ for $s_i=1$, and $z_i(s)=y_i$ otherwise. A routed implementation has the form

$$
T=\sum_s\sum_{j=1}^{R_s} f_{sj}(z(s))\,g_{sj}(z(-s)).
$$

The signs describe where the two inputs of each pair go. They do not restrict the signs of coefficients. For three factors the four groupings are

| Route | First feature sees | Second feature sees | Exponent cap |
|---|---|---|---|
| Pure, $0$ | $x_1,x_2,x_3$ | $y_1,y_2,y_3$ | $P$ |
| Swap $1$ | $y_1,x_2,x_3$ | $x_1,y_2,y_3$ | $A$ |
| Swap $2$ | $x_1,y_2,x_3$ | $y_1,x_2,y_3$ | $A$ |
| Swap $3$ | $x_1,x_2,y_3$ | $y_1,y_2,x_3$ | $B$ |

A pure feature can be computed once and reused for many pairs. A swap needs both examples. Width counts scalar products across the prescribed feature partitions. The partition restriction matters. With unrestricted computation, three dot products and two scalar multiplications suffice. Width alone predicts neither FLOPs nor wall time, and the formulas here impose no condition on coefficient size or numerical stability.

**Reduction to a tensor.** Evaluate an exact implementation on all tuples of standard basis vectors. Each channel becomes a rank-one matrix across its own cut and $T$ becomes a product of identity tensors, called wires below. Multilinear interpolation recovers the original target from this basis table. Thus even arbitrary nonlinear local features have exactly the same minimum widths as multilinear features. This reduction needs the full basis grid. It can fail for a restricted set of attainable activations. The same answer holds for a product of arbitrary bilinear pairings of respective ranks $N_i$, by rank factorization and restriction to invertible submatrices.

## 2. A simultaneous lower bound for any list of routes

Write $b_i=\log_2 N_i$, $D=\sum_i b_i$. Choose unit vectors $u_i$ in Euclidean space. Place the two terminals of wire $i$ at $\pm u_i$. For each active route put

$$
d_s=\left\|\sum_i s_i b_i u_i\right\|,
\qquad
v_s=\frac{\sum_i s_i b_i u_i}{d_s},
$$

choosing any unit vector in the span if $d_s=0$. Add sites $\pm h v_s$ for $0<h\le1$. Let $S$ be all the terminals and added sites. Its normalized mean width is

$$
W(S)=\sqrt{2\pi}\,\mathbb E\max_{z\in S}\langle g,z\rangle
$$

for a standard Gaussian $g$ in the span. The following finite inequality holds, with $W=W(S)$.

$$
1\ \le\ \sum_{s:R_s>0}
2^{\left(2\sum_i b_i(\|s_i u_i-hv_s\|-1)+2h\log_2 R_s\right)/W}
\ \le\ \sum_{s:R_s>0}
2^{\left(2h(\log_2 R_s-d_s)+D h^2\right)/W}.
\tag{1}
$$

**Proof.** By OpenAI Theorem 1.1 the price $H$ is $W\log_2 F_S$ for a spectral point $F_S$. It prices a wire of size $q$ at its length times $\log_2 q$. A product of wires therefore costs the sum of these prices. A linear map at a site cannot increase the price. Tensor addition is a restriction of direct sum, so $F_S$ is subadditive under addition. These properties also follow in network form from Sra, Lemma 2.1.

The target has price $2D$. Group all channels of a route into one tensor. Realize it by a wire of size $R_s$ between the two added sites. At each of those sites apply a linear map encoding that side's feature table and send an index of size $N_i$ to the corresponding terminal for every $i$. The resulting price is at most $2h\log_2 R_s+2\sum_i b_i\|s_i u_i-hv_s\|$. Coincident sites are grouped. Applying subadditivity to all routes at once gives the first inequality. The second follows from $\|u-hv\|\le 1-h\langle u,v\rangle+h^2/2$ for unit vectors. $\square$

Let $N_i=n^{\beta_i+o(1)}$, $\beta_i>0$, and let a cap $\rho_s\ge0$ mean $R_s\le n^{\rho_s+o(1)}$. An absent route has exactly zero channels. For a fixed number of factors $W\le\sqrt{2\pi k}$. Use $h=1/\sqrt{\log_2 n}$ in (1). If every allowed route fell strictly short in the following condition, all summands would tend to zero.

> For every choice of unit vectors $u_i$, some allowed $s$ must satisfy
> $\displaystyle \rho_s\ge\left\|\sum_i s_i\beta_i u_i\right\|$.  (2)

Equivalently, a positive semidefinite Gram matrix $G$ of diagonal $\beta_i^2$ with $s^\top Gs>\rho_s^2$ for every allowed $s$ proves impossibility. Orthogonal $u_i$ recover the unrestricted bound. In the mixed-only case with three equal factors, take three unit vectors at $120^\circ$. Their sum vanishes. Flipping one sign gives length two on **every** allowed route.

## 3. Two wires with unequal budgets

For wires of exponents $p,c>0$, suppose both groupings are allowed with caps $U,V$. Exact feasibility is equivalent to

$$
\max(U,V)\ge p+c
\quad\text{or}\quad
U^2+V^2\ge 2(p^2+c^2).
\tag{3}
$$

Indeed, for angle cosine $t$ the squared lengths in (2) are $p^2+c^2\pm 2pc\,t$. Both can exceed their respective squared caps for some $t\in[-1,1]$ precisely when both tests in (3) fail.

For the upper bound, the first case uses ordinary rank factorization in just one grouping. In the second, put $M=p^2+c^2$ and choose $\delta$ with $M+\delta\le U^2$ and $M-\delta\le V^2$. If the first case fails, both caps are positive and one can choose $-M<\delta<M$. OpenAI Theorem 4.1 gives two summands of ranks at most $n^{\sqrt{M+\delta}+o(1)}$ and $n^{\sqrt{M-\delta}+o(1)}$ on the respective cuts. Its construction works over every field. To match the sizes in that theorem, take the integer scale $\lceil(1+\epsilon)\log_2 n\rceil$ for fixed $\epsilon>0$, restrict the wires to the desired dimensions, then let $\epsilon$ decrease to zero along sufficiently long intervals of $n$. The same padding applies to intermediate dimensions bounded only from above.

It is convenient to invert (3). Define the nonnegative function

$$
F_c(U,V)^2=\max\left\{(\max(U,V)-c)_+^2,\ \frac{U^2+V^2}{2}-c^2\right\},
\qquad t_+=\max(t,0).
$$

For $p>0$ feasibility means $p\le F_c(U,V)$. With a missing route, use zero as its cap here. In fact $F_c(U,0)=(U-c)_+$ and the direct one-route construction suffices. Also $F_c(A,A)^2=(A^2-c^2)_+$.

## 4. Sharp three-factor capacity region

**Theorem.** Fix $(\beta_1,\beta_2,\beta_3)=(a,a,c)$ with $a,c>0$. With the caps in §1, exact computation is possible if and only if

$$
\boxed{\ F_c(P,B)^2+(A^2-c^2)_+\ \ge\ 4a^2.\ }
\tag{4}
$$

A zero cap can equally mean deletion here. In particular with no pure channels the condition becomes $(B-c)_+^2+(A^2-c^2)_+\ge 4a^2$.

**Lower bound.** Write $f=F_c(P,B)$ and $g=F_c(A,A)$. If $f^2+g^2<4a^2$, take positive $p>f,q>g$ with $p^2+q^2=4a^2$. For orthonormal $e_1,e_2,e_3$, set

$$
a u_1=(p e_1+q e_2)/2,\qquad a u_2=(p e_1-q e_2)/2.
$$

Their sum and difference are orthogonal. Since $p>f$, the angle argument in §3 supplies $u_3$ in the $e_1,e_3$ plane for which $\|p e_1+c u_3\|>P$ and $\|p e_1-c u_3\|>B$. Both remaining signed sums have length $\sqrt{q^2+c^2}>A$ because $q>g$. This contradicts (2).

**Upper bound.** First apply (3) to the first two wires with caps $f,g$. Condition (4) allows this. The same-sign grouping gives a tensor of rank at most $n^{f+o(1)}$ on $(x_1,x_2)\mid(y_1,y_2)$. The opposite-sign grouping has rank at most $n^{g+o(1)}$ on $(x_1,y_2)\mid(y_1,x_2)$. Omit any branch with a zero cap using the direct construction for the other branch.

Each branch is an identity wire between its two sides followed by local linear maps. Pair that wire with the third wire and apply (3) again. The same-sign branch allows the two final caps $P,B$, by the definition of $f$. The opposite-sign branch allows $A,A$, by the definition of $g$. Restore the local maps within each resulting feature. This substitution consumes no additional channels since each grouped pair remains together in a feature. $\square$

For equal caps $A=B=L$ with no pure route, (4) forces $L>c$ and gives

$$
L=\frac{c+\sqrt{c^2+8a^2}}{2}
$$

at the minimum. At $a=c=1$ the first crossing can use ranks $n^{1+o(1)}$ and $n^{\sqrt3+o(1)}$. The smaller branch takes the whole third wire in a fixed orientation, yielding exponent two. The larger branch crosses it with equal budgets, also yielding two. If $0\le P\le\sqrt3$ and $a=c=1$, any feasible $L$ satisfies $L\ge\sqrt3$ by (2) with orthogonal vectors. Substituting in (4) gives $L\ge2$ or $3L^2+P^2\ge12$, proving the opening formula.

### What each additional grouping buys

For dimensions $(n,n,n)$ the minimum total width has the following exponents. The number of routes is fixed, so the total and maximum widths have the same exponent.

| Number of available routes | Optimal exponent | Best lower exponent from one ordinary flattening |
|---:|---:|---:|
| 1 | $3$ | $3$ |
| 2 | $\sqrt5$ | $1$ |
| 3 | $2$ | $1$ |
| 4 | $\sqrt3$ | $1$ |

Swapping paired inputs relabels any missing route as the pure route. For exactly two routes, group the agreeing signs and the disagreeing signs. Up to a global flip the two groups have sizes two and one. Their wires have exponents two and one, so (3) applies.

For the last column, choose any subset $C$ of the six inputs. The target has flattening rank $n^z$ where $z$ counts pairs split by $C$. A channel whose two sides intersect $C$ in $j$ and $\ell$ inputs has maximum rank $n^{\min(j,3-j)+\min(\ell,3-\ell)}$ on this cut. This maximum is attained by choosing each feature matrix to have full rank. Subtract the largest channel exponent among allowed routes from $z$, then maximize over $C$. [routes.py](routes.py) evaluates all 64 choices. Thus the simultaneous obstruction can square the lower bound obtained by comparing ranks on any single cut.

### Independent groups of constraints

Suppose a fixed number of disjoint blocks each allows a family of routes up to flipping all signs within that block. Every combination, including every relative flip, is allowed. Suppose block $j$ has a common optimal exponent $L_j>0$ attained asymptotically by a construction and witnessed by a placement in (2) with all allowed lengths at least $L_j$. Then the exact joint exponent is

$$
\left(\sum_j L_j^2\right)^{1/2}.
$$

For the lower bound, place the blocks in orthogonal subspaces. For the upper bound, factor every block summand across its own route, then cross the resulting wires successively with equal budgets in (3). Every output route is allowed, and there are only constantly many combinations of summands after grouping by route. This proves the claim. For a mixed-only $(a,a,c)$ block a witness is obtained in §4 by taking $p=L-c$, $q=\sqrt{L^2-c^2}$ and $u_3=-e_1$. Consequently $m$ equal mixed-only triples of dimension $n$ require exponent $2\sqrt m$, compared with $\sqrt{3m}$ when all cuts are available.

## 5. Arbitrary budgets and many missing routes

**A sufficient condition for any fixed arity.** Average over all $2^{k-1}$ sign classes, including forbidden routes with cap zero. Put $S_0=\sum_i\beta_i^2$. Then

$$
\mathbb E_s\,\rho_s^2\ \ge\ S_0
\quad\Longrightarrow\quad\text{feasible}.
\tag{5}
$$

For one wire this is ordinary rank. For the induction step, pair routes that differ only on the last wire of exponent $c$. Assign the first $k-1$ wires cap $F_c(U,V)$ for each such pair of caps. Its square is at least $(U^2+V^2)/2-c^2$, so the reduced problem satisfies (5). By induction a zero cap can be deleted. Apply (3) to each surviving grouped summand and the final wire, restoring the local maps as in §4. This also proves the deletion convention inductively.

**An exact test near balanced budgets.** Suppose a positive semidefinite matrix $G$ of diagonal $\beta_i^2$ satisfies

$$
s^\top Gs=S_0+\rho_s^2-\mathbb E_t\,\rho_t^2
\quad\text{for every sign class }s.
\tag{6}
$$

Then (5) is necessary as well. If it failed, the Gram matrix $G$ would violate (2) on every route. For three arbitrary wire dimensions and all four arbitrary budgets, define $G_{ij}=\frac12\mathbb E_s[s_i s_j\rho_s^2]$ for $i\ne j$. Since $1,s_1s_2,s_1s_3,s_2s_3$ form an orthonormal basis of functions on the four classes, (6) holds identically. Thus positivity of this explicit matrix gives a second exact region, including a neighborhood of equal budgets even for distinct dimensions. For example $(\beta_i)=(1,2,3)$ and squared caps $(17,13,11,15)$ in the order of §1 have mean 14. The off-diagonal entries $(G_{12},G_{13},G_{23})=(1,0,1/2)$ give a positive definite matrix, so lowering any one squared cap alone is impossible by continuity.

**Cost of deleting routes.** Take equal dimensions $n$. For an arbitrary fraction $\epsilon<1$ of forbidden routes, (5) gives exponent at most $\sqrt{k/(1-\epsilon)}$. A better estimate is available when no two forbidden classes differ by flipping a particular coordinate. Relabel it as the last coordinate. If there are $m$ forbidden routes, each affects a different pair in the reduction above. With common cap $L\ge\sqrt k$, a full pair reduces to squared cap $L^2-1$. A pair missing a route reduces to $(L-1)^2$. Averaging over the $2^{k-2}$ pairs and using (5) for the first $k-1$ wires gives sufficiency of

$$
L^2-k\ \ge\ \frac{m(L-1)}{2^{k-3}}.
\tag{7}
$$

In particular, if every feature must see both examples, only the pure route is missing. For $k\ge3$ write $L_k$ for the optimal exponent. We obtain

$$
k\ \le\ L_k^2\ \le\ k+d_k,\qquad
2^{k-3}d_k=\sqrt{k+d_k}-1,\qquad d_k>0.
$$

Here $d_k=O(\sqrt{k}\,2^{-k})$ as $k$ increases, with the $n\to\infty$ limit taken first at each fixed $k$. The table rounds the endpoints to six decimals.

| Factors | Lower exponent | Upper exponent |
|---:|---:|---:|
| 3 | 2 | 2 |
| 4 | 2 | 2.137459 |
| 5 | 2.236068 | 2.308031 |
| 8 | 2.828427 | 2.838566 |
| 16 | 4 | 4.000046 |

**Limit of the placement argument.** For $k\ge4$ the lower exponent $\sqrt k$ for one missing route cannot be improved by (2) alone. Choose a permutation-invariant distribution supported on mixed signs with $\mathbb E(\sum_i s_i)^2=k$. Such a distribution mixes uniformly permuted one-minus signs, giving $(k-2)^2\ge k$, and maximally balanced signs, giving at most one. It follows that $\mathbb E s_i s_j=0$ for distinct indices. For any unit vectors the expected squared signed length is then $k$, so some allowed route has length at most $\sqrt k$. Closing the interval for $k=4$ would require a better construction or a stronger obstruction.

## 6. Finite widths

**Hexagon bound.** For three equal dimensions $n$ and the three swaps, the $120^\circ$ placement in §2 gives a regular unit hexagon of terminals. Every extra site is inside its hull, so $W=3$ by the planar half-perimeter formula. Each route contributes distances $1-h,\sqrt{1-h+h^2},\sqrt{1-h+h^2}$ on one side. Apply the first inequality in (1) and then $\sum_s R_s^\alpha\le3^{1-\alpha}(\sum_sR_s)^\alpha$ for $\alpha=2h/3$. For every $0<h\le1$,

$$
\log_2\sum_sR_s\ \ge\
\frac{2+h-2\sqrt{1-h+h^2}}{h}\log_2 n
-\left(\frac{3}{2h}-1\right)\log_2 3.
$$

For example at $n=2^{16}$, $h=0.3818$ gives a lower bound above $21.91$ bits, versus $16$ from an individual flattening. For small dimensions this bound can be weaker than a single cut.

**An explicit construction over the reals.** For $d=2,4,8$, take complex, quaternion or octonion multiplication $M$ respectively. [Multiplicativity of the norm](https://math.ucr.edu/home/baez/octonions/octonions.pdf) polarized in both arguments gives

$$
2\langle x,x'\rangle\langle y,y'\rangle =
\langle M(x,y),M(x',y')\rangle+
\langle M(x,y'),M(x',y)\rangle.
$$

Put $u=M(x,y')$, $v=M(x',y)$. Applying this identity again just to the second term times $\langle z,z'\rangle$ gives

$$
\begin{aligned}
4T={}&2\langle M(x,y),M(x',y')\rangle\langle z,z'\rangle\\
&+\langle M(u,z),M(v,z')\rangle\\
&+\langle M(u,z'),M(v,z)\rangle.
\end{aligned}
$$

Here the examples are $(x,y,z)$ and $(x',y',z')$. In the first line pair $M(x,y)$ with $z'$ and $M(x',y')$ with $z$. Expanding that line gives $d^2$ channels of swap 3, and the next two lines use $d$ channels each of swaps 2 and 1. The parentheses are essential for octonions. At $d=8$ this gives **80 channels** versus 512 for one fixed grouping. The finite construction is an upper bound. Its optimality at dimension eight is open in this analysis.

Run the following from this directory with Python 3 and no dependencies.

~~~bash
python3 routes.py
~~~

The script checks every coefficient of the real formulas with integer arithmetic, including $8^6=262{,}144$ coefficients at dimension eight. It also enumerates the individual cuts, evaluates (4) and searches a grid of $h$ for the hexagon bound. These finite calculations illustrate the proofs. The asymptotic upper bounds use the shifted crossing theorem, whose constructions can have substantial lower-order costs.

## Remaining question

For arbitrary first and second dimensions the sum and difference in §4 need not be perpendicular. With four independent caps it may also be impossible to set both desired angles using one $u_3$. Condition (2) remains necessary and composing (3) remains sufficient. Whether the Gram matrix obstruction characterizes feasibility in general is unresolved here.
