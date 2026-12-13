# Minimum entanglement for one logical qudit at high distance

Alice sends $n$ qudits. Bob keeps his halves of $c$ preshared maximally entangled qudit pairs without noise. When any $s+1$ transmitted qudits suffice for recovery, how few pairs can the code use?

For **one logical qudit** we determine the exact minimum for every prime power $q$ and every $n\ge 2s+2$, i.e. throughout $d-1\ge n/2$ for $d=n-s$. This is the regime where the usual entanglement-assisted Singleton formula can fail. The result includes degenerate $\mathbb F_q$-linear stabilizer codes. A pair costs $\log_2 q$ ebits. The analysis does not cover arbitrary nonlinear encoders or general additive codes over extension fields.

For **multiple logical qudits** we give a finite-length inequality that rules out attainment of the classical upper bound of Baek, Won and Kim on an infinite family of defects. The special case of two surviving qudits has a complete solution in [two-survivors.md](two-survivors.md).

## The cost formula

Put $M=(q+1)s$ and $r=n-1-c$. For $s\ge2$ the answer is

| Length | Maximum $r$ | Minimum pairs $c$ |
|---|---:|---:|
| $2s+2\le n\le M$ | $n-2$ | $1$ |
| $M<n<M+q$ | $M-2$ | $n-M+1$ |
| $n=M+q$ | $M-1$ | $q$ |
| $n\ge M+q+1$ | $M-\epsilon$ | $n-M-1+\epsilon$ |

Here $\epsilon=1$ exactly when $q=2$ and $n-M$ is even, and is zero otherwise. For $s=1$ and $q>2$ the first two rows hold with the second row ending **before** $n=2q$, and $r=M-1$ at both $2q$ and $2q+1$. The last row is unchanged. For qubits with $s=1$, $c=1$ at length four, $c=n-3$ at odd lengths from five and $c=n-4$ at even lengths from six. For $s=0$, $r=0$ is necessary and sufficient here except at binary even lengths, where distance $n$ is impossible (see below).

The first possible length with $r=M$ is exactly $(q+1)(s+1)$ for $s\ge1$. At this shortest length $c=q$ regardless of $s$. Examples include $[[12,1,10;3]]_3$, $[[12,1,9;2]]_2$ and $[[25,1,21;4]]_4$.

### Prior results and what changes

[Baek, Won and Kim, October 2026](https://arxiv.org/abs/2610.41183) used AlphaEvolve to help find a family with $s=1$. Their [November follow-up](https://arxiv.org/abs/2611.32126) already proves the exact $s=1$ answer at $n\ge 2q+1$ (Theorem 13 and Propositions 14–15), including the binary parity effect and the earlier examples over $q=4,5$. Their Corollary 18 proves $r\le M$ for all $s$. Proposition 19 attains equality at $n=2s(q+1)+\tau$, where $\tau=1$ for even $s$ over the binary field and zero otherwise. Appendix C.5 also reports the shorter $[[9,1,7;2]]_2$.

We replace the $s$ disjoint pairs per projective direction by one block of $s+1$ sites, then prove a matching support bound and analyze one dimension below equality. This identifies every intervening length. Comparing lengths at fixed $s$ keeps the recovery threshold fixed, while absolute distance changes with length. This comparison is with those papers, without a claim of priority over all literature.

## 1. A finite-length bound for all logical dimensions

Use the symplectic representation in the November paper, §2. On $V=(\mathbb F_q^2)^n$ take the sum of coordinate determinants. For the transmitted stabilizer space $S$ put $L=S^\perp$ and $R=L\cap L^\perp$. Write

$$
r=\dim R=n-k-c,\qquad L=U\oplus R,\qquad \dim U=2k.
$$

The alternating form on $U$ is nondegenerate. Conversely such a space $L$ specifies a code via $S=L^\perp$. The minimum weight in $L\setminus R$ is $d$. In this section write $s=n-d$ for any $k$.

Choose $r$ individual scalar coordinates whose restrictions to $R$ are a basis of $R^*$. Suppose $t$ sites each supply both scalar coordinates. Then

$$
r+(q-1)t + \sum_{i=1}^{2k-2}\left\lceil d/q^i\right\rceil
\le (q+1)s. \tag{1}
$$

Indeed, subtract a linear function of $u$ valued in $R$ to make all selected entries of $u\in U$ vanish. This still gives a complement, so every nonzero resulting word has weight at least $d$. Encode each site by its $q+1$ projective linear forms, one per direction. Each nonzero pair has exactly $q$ nonzero evaluations. A single selected entry eliminates one column, a double eliminates $q+1$. Deleting these identically zero columns gives a classical linear code of dimension $2k$, distance at least $qd$, length $(q+1)n-r-(q-1)t$. Apply the classical Griesmer bound to get (1).

For completeness, a linear code of dimension $D$ and distance $b$ has length at least $\sum_{j=0}^{D-1}\lceil b/q^j\rceil$. Delete the support of a minimum word. For any word outside its span, adding multiples of the minimum word gives average weight $b(1-1/q)$ on that support. Thus the remaining weight is at least $\lceil b/q\rceil$, the dimension drops by exactly one and induction proves the claim. For related puncturing bounds on unassisted codes see [Gundersen et al.](https://arxiv.org/abs/2410.17754).

### An infinite obstruction for $k\ge2$

Use $D=2k$, $P=(q^D-1)/(q-1)$, $H=(q^{D-1}-1)/(q-1)$. For any positive integer $a$, take $s=aH$ and Singleton defect $\sigma=s-k+1$. Then the bound $B_q(k,\sigma)$ of the November paper (§3.3, Theorem 5) is $aP$, yet

$$
r\le aP-(2k-2).
$$

In their notation $B=B_q(k,\sigma)$ starts at $2\sigma$ for $0\le\sigma<k$. At larger defects it is the greater of $2+B_q(k,\sigma-1)$ and the maximum classical length of dimension $D$ with at most $s=k+\sigma-1$ zeros per nonzero codeword. A classical dimension-$D$ generator with at most $s$ zero coordinates per nonzero word has length at most $sP/H$ by counting projective input zeros per column. There are $P$ projective inputs and each nonzero column vanishes on $H$ of them. Equality holds for $a$ copies of all projective forms. The recursive term in $B$ drops $s$ by one while adding two, so cannot exceed that envelope since $P/H>2$. The base $2\sigma$ for $0\le\sigma<k$ also lies below it.

If the displayed improvement failed, $r\ge aP-(2k-3)>2\sigma$, since $P=qH+1$. The [Grassl–Huber–Winter bounds](https://arxiv.org/abs/2010.07902) (also November paper, Eq. 3 and §1) give $r\le2\sigma$ when $d-1\le n/2$ and $c\ge k$ otherwise. Thus $n=r+k+c\ge aP+3$, giving $d>a q^{D-1}$. In (1) each ceiling is at least $a q^{D-1-i}+1$. Substitution gives the claimed contradiction. For instance $q=k=2$, $a=1$ gives $\sigma=6$ and $r\le13$ in place of $15$. This answers the attainment question in §5 negatively on these defects. It does not determine the exact maximum there.

## 2. Geometry of a large radical for $k=1$

Now $\dim U=2$. Write the coordinate maps as $P_i(u,v)=A_i u+B_i v$ for $v\in R$. All upper bounds on $r$ below use only a distance of at least $n-s$. At most $s$ sites may vanish together for $u\ne0$. The lower bound $c\ge1$ throughout $n\ge2s+2$ follows from Grassl–Huber–Winter, hence $r\le n-2$. At $s=0$, (1) gives $r=0$. Every $A_i$ must be invertible and their determinants must sum to a nonzero scalar. Over the binary field all such determinants are one. Over a larger field choose the last nonzero determinant to avoid cancellation.

For $s\ge1$, (1) gives $r\le M$. If any $B_i$ has rank two, both its rows can be included in a basis so $r\le M-(q-1)$. First assume every nonzero $B_i$ has rank one. On those sites a determinant-one coordinate change gives

$$
P_i(u,v)=(a_i(u)+b_i(v),\ell_i(u)),\qquad b_i\ne0.
$$

Group the sites with nonzero $\ell_i$ by the projective direction $g=[\ell_i]$. Let $W_g$ be the span of their $b_i$ in $R^*$ and $W_0$ the analogous space for $\ell_i=0$. For each $g$ one has $\dim(W_g+W_0)\le s$ because one can choose $u\ne0$ annihilated by $g$, then use $v$ to cancel an independent set of first coordinates. The $b_i$ span $R^*$ since their joint kernel is zero. Summing the dimension bounds in the quotient by $W_0$ gives

$$
r\le M-q\dim W_0.
$$

At $r=M$ or $M-1$ this forces $W_0=0$. Normalize each $\ell_i$ to its group representative $\ell_g$ by inverse scaling of the two coordinates. Orthogonality of $R$ and $U$ gives

$$
\sum_g w_g\otimes\ell_g=0,\qquad w_g=\sum_{i\in g} b_i\in W_g. \tag{2}
$$

Let $r_g=\dim W_g$ and $m_g$ be the number of sites in the group. Whenever $r_g>0$ and $w_g=0$, necessarily $m_g\ge r_g+1$.

* At $r=M$, all $q+1$ groups have dimension $s$ and form a direct sum, so (2) gives $w_g=0$ everywhere. This forces $n\ge M+q+1$.
* At $r=M-1$, either the sum is direct with one dimension reduced by one, or all groups have dimension $s$ and the addition map $\bigoplus W_g\to R^*$ has kernel dimension one. In the direct case $n\ge M+q$ for $s\ge2$, and $n\ge2q$ for $s=1$. In the latter case both components of (2) lie in the one-dimensional kernel. Thus at most one $w_g$ is nonzero, since two distinct $\ell_g$ are independent. This gives $n\ge M+q$.

**Binary parity at equality.** In each group the nonzero $u\in\ker\ell_g$ permits cancellation of $s$ independent first coordinates. All remaining $m_g-s$ in that group are then ones. Their sum equals $\sum_{i\in g}a_i(u)$ by (2), the determinant contribution of that group in $\mathbb F_2$. Each site off the radical support must be invertible, since every nonzero $u$ already allows $s$ cancellations. Thus the total determinant is $n-M$ modulo two and must be one.

## 3. The exceptional binary rank-two case

For $q=2$ and $s\ge2$ exclude $r=M-1$ at $n=M+1$ when one $B_i$ has rank two. This is the only remaining case needed for the table. Restrict $L$ to zero on that site and delete it. Surjectivity on $R$ permits a linear choice of representatives for all of $U$ vanishing there, preserving the form. The shortened radical has dimension $r-2=3(s-1)$, and now at most $s-1$ zeros are allowed. The length is $3s$, the minimum for equality by section 2. Hence there are three blocks of $s$ sites, each with a common second coordinate $\ell_g(u)$ and first-coordinate radical exactly the even-parity space on that block, independently across blocks.

Lift the missing two dimensions by a radical vector with deleted-site value $z\in\mathbb F_2^2$. Orthogonality to the shortened radical makes its second coordinates constant within each block. Denote the three shifts by $T(z)$. If $T(z)$ is nonzero of even weight then it equals $(\ell_g(u))_g$ for some $u\ne0$. All three second coordinates can then vanish, permitting at least $3(s-1)>s$ zeros. If $T(z)$ has odd weight, choose $u\ne0$ so exactly two block second coordinates vanish. This permits $2(s-1)>s$ zeros for $s>2$.

At $s=2$ there are at least two distinct nonzero $u$ making exactly two blocks vanish in their second coordinates (the three shifts of weight one give at most one $u=0$). Their block pairs intersect in a block $g$. On that block the two first-coordinate parities differ because the difference of the two inputs is the nonzero element of $\ker\ell_g$, which gives odd parity by the preceding equality argument. Hence one input permits both sites in that block to vanish and at least one in the other, again impossible. Thus $T=0$. The two lifts would pair to one on the deleted site and zero elsewhere, contradicting isotropy of $R$.

## 4. Constructions matching every length

Use $U=\mathbb F_q^2$. Extra sites in each construction copy $u$ unchanged. The determinant on $U$ must sum to a nonzero scalar.

**Up to $M$ sites.** Set $h=\min(n,M)$ and take $h$ forms $\ell_i$ with at most $s$ per projective direction and exactly $s$ on one direction. Put

$$
R=\{v\in\mathbb F_q^h:\textstyle\sum_i v_i\ell_i=0\},\qquad
P_i(u,v)=(v_i+a_i(u),\ell_i(u)).
$$

Then $r=h-2$ and $R$ is isotropic and orthogonal to $U$. Choose one $a_i$ to make the total determinant one, with the others zero. At most $s$ second coordinates vanish. To attain $s$ zeros use the direction with $s$ copies. The remaining forms span dimension two since $h>2s$, so $v$ can cancel all $s$ first coordinates there. This covers both $n\le M$ and the required $r=M-2$ interval.

**Parity blocks.** For each direction $g$ choose $s_g=s$, lowering one of them to $s-1$ when targeting $r=M-1$. Omit zero-size directions. Use $s_g+1$ sites for each active direction with independent blocks

$$
\sum_{i\in g}v_i=0,\qquad P_i(u,v)=(v_i+a_i(u),\ell_g(u)).
$$

Choose $\sum_{i\in g}a_i$ independent of $\ell_g$. Orthogonality follows from the zero sums. At most one direction has vanishing second coordinates. On that block the first coordinates have nonzero sum, and all but one can be cancelled. The largest possible number of zeros is therefore $s$. Each block contributes any prescribed nonzero determinant. For $q>2$ choose the final contribution to avoid cancellation. For $q=2$ the total is $n-r$ modulo two, odd at the claimed lengths. The binary case $s=1,n=4$ uses the separate basis in [two-survivors.md](two-survivors.md). Together with the upper bounds this proves the table.

## Reproduce

[The Python implementation](codes.py) uses only the standard library. It constructs a basis of $L$ and recovers its radical from the symplectic Gram matrix. For each set of $s+1$ positions it checks that projecting $L$ gives exactly $2k$ dimensions beyond the projected radical, then finds a set of $s$ positions where that condition fails. This proves exact distance for each generated example. The number of projections grows as a binomial coefficient.

```sh
python3 codes.py 3 12 --s 2 --show
python3 codes.py 2 12 --s 3
python3 codes.py 4 17 --k 2
python3 codes.py --sweep
```

The rows use interleaved $(x_i,z_i)$ order. In extension fields, each integer encodes polynomial coefficients as base-$p$ digits, constant term first. The modulus is printed in that order. The sweep covers 228 constructions over eight fields, including nonprime orders 4, 8 and 9. The general proof is independent of these finite computations.
