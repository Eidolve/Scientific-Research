# How much precision does a low-rank periodic encoder need?

A rank-one real matrix can approximate **every** fixed finite matrix of roots of unity after entrywise phase wrapping. The catch is the size of its entries. How quickly must range, grid precision and gain stability improve as the error falls? Can one construction meet all three requirements?

For every fixed target and every rank below the exact threshold we give matching power laws. The construction is deterministic. For identity-symbol targets it also gives the sharp leading constant at the joint crossover, even when the rank does not divide the dimension. A finite-grid distinction survives the limit calculation. The elementary determinant bound is attained above half rank, and strictly unattainable below it.

## Model and result

Let $A$ be an integer rectangular matrix, $Q\ge2$ an integer and $\alpha=2\pi/Q$. The target field has entries $\exp(i\alpha A_{ij})$. We program a real matrix $Z$ of rank at most $r$, **before** wrapping. Define

$$
e(Z)=\min_{T\equiv A\bmod Q}\|Z-T\|_F,\qquad
L_\tau(Z)=\alpha^{-2}\mathbb E\|\exp(i\alpha(1+g)Z)-\exp(i\alpha A)\|_F^2 .
$$

The minimum uses integer lifts. The exponential is entrywise and $g$ has Gaussian marginals with mean zero and standard deviation $\tau$. Correlations across pixels have no effect on this loss. The range constraint is $\|Z\|_F\le H$ and the grid is $DZ$ integral, $D=Q^b$ with $b$ a nonnegative integer. At fixed shape, a per-entry range gives the same exponents.

Let $s$ be the number of Smith invariant factors of $A$ that are **not divisible by $Q$**. For prime $Q$ this is rank over the finite field. For $Q=4$, the matrix $2I_5$ has $s=5$ although its reduction modulo two vanishes.

**Theorem 1.** The smallest rank for exact representation without drift or a range cap is $s$. For $1\le r<s$, put $k=s-r$ and $m=\max(r,k)$. In the joint limit $D,H\to\infty$, $\tau\to0$,

$$
\boxed{\displaystyle
\inf_Z\sqrt{L_\tau(Z)}\asymp_{A,Q,r}
\max\left\{D^{-r/m},\ H^{-r/k},\ \tau^{r/s}\right\}.}
$$

Any constraint can be omitted by deleting its term. With all constraints omitted the infimum is zero. The constants are for a fixed matrix and need not be small as its dimensions grow. In particular the result concerns a grid on the **product** matrix. Quantizing the factors separately, clipping entries or allowing a different phase at each output would change the problem.

**Example.** For $A=I_5$, $Q=2$, $r=2$, the exponents are $2/3$, $2/3$ and $2/5$. Our rank-two matrix is

$$
Z_B=\begin{pmatrix}
1&0&-B^{-2}&B^{-3}&0\\
0&1&0&-B^{-2}&B^{-3}\\
-B^2&-B&1&0&-B^{-2}\\
B^3&0&-B&1&0\\
0&B^3&0&-B&1
\end{pmatrix}.
$$

Use an even $B$. Rows four and five are $B^3$ times rows one and two. Row three is $-B^2$ times row one minus $B$ times row two. All entries below the diagonal wrap away. The squared phase error is $3B^{-4}+2B^{-6}$. At $B=16$ and $\tau=B^{-5}$, the exact expected field loss divided by its asymptotic optimum is $1.00233038$.

## Why the three costs are unavoidable

Write $P A R=\operatorname{diag}(d_i)$ in Smith form with integer unimodular multipliers. Keep only the first $s$ entries and undo the multipliers. This gives a rank-$s$ integer lift $XY$ with integer factors of inner dimension $s$. For $s>0$, choose $p^a\Vert Q$ with $p^a\nmid d_s$. In the leading $s$-square block of $PTR$ for any lift $T$, divide row $i$ by $p^{v_p(d_i)}$. The result is integral and invertible modulo $p$, since $d_i\mid d_s$ and the perturbation before division is a multiple of $Q$. Thus every lift has rank at least $s$. This also proves the claim for composite alphabets.

Take the nearest lift $T$, let $E=T-Z$ and write $e=\|E\|_F$, $h=\|Z\|_F$.

1. **Grid.** As $\operatorname{rank}E\ge k$, some $k$-square minor is nonzero. Expanding its columns as $T-Z$, terms with more than $r$ columns of $Z$ vanish. Its determinant has denominator dividing $D^{\min(r,k)}$. Applying arithmetic-geometric mean to the squared singular values of that minor gives
   $$ e\ge\sqrt{k}\,D^{-r/m}. \tag{1} $$
2. **Range.** The product of the largest $s$ singular values of $T$ is at least one by an integer minor and the exterior power norm. The sum of squares beyond the first $r$ is at most $e^2$ by best rank-$r$ approximation. Hence
   $$ 1\le ((h+e)/\sqrt r)^r(e/\sqrt k)^k . \tag{2} $$
3. **Gain.** The expected loss per entry equals
   $$ 2\alpha^{-2}\left(1-e^{-\alpha^2\tau^2 z^2/2}\cos(\alpha E_{ij})\right). $$
   Since $|\alpha E_{ij}|\le\pi$, small total loss requires both $e$ and $\tau h$ to vanish. Taylor expansion then gives $L_\tau=(1+o(1))(e^2+\tau^2 h^2)$. The latter sum is always an upper bound by the chord inequality. In (2) a vanishing $e$ forces $h\to\infty$. Weighted arithmetic-geometric mean now gives
   $$ e^2+\tau^2 h^2\ge (1-o(1))s\tau^{2r/s}. \tag{3} $$

Sequences bounded away from zero loss cannot beat these asymptotic lower bounds.

## A cyclic construction for every split

The design problem is to produce an integer rank-$r$ matrix $F$ with diagonal one, all large powers of $B$ at most $B^k$, and all negative powers between $B^{-m}$ and $B^{-r}$ after the rescaling $F_{ij}\mapsto B^{i-j}F_{ij}$. This ensures that approximation and grid costs are simultaneously small.

### A frame with two repeated ends

Construct an $N\times d$ integer matrix $U(N,d)$ whose first $d$ rows form $I_d$. Every cyclic window of $d$ rows has determinant $\pm1$ and every maximal minor is $0$ or $\pm1$.

* If $N=d$, use $I_d$.
* If $N\ge2d$, append $I_d$ to $U(N-d,d)$. Cyclic windows crossing the join use the same initial rows as before. Those crossing the new end are cyclic permutations of the identity. Repeated rows introduce no larger minor.
* If $d<N<2d$, put $t=N-d$. Construct $W=U(N,t)=[C^\top,I_t]^\top$ (its last $t$ rows are the identity by the previous case). Set $U=[I_d,-C]^\top$. Complementary maximal minors of $U$ and $W$ agree up to sign, by expansion along identity rows. The complement of a cyclic window is a cyclic window.

This recursion terminates by reducing $N$ or, at equal $N$, reducing the smaller task's column count. The idea of using adjacent independent rows over every field occurs in [Vaddi and Rajan's index codes](https://arxiv.org/abs/1605.08998). We need the end repetitions and the associated dual vectors to control both bandwidths.

### Turning the frame into the drive

Use $U=U(s,r)$ with rows $u_i$ indexed cyclically. For each $j$ let $v_j$ be the integer column pairing to one with $u_j$ and to zero with the preceding $r-1$ rows. Set $F_{ij}=u_i v_j$. Cramer's rule gives entries in $\{0,1,-1\}$ and $F_{j-r,j}=\pm1$ cyclically, by the next adjacent determinant. The first $r$ rows and columns form a lower unit triangular block, so $\operatorname{rank}F=r$.

With **ordinary** indices all entries with $i-j>k$ or $0<j-i<r$ vanish by the cyclic zeros. We also need $F_{ij}=0$ for $j-i>m$.

* When $k\ge r$, rows $k+i$ and $i$ coincide for $1\le i\le r$. If $j-i>k$, row $k+i$ is one of the $r-1$ preceding $j$.
* When $k<r$, the complementary matrix $W=U(s,k)$ has equal rows $i,r+i$ for $1\le i\le k$. Thus the coordinate difference $\mathbf e_{r+i}-\mathbf e_i$ lies in $\ker W^\top=\operatorname{im}U$. It has exactly the prescribed pairings in the window ending at $r+i$, so it is column $r+i$ of $F$.

For $B$ a positive multiple of $Q$ set $D_B=\operatorname{diag}(1,B,\ldots,B^{s-1})$ and $Z_B=D_B F D_B^{-1}$. Its diagonal and lower part already agree with $I_s$ modulo $Q$. The outer lower and first upper diagonals have $r$ and $k$ entries of magnitude $B^k$ and $B^{-r}$ respectively. Consequently

$$
 B^m Z_B\ \text{is integral},\quad
 \|Z_B\|_F^2=r B^{2k}(1+O(B^{-2})),\quad
 e_{I_s}(Z_B)^2=k B^{-2r}(1+O(B^{-2})).
$$

For general $A$ use $XZ_BY$ with $X,Y$ from the Smith lift. Multiplication by the fixed integer factors preserves the grid and costs at most $C=\max(1,\|X\|_2\|Y\|_2)$ in the two norms. Use the largest power of $Q$ no larger than

$$
\min\{D^{1/m},(H/(Cs))^{1/k},\tau^{-1/s}\}.
$$

The pointwise bound $\|Z_B\|_F\le sB^k$ ensures feasibility. The choice loses at most a factor $Q$ in $B$, and $\tau B^k\le B^{-r}$. This proves Theorem 1.

## Sharp constants and a strict finite-grid obstruction

**Theorem 2.** Take $A=I_s$. With $D=B^m$, $H=\|Z_B\|_F$ and $\tau=cB^{-s}$ for fixed $c\ge0$ and $B$ tending to infinity through powers of $Q$,

$$
\inf_Z L_\tau(Z)\sim (k+rc^2)B^{-2r}\quad(0\le c\le1).
$$

Indeed (1) gives $x=eB^r/\sqrt k\ge1$. For competing sequences with comparable loss, (2) gives $h/(\sqrt r B^k)\ge(1-o(1))x^{-k/r}$. On $x\ge1$, $kx^2+rc^2 x^{-2k/r}$ is minimized at one for $c\le1$. The displayed construction reaches this bound. In the continuous unconstrained case use the multiple of $Q$ nearest to $\tau^{-1/s}$. This reaches the lower bound (3) with leading constant $s$.

**Theorem 3.** For $A=I_s$ and $D=Q^b>1$ with no range cap, the phase error bound (1) is attained exactly if and only if $r\ge k$.

If $r\ge k$, use $k$ rank-one blocks $\left(\begin{smallmatrix}1&D^{-1}\\D&1\end{smallmatrix}\right)$ and $r-k$ scalar ones. Now suppose $r<k$ and equality holds. Equality in the minor argument forces $E$ to vanish outside a $k$-square submatrix $C$ on row and column sets $I,J$, with every singular value of $C$ equal to $D^{-r/k}$. Write $E=P_I C P_J^\top$ with coordinate embeddings $P_I,P_J$. Since $T$ is invertible and $T-E$ has nullity at least $k$, the rank-$k$ operator $T^{-1}E$ fixes its image pointwise. Hence

$$
C^{-1}=P_J^\top T^{-1}P_I,\qquad C^{-1}C^{-\top}=D^{2r/k}I_k.
$$

The scalar on the right is rational and a rational root of a monic integer polynomial, so is an integer divisible by every prime $p\mid Q$. But $T\equiv I_s\bmod p$ and its inverse has denominators prime to $p$. Modulo $p$, $C^{-1}$ is a coordinate submatrix of the identity. Since $2k>s$, at least one row has squared norm one modulo $p$. This is a contradiction. For fixed $D$ the wrapped grid has finitely many possible errors, so the strict gap also holds for the infimum.

## Reproduce

Run the following here with Python 3.10+, NumPy and SymPy 1.14.

~~~sh
python phase.py
~~~

[phase.py](phase.py) builds exact rational factors for arbitrary integer targets and checks all 2,016 splits through $s=64$ with integer arithmetic. It regenerates [tradeoff.csv](tradeoff.csv) using the analytic Gaussian expectation. The last three columns divide phase error, drive norm and expected loss by $\sqrt k B^{-r}$, $\sqrt r B^k$ and $s B^{-2r}$ at $\tau=B^{-s}$. The first two are ratios to leading scales. The third compares to the asymptotic optimum. These calculations use no optical measurements.

The question was motivated by the interplay of real and modular errors in [OpenAI's arithmetic tensor geometry](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026) and by [sine-activated low-rank updates](https://arxiv.org/abs/2505.21895). The proofs here use elementary matrix arguments. They concern prescribed complex phases and give no prediction of language model accuracy or of power efficiency on a particular device.
