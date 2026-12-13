# More than two points per row on average without four on a circle

Let $f(n)$ be the largest size of a subset of $\{0,\ldots,n-1\}^2$ in which no four points are collinear or concyclic.

**Theorem (research draft).** We obtain the asymptotic lower bound

$$
\liminf_{n\to\infty}\frac{f(n)}n>2.3604 .
$$

This is a probabilistic existence proof. It gives no useful threshold for finite boards. The upper bound $f(n)\le (5n-3)/2$ for $n\ge2$ leaves a gap.

The main argument is below. [Numerical bounds](NUMERICS.md) derives the integrals and the finite linear program. Run `python3 constants.py` in this directory to verify the [axis weights](axis.csv) and evaluate rational upper sums for the diagonal contributions. This calculation takes no external dependencies. The argument about random matchings is mathematical, outside the scope of that calculation.

## Background and idea

[Ghosal, Goenka, Grebennikov, Keevash, Kwan and Pham](https://arxiv.org/pdf/2607.05255) (GGGKKP below) proved $f(n)\ge(2-o(1))n$ in Theorem 1.5. They give AlphaEvolve constructions in Appendix B. Remark 6.5 suggests adding a third matching and estimates a gain of about $0.19n$. We use their first two hypergraphs and the reduction to repeated perpendicular bisectors. We give a different matching argument to calculate how much room remains.

An unoccupied bisector is a shared resource. Many candidate points can appear together because that one bisector is free. Likewise, all points on one line see the same two earlier choices. We retain these two sources of correlation explicitly. After normalizing by the local mean availability, the problem reduces to bounding the loads on single lines and single bisectors. We use a linear program to bias a new point according to the **joint positions** of both earlier choices on its row, and likewise on its column. This controls the new demand on lines and bisectors simultaneously. For diagonals we charge only the excess weight at each overloaded vertex, averaged over the earlier choices.

## 1. A matching with prescribed local probabilities

Here and below the rank of each hypergraph is fixed as its degree scale tends to infinity. Parallel edges are allowed and individually labelled.

**Lemma.** In a finite $r$-uniform hypergraph with $r\ge2$, maximum degree at most an integer $D\to\infty$ and maximum pair codegree $o(D)$, there is a random matching $M$ such that for every fixed $a$ and every set $A$ of $a$ disjoint edges,

$$
\Pr(A\subseteq M)=D^{-a}(1+o(1)).
$$

Errors are uniform in the choice of the edges and the hypergraph for a given bound on codegrees.

**Proof.** First complete to a regular hypergraph. Make copies indexed by $(j,x)\in\{0,\ldots,r-1\}\times\mathbb F_P$ for a prime $P>\max(D,r)$. For each original vertex $v$ choose $D-\deg(v)$ distinct slopes $s$. For each such slope and each $b\in\mathbb F_P$ add the edge of copies of $v$ indexed by $(j,b+js)$ over all $j$. Each slope raises every copy's degree by one. Two copies of a vertex occur together at most once. Restrict the resulting matching to the original edges in one copy.

In the regular hypergraph each edge rings independently at Poisson rate $1/D$. Accept it if all its vertices are free. For $A$ as above and $B$ a set of $b$ vertices outside $V(A)$ put

$$
F_{A,B}(t)=D^a\Pr(A\text{ accepted by }t,\ B\text{ still free at }t).
$$

For $t\le T$ this is bounded by $T^a$ since every specified edge must have rung. Write $e$ for both an edge and its vertex set when taking unions. The exact forward equation is

$$
F'_{A,B}
=\sum_{e\in A} F_{A\setminus\{e\},B\cup e}
-\frac1D\sum_{e\cap B\ne\varnothing,\ e\cap V(A)=\varnothing}F_{A,B\cup e}.
$$

An edge hitting twice in $B$, or hitting both $B$ and $V(A)$, belongs to an exceptional family of size $o(D)$ by the codegree bound. The second sum thus has $bD+o(D)$ ordinary terms with second index size $b+r-1$. Uniformly for fixed $a,b$ and bounded time,

$$
F_{A,B}(t)= (1-p(t))^a p(t)^b+o(1),\qquad p'=-p^r,\quad p(0)=1.
$$

For detail, the displayed product satisfies the limiting equation with coefficients $a,-b$ and the exact initial values. Induct on $a$, simultaneously for every fixed $b$. On a time interval of length $h<1/(r-1)$ beginning with errors $o(1)$, the integrated error is bounded by $o(1)$ plus $b$ times the integral of the supremum error at $(a,b+r-1)$. For $a=0$ there is no first sum. For higher $a$ its error is $o(1)$ by induction. Iterating $k$ times gives a limsup at most

$$
(1+T^a)\frac{h^k}{k!}\prod_{i=0}^{k-1}(b+i(r-1)),
$$

which tends to zero by the ratio test. Finitely many intervals cover $[0,T]$. Take $b=0$, then let the stopping time $T$ grow sufficiently slowly with $D$ by diagonalization over integer times and fixed orders. Since $p(T)\to0$, this proves the lemma. $\square$

One consequence will be used repeatedly. For a fixed number of distinct vertices of degrees $d_j$, the probability that all remain uncovered **in the original hypergraph**, even conditional on a fixed matching of specified edges avoiding these vertices being selected, is

$$
\prod_j (1-d_j/D)+o(1).
$$

Indeed expand the product of one minus each vertex's coverage indicator. In each joint coverage term, choices of different incident edges that intersect cost $o(D^k)$ out of $k$ choices of scale $D$. After fixing one edge avoiding the other designated vertices, only $o(D)$ choices for each later edge meet it. Choices hitting two designated vertices at once have $o(D)$ possibilities for that edge and contribute $o(1)$ even when counted as a single edge. Edges meeting the specified matching cost $o(D)$ at each designated vertex.

## 2. The first two sets and the remaining points

Fix an integer $K\ge2$ throughout the limit $n\to\infty$. Keep primitive directions $d=(a,b)$ up to sign with $m=\max(|a|,|b|)\le K$. Call their lines heavy. Write $L_d(p)$ for the grid line through $p$, $B(p,q)$ for the perpendicular bisector and $R_B$ for reflection in $B$. Use only bisectors of pairs on heavy lines. Define the deterministic number

$$
w_B=n^{-2}|\{q\in G:R_B q\in G,\ R_B q\ne q\}|,\qquad G=\{0,\ldots,n-1\}^2 .
$$

Take line vertices and bisector vertices in disjoint classes even when the underlying geometric lines coincide. Each line vertex identifies both its direction and its intercept, including when the line contains a single grid point. Use the matching lemma with $D=n$ twice.

1. For $S_1$, the edge for $p\in G$ contains all heavy lines through $p$. The maximum codegree is one.
2. Given $S_1$, the edge for $p\notin S_1$ again contains these lines and also $B(p,u)$ for every earlier point $u\in S_1$ on them. Fill empty slots with private vertices to make the rank constant. Take the selected points as $S_2$. Bisector degrees are at most $|S_1|\le n$ by reflection.

Here are details justifying the second application and a later third one. For either $U=S_1$ or $U=S_1\cup S_2$, a line and a bisector have at most $|R_B(L)\cap U|$ common candidate edges. Two distinct bisectors have at most the number of $p$ with both $R_Bp,R_{B'}p$ distinct from $p$ and in $U$. These reflected points are distinct from each other, since two distinct points have only one bisector. The first count uses at most $n$ possible points. The second uses at most $n^2$ pairs of bounded incidence per point, since both reflections are injective. For fixed $j$, inclusion probabilities of $j$ distinct points in $U$ are $O_j(n^{-j})$ by the lemma, conditioning on $S_1$ and summing over the two colours for the union. Therefore for either count the probability of exceeding $n^{1/2}$ is $O_j(n^{-j/2})$. For pairs, count $j$ disjoint pairs, of which a collection of more than $n^{1/2}$ bounded-incidence pairs contains $\Omega_j(n^{j/2})$. There are only $O_K(n)$ relevant lines and bisectors, by their integer or half-integer intercept parameters. Condition $S_1$ on all the codegree bounds before drawing $S_2$. This changes probabilities by less than every fixed inverse power of $n$ asymptotically. For the third stage one can simply skip it on failure.

Each colour has at most one point per heavy line. Every heavy pair in $S_1\cup S_2$ uses a different bisector. Call these bisectors occupied. A point $p$ outside this union is **available** when all the bisectors it would create with earlier points on heavy lines are unoccupied. They are distinct for fixed $p$.

## 3. Local probabilities, including shared constraints

Fix a candidate $p$. For each direction $d$, let $u_d,v_d$ be the anchors of $L=L_d(p)$, meaning the points of $S_1,S_2$ on $L$, respectively. Use a separate absence symbol for each missing anchor. Introduce a deterministic nonnegative bounded weight $M_d(p;u,v)$, equal to one except for the horizontal and vertical directions. The special weights are given in Section 4. Define

$$
H_d(p;u,v)=M_d(p;u,v)\prod_{z\in\{u,v\}\ \mathrm{present}}(1-w_{B(p,z)}).
$$

Set $H_d=0$ for an anchor at $p$ or two identical present anchors. Model $u,v$ independently, each giving mass $1/n$ to each point on $L$ and mass $e_L=1-|L|/n$ to absence. Write

$$
F_d(p)=\mathbb E_{u,v} H_d(p;u,v),\qquad P(p)=\prod_d F_d(p),
$$

where this expectation uses the independent model. For the actual anchors put

$$
Y_p=\mathbf1_{\{p\text{ available}\}}\prod_d M_d(p;u_d,v_d),\qquad Z_p=Y_p/P(p).
$$

Section 4 shows that $P$ is bounded away from zero independently of $K$ for sufficiently large $n$ depending on $K$. We next compute the first moment of $Z_p$ and the mean-square behaviour of its sums on lines and bisectors.

**Local sampling rule.** On any fixed number of distinct queried heavy lines, model the anchor (selected point) of each colour independently, giving mass $1/n$ to each point of its line and mass $e_L$ to absence. For distinct requested bisectors use independent free indicators with means $1-w_B$. Repeated requests for one bisector use the same indicator. A requested bisector already made by two specified opposite-colour anchors must instead be treated as occupied.

We justify the rule here for the uses below, where the list of requested bisectors can depend on the anchors. Fix bounded sets $U,V$ of first and second colour anchors with $k=|U|+|V|$ distinct points. Assume no within-colour heavy pair and no repetitions among bisectors of specified heavy cross-colour pairs. For a fixed bounded list $\mathcal B$ of distinct bisectors containing none of these occupied bisectors,

$$
\Pr(U\subset S_1,\ V\subset S_2,\ \mathcal B\text{ free})
=n^{-k}\left(\prod_{B\in\mathcal B}(1-w_B)+o(1)\right).
\tag{1}
$$

Given $U\subset S_1$, each second-stage bisector degree divided by $n$ is $w_B+o(1)$ in mean square, uniformly in $B$. Indeed count first-colour points in the defining reflection set for $w_B$. Its first and second factorial moments follow from the matching lemma. Excluding points on heavy lines of $U$ costs $O_K(n)$ choices and excluding heavy pairs costs $O_K(n^3)$ ordered choices. None of the reflected partners are lost to $S_1$ because the line between a point and its reflection has a retained direction. The bounded set $U$ itself changes the degree by $O(1)$.

With conditional probability $1-o(1)$ the edges of $V$ exist, are disjoint and miss $\mathcal B$. A specified point of $V$ landing in $S_1$, or a specified reflection landing in $S_1\setminus U$, costs $O(1/n)$. For two specified second-colour points to share a bisector, there are $O_K(n)$ possible bisectors through their respective pairs. Each requires two distinct first-colour partners. If neither is prescribed the cost is $O_K(n/n^2)$, and a prescribed partner fixes the bisector. Now apply the coverage consequence of Section 1 conditionally to the second hypergraph. The uniform upper bound $O(n^{-|V|})$ even on exceptional first-stage outcomes proves (1).

For absence in a line-colour slot expand one minus the sum of its anchor indicators. Formula (1) can then be summed, with uniform error $o(1)$, since each variable slot has at most $n$ choices. Matches in which a point fills two different lines of the same colour are negligible. The two lines meet in at most one point, giving probability $O(1/n)$ instead of two free sums. This argument also applies after prescribing one or two anchors, with error relative to $n^{-k_0}$ for $k_0$ prescribed anchors, provided none lies on another queried line.

Here is a more explicit account of coincidences in these sums. We query all heavy lines through one or two candidates, listing a common line only once. Outside the shared line, intersections of different queried lines, candidate points and extra heavy alignments between anchors on distinct lines exclude $O_K(1)$ positions in a variable slot once the other positions are fixed. For extra alignments the only parallel case requiring care is when a fixed anchor lies on the other slot's line, already excluded. Thus the only heavy cross-colour pairs to consider are on the same queried line. Their bisectors are specified by the sum of the two scalar coordinates along the direction. A collision between such sums, or with a requested candidate-anchor sum, fixes one variable unless the variable cancels. In that case it requires equality of two distinct candidates or an anchor at a candidate. These exclusions have total error $o(1)$ in the sampling rule. The only forced coincidence we will use is specified explicitly below.

**Single point.** Averaging the free indicators multiplies $M_d$ by the free probabilities for both present anchors, giving $H_d$. Averaging the independent model over both anchor slots then gives $F_d$. Hence $\mathbb E Y_p=P(p)+o(1)$.

**Shared line.** For a heavy line $L$ in direction $d$ let $u,v$ be its actual two anchors, possibly absent. Then in mean square, uniformly in $L$,

$$
\frac1n\sum_{p\in L} Z_p
= A_L(u,v)+o_{L^2}(1),\qquad
A_L(u,v)=\frac1n\sum_{p\in L}\frac{H_d(p;u,v)}{F_d(p)} .
\tag{2}
$$

Indeed expand the square of the difference. For $p\ne p'$ on $L$ the local rule keeps the common anchors and averages the other lines separately. The two lists of requested bisectors are distinct except for negligible coincidences as above. Thus the joint term, mixed term and product of the two right-hand summands have the same expectation up to $o(1)$, also for the bounded function of $u,v$ in the mixed term. The $O(n)$ diagonal terms cost $O_K(1/n)$ after normalization.

**Shared bisector.** For a bisector $B$ with normal direction $d$ write $J_B$ for its free indicator and $T_B$ for the grid points reflected to distinct grid points. At $p\in T_B$ put $q=R_Bp$. To account for either anchor slot being filled by $q$, define

$$
G_B(p)=\mathbb E_z\left[\big(M_d(p;q,z)+M_d(p;z,q)\big)\,a(p,q,z)\right],
$$

where $z$ is one model anchor on $L_d(p)$, and $a$ is one for absence, zero for $z\in\{p,q\}$, and $1-w_{B(p,z)}$ otherwise. Define

$$
X_B=\frac1n\sum_{p\in T_B} Z_p\mathbf1_{\{R_Bp\in S_1\cup S_2\}},\qquad
b_B=\frac{1}{n^2}\sum_{p\in T_B}\frac{G_B(p)}{F_d(p)} .
$$

Then uniformly in $B$,

$$
X_B=b_B J_B+o_{L^2}(1).
\tag{3}
$$

For a term at $p$, prescribe $q=R_Bp$ in either colour. This costs $1/n$ per colour. The prescribed anchor requests $B$ free. Summing over its two possible colours and integrating the remaining anchor gives the factor $G_B(p)$. For two terms at $p,p'$ prescribe $q,q'$ in each of the four colour assignments. Omit pairs with a cross equality or any heavy alignment between $\{p,q\}$ and $\{p',q'\}$. For each $p$ there are only $O_K(n)$ such $p'$ by reflection. They contribute $o(1)$ to the second moment by the two-point spread bound, treating $p=p'$ separately. For all remaining pairs the two prescribed anchors occupy different lines and neither is on any other queried line. The local rule applies with the one shared request $B$. In particular a forced anchor paired with the other colour on its line cannot occupy $B$ unless that other anchor is the candidate itself. We obtain

$$
\mathbb E X_B=b_B(1-w_B)+o(1),\quad
\mathbb E X_B^2=b_B^2(1-w_B)+o(1),\quad
\mathbb E J_B=1-w_B+o(1).
$$

Since $X_B J_B=X_B$, this proves (3). Replacing the shared factor $1-w_B$ in the second moment by its square would give an incorrect concentration argument.

## 4. Weighted degrees and excesses

The weighted degree of a vertex is the sum of incident $Z_p$. For any real $x$ write $x_+=\max(x,0)$. For each line take $u,v$ independently with the line probabilities of Section 3. Define

$$
R_n(D)=\frac1n\sum_L\mathbb E_{u,v}\big(A_L(u,v)-D\big)_+
       +\frac1n\sum_B(1-w_B)\big(b_B-D\big)_+ .
\tag{4}
$$

By (2), (3) and the local rule for one line, $R_n(D)+o(1)$ is the expected sum of all positive excesses above $Dn$, divided by $n^2$. Indeed the positive part is 1-Lipschitz and each family has $O_K(n)$ vertices. In the bisector term the shared indicator contributes the factor $1-w_B$ **outside** the positive part. We may use any $R(D)$ bounding $\limsup_{n\to\infty}R_n(D)$ for all fixed $K$.

Take $D=269/100$. Normalize coordinates by $n-1$. Geometric estimates below allow uniform $O(1/n)$ errors for fixed $K$.

**Axes.** On a horizontal line write $x,t,v$ for the normalized first coordinates of the candidate and its two anchors. For the first pair put $s=|x+t-1|$. Reflection in its perpendicular bisector gives a rectangle of overlap area $1-s$, hence $1-w_{B(p,u)}=s+O(1/n)$. The same holds for $s'=|x+v-1|$. There are no absent anchors in the independent model on a full row. We assign the weight

$$
M_d=\frac{f_0(x,t,v)}{ss'},
$$

where $f_0$ is the step function in [Numerical bounds](NUMERICS.md). Use zero when the numerator vanishes or an anchor is absent. Its support has $s,s'\ge1/40$, so all weights are bounded. This construction makes the product of weight and free factors equal to $f_0+O(1/n)$ apart from the exceptional equalities in the definition of $H_d$, which cost $O(1/n)$ in the relevant averages. The finite computation gives $F_d=1+O(1/n)$ and bounds both the row and bisector loads by $2.6897075+O(1/n)$. Use the same construction on columns. These directions contribute $o(1)$ to (4).

**Remaining directions.** Here $M_d=1$. Define

$$
Q_d(p)=1-\frac1n\sum_{u\in L_d(p)\setminus\{p\}}w_{B(p,u)} .
$$

Then $F_d=Q_d^2+O(1/n)$ and $G_B=2Q_d+O(1/n)$ by independence of the model anchors.

For either diagonal use symmetry to write $y=x+g$, $0\le g\le1$, with centered coordinate $z=x+g/2$ ranging from $g/2$ to $1-g/2$. For two such coordinates $z,t$ the overlap is $(1-|z+t-1|)^2$ by reflection of the square. The lattice is preserved by reflection in an actual pair bisector in this direction. Integration gives the limiting $Q_d$,

$$
\frac13+\frac{(1-z+g/2)^3+(z+g/2)^3}{3}
\ \ge\ \frac23-z+z^2\ \ge\ \frac5{12}.
$$

[Numerical bounds](NUMERICS.md) bounds the limiting diagonal contributions to (4) from lines and bisectors by $0.010600$ and $0.019741$, respectively.

**Directions with $m\ge2$.** The reflection has linear part $I_2-2dd^{\mathsf T}/(a^2+b^2)$. Since $d$ is primitive, the integer points sent to integer points form a coset of the lattice

$$
d\cdot x\equiv0\pmod{h},\qquad
h=(a^2+b^2)/\gcd(2,a^2+b^2).
$$

Indeed take differences from one reflected integer point and use coprimality of $a,b$. Thus $w_B\le1/h+O_K(1/n)$ by counting residue classes. For $m\ge2$ we have $h\ge5$, $h\ge m^2/2$ and line size at most $n/m+1$. Hence $Q_d\ge1-1/(mh)+o(1)\ge9/10+o(1)$. The bisector load is at most $2/(9/10)+o(1)$ and the line load at most $1/(2(9/10)^2)+o(1)$. Both are below $D=2.69$, so these directions contribute no excess in (4). There are at most $4m$ directions of each height $m$. Since $\sum_{m\ge2}m/m^3<\infty$, these estimates and the four special directions give an absolute $c>0$ with $P(p)\ge c$ for every fixed $K$ and all sufficiently large $n$ depending on $K$. This uniformity matters in removing light configurations.

## 5. Matching and deletion

For each available candidate take an edge consisting of its heavy lines and all bisectors it would create with the earlier two colours on those lines. Use private vertices to pad to constant rank. The single-point calculation gives $\mathbb E\sum_p Z_p=n^2+o(n^2)$. Weights are bounded by an absolute constant because only two directions have nontrivial multipliers.

Ignore zero-weight candidates. For every vertex $v$ of positive weighted degree $d_v$ put $c_v=\min(1,Dn/d_v)$. Replace $Z_p$ by $Z'_p=Z_p\min_{v\in p}c_v$, using the point to denote its edge. This reduces all weighted degrees to at most $Dn$. The total removed is bounded by

$$
\sum_p(Z_p-Z'_p)\le \sum_v d_v(1-c_v)=\sum_v(d_v-Dn)_+ .
$$

Private vertices have bounded weighted degree. By (4), the expected mass left is at least $(1-R(D)-o(1))n^2$. Skipping the third stage on a codegree failure costs only $o(n^2)$ in expected mass.

Replace each surviving edge by $\lfloor nZ'_p\rfloor$ labelled copies. The maximum degree is at most $\lceil Dn^2\rceil$ and the maximum codegree is $O(n^{3/2})=o(n^2)$ by Section 2. Private vertices cause no difficulty. Apply Section 1 conditionally with degree scale $\lceil Dn^2\rceil$, projecting selected copies back to candidates. Rounding loses at most $n^2$ copies. The third colour therefore has expected size at least

$$
\left(\frac{1-R(D)}{D}-o(1)\right)n.
$$

All heavy lines now contain at most three points. Each heavy perpendicular bisector occurs at most once. The third matching uses each heavy line at most once, so no pair of new points introduces a heavy bisector. For any four distinct grid points the probability of including all four in the union is at most $C_0/n^4$ for an absolute $C_0$, by conditional spread in all three stages and the absolute bound on the copy counts divided by $n$. This estimate holds for sufficiently large $n$ for each fixed $K$.

Finally use GGGKKP Lemmas 3.2, 6.1 and 6.2 with $\varepsilon=1/K$. There are $O(n^5/K)$ collinear quadruples on omitted lines and isosceles trapezia with omitted base directions, and $o(n^5)$ other cyclic quadruples. The latter estimate comes from [Ghosal, Goenka and Keevash](https://doi.org/10.1007/s00454-026-00853-7), Lemma 4.1 in the journal edition. Each heavy isosceles trapezium would repeat a bisector, so only these remaining families need deletion. Delete one point per surviving forbidden quadruple, costing $O(n/K)+o(n)$ points in expectation with an absolute coefficient of $n/K$. Some realization achieves at least the resulting expected lower bound. Take $n\to\infty$, then $K\to\infty$. Since the first two colours each have expected size $n-o(n)$, we conclude that

$$
\liminf_{n\to\infty}\frac{f(n)}n\ge2+\frac{1-0.010600-0.019741}{2.69}>2.3604.
$$
