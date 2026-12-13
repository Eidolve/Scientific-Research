# How much entanglement buys recovery from any two surviving qudits?

Fix a prime power $q$ and $n\ge 2$. Alice sends $n$ qudits. Bob keeps his halves of $c$ preshared maximally entangled qudit pairs without noise. Even if only **two arbitrary transmitted qudits** reach Bob, he must recover all $k$ logical qudits. What is the least $c$?

We determine this minimum for $\mathbb F_q$-linear entanglement-assisted stabilizer codes, including degenerate codes. The problem is equivalent to requiring distance $d\ge n-1$ on the transmitted qudits. We count pairs, each worth $\log_2 q$ ebits.

## Result

For **one logical qudit** and $q\ge 3$ the minimum is

| Length $n$ | Minimum pairs $c$ |
|---|---:|
| $2,3$ | $0$ |
| $4\le n\le q+1$ | $1$ |
| $q+2\le n\le 2q-1$ | $n-q$ |
| $2q,2q+1$ | $n-q-1$ |
| $n\ge 2q+2$ | $n-q-2$ |

For **one logical qubit** ($q=2$) it is

| Length $n$ | Minimum pairs $c$ |
|---|---:|
| $2$ | $0$ |
| $3,4$ | $1$ |
| odd $n\ge 5$ | $n-3$ |
| even $n\ge 6$ | $n-4$ |

For **two logical qudits**, exactly $c=n-2$ pairs are required. Existence is equivalent to $n\le q^2+1$ for $q>2$ and $n\le 3$ for $q=2$. Three or more logical qudits are impossible.

The tables give the whole feasibility range. For $k=1$ every cost from the minimum through $n-1$ is achievable at distance at least $n-1$. At any cost below $n-1$ the distance is exactly $n-1$.

The [main note](README.md) gives the general result and literature comparison. The long-length one-qudit cases here, including parity, were already obtained by [Baek, Won and Kim, Theorem 13 and Propositions 14–15](https://arxiv.org/abs/2611.32126). We give a self-contained specialization for all lengths.

## Proof

### 1. The two-site condition

Use the symplectic representation in [Baek et al., Appendix A.1](https://arxiv.org/abs/2610.41183). On $V=(\mathbb F_q^2)^n$ use the sum of the coordinate determinants as alternating form. Let $S$ be the transmitted stabilizer space, $L=S^\perp$ and $R=L\cap L^\perp$. Then

$$
r=\dim R=n-k-c,\qquad L=U\oplus R,\qquad \dim U=2k.
$$

The form on $U$ is nondegenerate. Conversely any such $L$ gives the code via $S=L^\perp$ since the form on $S$ has rank $2c$. Logical errors are precisely $L\setminus R$. Write their coordinate maps as

$$
P_i(u,v)=A_i u+B_i v,\qquad u\in U,\quad v\in R.
$$

For each pair $i\ne j$, the map from $U$ to the four local coordinates modulo the image of $R$ must be injective. Otherwise some $u\ne 0$ and $v$ cancel both sites. This condition is also sufficient. In particular

$$
2k+\operatorname{rank}\binom{B_i}{B_j}\le 4. \tag{1}
$$

This proves $k\le 2$. For $k=1$, decreasing $c$ means increasing $r$. Removing any one basis vector of $R$ from $L$ increases $c$ by one and preserves the distance guarantee. If $d=n$, the same injectivity argument on **one** site gives $B_i=0$ everywhere, forcing $r=0$.

### 2. One logical qudit

For $n\ge 4$ this is exactly $s=1$ in the [general proof](README.md). Here are the remaining lengths and the exceptional binary basis used in that proof.

**Small lengths.** At $n=2$, one data qudit and one ancilla suffice. At $n=3$, cost zero requires $L=R^\perp$ with $\dim R=2$. Every single-site projection of $R$ must be surjective. Indeed, if a nonzero one-site vector belongs to $R^\perp$ it must belong to $R$ by distance. Orthogonality then forces that site's projection of $R$ to be a line. Subtract multiples of the one-site vector from the other generator to obtain a generator supported on the other two sites. On either of those sites a nonzero one-site vector then commutes with both generators. Both such vectors would have to be in $R$, exceeding its dimension together with the first. Thus all three projections are invertible. Their determinants must sum to zero, impossible over $\mathbb F_2$. For $q>2$ choose three nonzero scalars $d_i$ summing to zero. The subspace $R=\{(D_1v,D_2v,D_3v):v\in\mathbb F_q^2\}$, $D_i=\operatorname{diag}(d_i,1)$, is isotropic. Surjectivity excludes one-site vectors from $R^\perp$, as needed.

At $(q,n)=(2,4)$ take $L$ spanned by `IXYX`, `IZXZ`, `XZZX`, `ZYYZ` in Pauli notation. The last two span the radical, the first two pair to one, and all twelve nonradical vectors have weight three. This gives $c=1$.

### 3. Two logical qudits

Equation (1) forces $r=0$ and each combined map $(A_i,A_j)$ to be invertible. Hence the kernels are planes in a four-dimensional space with disjoint nonzero vectors. Counting gives $n(q^2-1)\le q^4-1$.

For $q>2$ identify $U=\mathbb F_{q^2}^2$ as a four-dimensional space over $\mathbb F_q$. Use the maps $(x,y)\mapsto x$ and $(x,y)\mapsto y-\lambda x$ for distinct $\lambda\in\mathbb F_{q^2}$, starting with $\lambda=0$. Any two determine the input. The first two give a nondegenerate sum of alternating forms. At each subsequent site scale its first output by $t\ne 0$. The Pfaffian of the updated $4\times4$ alternating matrix is affine in $t$ since the added form has rank two (its own Pfaffian vanishes). The constant term is nonzero. At most one nonzero value is forbidden, so induction proves attainability.

For $q=2$, four disjoint planes always extend to five. The three uncovered nonzero vectors sum to zero since the full space and each plane have zero vector sum, so those vectors form a plane with zero. For a full set of five, the sum of the five local alternating forms vanishes. Indeed for independent $u,v$ the local determinant is one exactly when none of $u,v,u+v$ belongs to that kernel. These three vectors occupy either one plane or three, leaving an even number of ones. Thus five maps give rank zero and four give rank two after deleting one, both impossible. A full set exists by the extension-field maps above. Any three give the same sum as the complementary two, which is nondegenerate by pairwise invertibility. Two maps also suffice. This completes the proof.

## Reproduce the constructions

Run [codes.py](codes.py) with Python 3.10+ and no dependencies, from this directory.

```sh
python3 codes.py 4 10 --show
python3 codes.py 5 12
python3 codes.py 4 17 --k 2
python3 codes.py --sweep
```

The first command prints a basis for $L$ in interleaved $(x_i,z_i)$ order. For extension fields an integer denotes the base-$p$ digits of the polynomial coefficients, constant term first. The modulus is printed in that order. The verifier recomputes the radical from the alternating Gram matrix, then checks the rank increment on every pair of sites against $2k$. It also finds a single coordinate where a nonradical word can vanish, establishing $d=n-1$. These are exact finite-field calculations. The converse for unbounded lengths uses the argument above.
