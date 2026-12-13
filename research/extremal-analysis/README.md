# No regulated local minimizer for the autoconvolution peak

Let $f$ be a real density of integral one on a fixed bounded interval, extended by zero. We consider both the nonnegative problem and the signed problem, always using the absolute peak $M(f)=\|f*f\|_\infty$. On $[-1/4,1/4]$ the infima are [1a](https://teorth.github.io/optimizationproblems/constants/1a.html) and [1d](https://teorth.github.io/optimizationproblems/constants/1d.html) in the optimization constants collection.

**Main result.** Every regulated density admits a strict decrease of $M$ by an arbitrarily small perturbation in essential supremum norm, preserving the mass, support constraint and nonnegativity when required. This includes all piecewise continuous densities and functions of bounded variation. Regulated means an essential-uniform limit of finite interval step functions. There is no arithmetic restriction on the positions of the jumps.

The proof combines dilation with an oscillation whose **quadratic** contribution is a negative Fejér spike at every exceptional sum of jumps. The linear contribution can be made uniformly negligible. No assumption on the shape of the contact set is needed.

- [Continuum argument](#continuum-argument) proves this result and a related endpoint condition for other convolution powers and norms.
- [Finite grid](grid.md) gives a closed rational refinement with an explicit worst-case gain for every equal-cell input, including signed arrays. It can be applied using only the published grid size and exact score.
- [Calculation](refine.py) reproduces the following bounds with integer arithmetic, and can apply the split to an arbitrary integer array.

| Problem | Input size | Published input score, truncated | Derived upper bound, rounded up |
|---|---:|---:|---:|
| 1a, nonnegative | 8,388,608 | 1.50266461333442911760… | 1.502664613334428905 |
| 1d, signed | 13,107,200 | 1.4512995671374815453500… | 1.451299567137481545300 |

The numerical gains are tiny. They follow from [the nonnegative construction](https://github.com/math-optimization-problems/c1a-sidon-autocorrelation/blob/6e48666980fb0fd65c8fb5dd04ba21a119f833e5/upper-bound-exact/SPEC.md) and [the signed construction](https://github.com/math-optimization-problems/c1d-signed-autocorrelation/blob/c86fb579e9d1d8cbc23da5520a7fedff5c702fb4/upper-bound-exact/SPEC.md) by G. Du, taking their stated masses and peaks as given. The calculation here does not recompute the source convolutions. The structural question is what a limiting optimizer could look like.

## Continuum argument

**Theorem.** On $[0,1]$, let $f$ be regulated, $\int f=1$, and $\eta>0$. There exists a regulated $u$ on $[0,1]$ with $\int u=1$, $\|u-f\|_\infty<\eta$ and $M(u)<M(f)$. If $f\ge0$, we can take $u\ge0$. Translation and rescaling give the result for any interval of positive length.

Write $g=f*f$ and $M=\|g\|_\infty>0$. All estimates below are uniform in the convolution variable $t$. Constants may depend on $f,\eta$ and on the fixed auxiliary choices made before the small parameters tend to zero.

### 1. Dilation and repair

For $0<\delta\ll w\ll1$ (meaning $\delta/w\to0$ and $w\to0$), set

$$
F(x)=\frac{1}{1+\delta}f\left(\frac{x}{1+\delta}\right),\qquad
G(t)=(F*F)(t)=\frac{1}{1+\delta}g\left(\frac{t}{1+\delta}\right).
$$

Then $\|G\|_\infty=M/(1+\delta)$. We need to bring the escaping mass back inside and keep the perturbation uniformly small even at interior jumps.

Choose a finite partition on whose open cells the essential oscillation of $f$ is below $\eta/16$. Regulated functions have one-sided limits, up to the choice of a representative. Let $A$ consist of $1$ and the interior partition points at which the two limits differ. For each $a\in A$, reset $F$ to $f$ on $[a,(1+\delta)a)$, then offset this change of mass by a constant on an adjacent interval of length $w$, either $[a-w,a)$ or $[(1+\delta)a,(1+\delta)a+w)$. At $1$ use the left interval. For an interior jump of a nonnegative $f$, choose a side with strictly positive trace. This keeps the density nonnegative for small $\delta$, since the compensating height is $O(\delta/w)$. At $1$ the returned mass is nonnegative in this case. For signed inputs either interior side works. All repair regions are disjoint when $w$ is small enough.

Call the result $p=F+e$, with $e=\sum_{a\in A} e_a$. We have

$$
\int e_a=0,\quad \operatorname{supp} e_a\subset[a-2w,a+2w],\quad
\sum_a\|e_a\|_1\le C\delta,\quad \|e\|_\infty=O(1).
$$

Thus $p$ has mass one on $[0,1]$, and $\|p-f\|_\infty<\eta/3$ for small parameters. Indeed outside the reset intervals the dilation compares values on one cell or across a partition point with matching limits. The scaling factor and compensating heights add $o(1)$.

We claim there is a **fixed finite** set $B$ and a constant $D$ such that

$$
\begin{aligned}
\|p*p-G\|_\infty &\le D\delta,\\
|(p*p-G)(t)| &\le M\delta/8 \quad\text{if }\operatorname{dist}(t,B)>5w .
\end{aligned} \tag{1}
$$

The first bound follows from $2F*e+e*e$ by Young's inequality. For the second, approximate the zero extension of $f$ uniformly up to null sets by a finite step function $s$ with error less than $M/(16(C+1))$. Let $J$ be its breakpoints, chosen in $[0,1]$, and set $B=(A+J)\cup(A+A)$. Away from the indicated neighborhoods, $e*e=0$ and the dilation of $s$ is constant on $t-\operatorname{supp}e_a$ for each $a$. Its convolution with $e_a$ vanishes. The remaining error in $2F*e$ is at most $M\delta/8$.

### 2. A smooth amplitude and a recurrent frequency

Choose a real $\psi\in C_c^\infty(0,1)$ so that $H=\psi*\psi$ satisfies $\|H-g\|_\infty<M/8$. It suffices to approximate $f$ closely in $L^2$, by Cauchy–Schwarz. We may keep the support away from $A$ and the partition points. In the nonnegative case we also require $f\ge c>0$ almost everywhere on an open neighborhood of the support. To see this, approximate from below on a finer finite partition by the essential infima on its cells, discard zero cells and use smooth cutoffs supported inside the remaining cells. The lost $L^2$ mass can be arbitrarily small. In particular, in the nonnegative case $p\ge c/2$ on the support of $\psi$ for sufficiently small parameters.

Fix $\lambda=1/4$ and a large integer $m$ so that $\lambda(m/2-1)M/2>D+M$. Use

$$
K_m(v)=\frac{1}{m}\left|\sum_{j=0}^{m-1}e^{ijv}\right|^2
=1+2\sum_{j=1}^{m-1}(1-j/m)\cos(jv),
$$

$$
h_\omega(x)=2\psi(x)\sum_{j=1}^{m-1}\sqrt{1-j/m}\sin(j\omega x).
$$

There are arbitrarily large $\omega$ such that $K_m(\omega b)>3m/4$ simultaneously for $b\in B$ and

$$
\|f*h_\omega\|_\infty=o(\omega^{-1/2})
$$

along the same sequence. With $\widehat f(\xi)=\int f(x)e^{-i\xi x}\,dx$, put

$$
R(\omega)=\sum_{1\le |j|<m}\int |\widehat f(\xi)|\,|\widehat\psi(\xi-j\omega)|\,d\xi.
$$

By Fourier inversion $\|f*h_\omega\|_\infty\le R(\omega)/(2\pi)$. By Plancherel and Young, $R\in L^2(\mathbb R)$. The frequencies obeying the phase conditions occupy at least a fixed positive fraction of $[T,2T]$ for large $T$. Indeed the orbit $\omega\mapsto(e^{i\omega b})_{b\in B}$ is dense in its compact closure by definition. Finitely many translates of a smaller identity neighborhood by orbit points cover that closure, giving bounded gaps between returns. Each return to this smaller neighborhood gives an interval of fixed positive length in the required neighborhood by uniform continuity. Hence one can choose $\omega\to\infty$ there with $\omega R(\omega)^2\to0$, using the vanishing integral of $R^2$ on the tail.

Take

$$
r=R(\omega)+1/\omega,\qquad \delta=r/\sqrt{\omega},\qquad w=\sqrt{\delta/\omega}.
$$

Then $r^2=o(\delta)$ and $\delta\ll w\ll1/\omega$. Dilate $h_\omega$ just as we dilated $f$, writing $h(x)=h_\omega(x/(1+\delta))/(1+\delta)$. This preserves the convolution estimate under the change of scale. Therefore

$$
\|p*h\|_\infty\le \frac{\|f*h_\omega\|_\infty}{1+\delta}
+\|e\|_1\|h\|_\infty=o(\sqrt\delta).
$$

The support of $h$ stays inside $(0,1)$ and, when required, inside the neighborhood where $p$ is bounded below by a positive constant. Repeated integration by parts gives $\int h=O(\omega^{-2})=o(\sqrt\delta)$.

### 3. Quadratic cancellation

Write $v=\omega t/(1+\delta)$ and $H_\delta(t)=H(t/(1+\delta))/(1+\delta)$. Then

$$
(h*h)(t)=-H_\delta(t)\,[K_m(v)-1]+o(1).
$$

Indeed in each product $\sin(j\omega x)\sin(k\omega(t-x))$ before dilation, the only term constant in $x$ is $-\cos(j\omega t)/2$ when $j=k$. All others contribute $O(1/\omega)$ by integration by parts, uniformly since $\psi(x)\psi(t-x)$ has uniformly bounded derivative in $L^1$. This explains the choice of **sines**.

Set $q=p+\sqrt{\lambda\delta}\,h$. It satisfies the support and sign constraints for small $\delta$, is within $\eta/2$ of $f$, and has integral $1+o(\delta)$. We have

$$
q*q=G+(p*p-G)-\lambda\delta H_\delta\,[K_m(v)-1]+o(\delta). \tag{2}
$$

Where $|G|\le3M/4$, the fixed gap absorbs the $O(\delta)$ terms. Elsewhere $G,H_\delta$ have the same sign, $M/2<|H_\delta|\le9M/8$, and the sign of (2) agrees with $G$. Outside the exceptional neighborhoods, $K_m\ge0$ bounds any increase of the absolute value by at most $(1/8+9/32)M\delta+o(\delta)$, less than the gain from dilation. Inside them $K_m(v)\ge m/2$ for sufficiently large $\omega$, by recurrence and $\omega(w+\delta)\to0$. Our choice of $m$ now absorbs even $D\delta$. Thus $\|q*q\|_\infty\le M-M\delta/2$ for sufficiently large frequencies. Taking $u=q/\int q$ finishes the proof.

### Consequence for near-optimal constructions

Every minimizing sequence with integral one must have total variation tending to infinity. Otherwise a subsequence would have uniformly bounded variation, hence uniformly bounded height by the fixed mean. Compactness of bounded sets of $BV([0,1])$ in $L^1$ gives a further subsequence converging in $L^1$ to a bounded-variation density $f$. Its convolutions converge uniformly because

$$
\|f_j*f_j-f*f\|_\infty\le\|f_j-f\|_1(\|f_j\|_\infty+\|f\|_\infty).
$$

The limit would be a regulated minimizer, a contradiction. This argument allows both growth of the height and increasingly rapid variation at bounded height.

## Other powers and norms

**Endpoint condition.** Write $f^{*k}$ for $k$-fold convolution. Suppose a density minimizes $\|f^{*k}\|_p$ subject to the same mass, interval and sign restrictions, locally in $L^s$. Assume either

- $k\ge2$, $1<p<\infty$, $s=p$, $f\in L^p$, or
- $k\ge3$, $p=\infty$, $s=2$, $f\in L^2$.

Then at **each** endpoint $a$ of the support interval $I$,

$$
\lim_{r\downarrow0}\frac{1}{r}\int_{I\cap[a-r,a+r]}|f(x)|\,dx=+\infty .
$$

In particular no bounded function minimizes these problems. For the proof on $[0,1]$ assume a bounded subsequence of the right endpoint averages. Set $\delta=r/(1-r)$ and dilate as above. Translate the portion of $F$ on $[1,1+\delta]$ left by $\delta$ and add it to $F$ on $[1-\delta,1]$, deleting the exterior portion. This produces an admissible $P$ tending to $f$ in $L^s$. The change $d=P-F$ has integral zero, support in $[1-\delta,1+\delta]$ and $\|d\|_1=O(\delta)$. Expand

$$
P^{*k}-F^{*k}=d*\sum_{j=0}^{k-1}P^{*j}*F^{*(k-1-j)}
$$

with the zeroth power denoting a unit point mass. The sum converges in $L^p$ to $k f^{*(k-1)}$ by Young's inequality, using two $L^2$ factors for $p=\infty$ and $L^1$ convergence for extra factors. Its limit is translation continuous in this norm, including the uniform norm since $L^2*L^2$ consists of uniformly continuous functions. Subtracting the translate by $1$ inside the convolution with $d$ therefore gives $\|P^{*k}-F^{*k}\|_p=o(\delta)$. Dilation alone multiplies the objective by $(1+\delta)^{1/p-1}$, a strict decrease of order $\delta$. Reflection treats the other endpoint.

For $k=2,p=\infty$, the limiting sum is $2f$, which need not be translation continuous in the uniform norm. This is precisely where the oscillation argument was needed. It leaves open whether a bounded, nonregulated optimizer can exist, and does not determine a blow-up exponent or the exact constants.

## Context

[Matolcsi and Vinuesa](https://doi.org/10.1016/j.jmaa.2010.07.030) refuted a proposed extremal shape for the nonnegative peak problem. [AlphaEvolve, Appendix B](https://arxiv.org/abs/2506.13131) used finite step constructions. [White](https://doi.org/10.4153/S0008439523000565) studied the different $L^2$ objective. The arguments here address the regularity of a potential optimizer and the gap forced by a fixed grid. These are research notes, with no claim of priority.
