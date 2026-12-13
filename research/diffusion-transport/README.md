# What can four diffusion queries resolve at the data endpoint?

The [local four-call rule](../learning-dynamics/) starts from a Gaussian
and minimizes error order as the signal amplitude $T$ tends to zero.
Here **$T$ can reach one**. We make a different approximation, taking a
small perturbation of the data density around a Gaussian, and solve the
resulting worst-case problem across every spatial frequency.

The two limits lead to different query times. At $T=1$ the four times move
from $(.2041,.4830,.7614,.9515)$ to
**$(.6633,.9328,.9919,.9996)$**. This cuts worst-case first-order
error by a factor of 11.2. The improvement survives a controlled test of
fine spatial structure. It reverses on some strongly multimodal targets.

[Complete proof](proof.md) · [Rational bounds and schedules](schedules.csv) ·
[Controlled experiment](oscillatory.csv) · [Real-data mixtures](nonlinear.csv)

## A sharp law for the number of calls

Write $G$ for standard Gaussian noise and let $Z$ have density
$1+\epsilon h$ relative to that same Gaussian, with $h$ preserving the
normalization, mean and covariance. Follow the probability flow for
$tZ+\sqrt{1-t^2}G$. We measure the derivative at $\epsilon=0$ of the
transport error, taking its size per unit amplitude in each direction
with $\|h\|_2\le1$. The two errors considered are the RMS displacement
for paired initial draws and the quadratic Wasserstein distance $W_2$
between the final laws. In this paragraph RMS uses Euclidean norms per
sample, without dividing by dimension.

**Result.** For either metric, among the explicit rules specified in
[the proof](proof.md), the minimum achievable first-order risk in the
sense of an infimum satisfies

$$
E_k(1)=\exp\left(-\pi\sqrt k+O(\log k)\right).
$$

Thus the leading call count for tolerance $\delta$ is
$\log^2(1/\delta)/\pi^2$. The constant is independent of dimension.
The same law holds with signed matrix coefficients or positive scalar
coefficients. With the stronger constraint
$\sum_{n\ge3} n^{2s}\|h_n\|_2^2\le1$ on Hermite components,
$0\le s\le1/2$, the exponent becomes $-\pi\sqrt{(1+2s)k}$ up to
the same logarithmic remainder. These are asymptotic results for
density response. They do not give the number of calls needed to sample
an arbitrary non-Gaussian model.

### How the frequency dependence appears

A Hermite perturbation of degree $n$ survives the Gaussian corruption
with amplitude $t^n$. Its velocity response scales as $t^{n-1}$, and
taking its gradient costs a factor $\sqrt n$ in Gaussian RMS. The
unperturbed velocity vanishes everywhere. Hence an earlier evaluation
can change a later velocity only at second order in $\epsilon$.
The entire minimax problem at first order reduces to approximating a
sequence by a short sum of exponentials,

$$
E_k(T)=\inf_{t_i\in[0,T],\ b_i\in\mathbb R}
\sup_{n=3,4,\ldots}\sqrt n
\left|\frac{T^n}{n}-\sum_{i=1}^k b_i t_i^{n-1}\right|.
$$

The restriction to degrees $n\ge3$ follows from standardization.
Changing query positions using previous velocities cannot fix a missed
high-degree component at this order. Querying all four velocities at the
same starting sample already attains the optimal first-order performance
with the appropriate times and weights.

The classical [Braess–Hackbusch problem](https://doi.org/10.1093/imanum/dri015)
approximates $1/x$ with uniform error on a continuous half-line. The
[December 2026 abstract by Moya](https://aixiv.online/abs/2612.02979)
describes parabolic quadrature and Cauchy matrix bounds for that problem.
We adapt those ideas to the weighted, integer spectrum here.
The proof constructs a positive rule by contour integration and a
matching lower bound using only integer sums of pairs of sample indices.
The arithmetic rounding step matters because a lower bound over all real
frequencies would leave the discrete question open.

## Four calls, bounded to 30 decimal places

Nine increasing degrees with alternating signed error give a global
lower bound. A better rule would require a difference of eight
exponentials to switch sign eight times. Evaluating the candidate with
integer interval arithmetic gives the other side. For example,

$$
0.008161302101075317012572552987
\le E_4(1)\le
0.008161302101075317012572552988.
$$

The active degrees are $3,4,9,20,51,143,462,1993,11999$.
The [five schedules](schedules.csv) give actual times and direct
velocity weights, already scaled to each $T$. The middle column below
is from the integer bounds. The Jacobi column uses a numerical scan of
the same weighted errors.

| $T$ | Four-call minimax risk | Local Jacobi rule | Ratio |
|---:|---:|---:|---:|
| .700 | $1.987\times10^{-7}$ | $3.779\times10^{-6}$ | 19.0 |
| .900 | $1.806\times10^{-5}$ | $9.939\times10^{-4}$ | 55.0 |
| .970 | .00021267 | .014472 | 68.0 |
| .995 | .00142165 | .060934 | 42.9 |
| 1 | .00816130 | .091518 | 11.2 |

For a direct parallel implementation, compute
$z+\sum_i b_i v(t_i,z)$. The sequential implementation in
[experiment.py](experiment.py) uses the preceding calls to estimate each
intermediate state. For that partial interval it minimizes the same
weighted errors with the already fixed earlier times on a finite set of
degrees. These stage estimates are a design choice. The rigorous
enclosures concern the endpoint response.

## Does this predict nonlinear generation?

### Controlled frequencies with a known transport

For a one-dimensional target, use the standardized perturbation

$$
h(x)=\cos(\omega x)-e^{-\omega^2/2}
-\omega^2 e^{(1-\omega^2)/2}(\cos x-e^{-1/2}).
$$

The second cosine cancels the variance shift. All tested densities are
positive. This smooth bounded example also has bounded derivatives, so
the first-variation calculation applies directly. In one dimension the
exact probability flow is increasing, hence equals the quantile map.
[oscillatory.py](oscillatory.py) integrates the modulated Gaussian CDF
using the complex complementary error function and inverts it by bisection.
The reference is independent of any ODE solver.

At $T=1$, $\epsilon=.4$, the paired RMS errors are

| Frequency | True RMS motion | Sequential minimax | Parallel minimax | Local interpolation |
|---:|---:|---:|---:|---:|
| 3 | .097173 | .002907 | .010562 | .003160 |
| 6 | .047849 | .001815 | .005060 | .012996 |
| 10 | .028432 | .002134 | .003387 | .025676 |
| 16 | .017713 | .001023 | .002092 | .017711 |
| 45 | .006287 | .002553 | .002553 | .006287 |
| 108 | .002619 | .002313 | .002313 | .002619 |

At frequency 16 the local rule barely moves, while the sequential
minimax error is 5.8% of the true motion. At 108 even the new rule misses
most of the displacement. A small absolute worst-case error can coexist
with large relative error on sufficiently fine structure. Doubling the
Gaussian integration grid from 12,000 to 24,000 points over $[-9,9]$
changes the tabulated errors by less than $10^{-15}$. The
[full sweep](oscillatory.csv) also contains amplitude .02, including
a loss at frequency 3 against the local rules.

### Empirical mixtures

We used the same two whitened empirical distributions as the
[previous study](../learning-dynamics/), with 1,536 fresh initial
draws per setting and 32-step angular RK4 as reference. Each solver
gets four exact posterior means. Error here is paired RMS **per
coordinate**, matching the earlier experiment.

| Dataset | $T$ | Minimax | Local interpolation | Ordered local rule | Residual interpolation |
|---|---:|---:|---:|---:|---:|
| Digits | .700 | .00129 | .00174 | .00109 | .00176 |
| Digits | .900 | .01964 | .02482 | .02594 | .02712 |
| Digits | .970 | .07108 | .07960 | .09195 | .08221 |
| Digits | .995 | .17052 | .15082 | .17746 | .15907 |
| WDBC | .700 | .01237 | .01057 | .01569 | .01112 |
| WDBC | .900 | .09727 | .03762 | .07440 | .04570 |
| WDBC | .970 | .20463 | .10997 | .15703 | .14828 |
| WDBC | .995 | .32276 | .19449 | .25944 | .25733 |

The residual comparison uses $\sigma_t=\sqrt{1-t^2}$ and the exact
identity $d[(x-z)/\sigma_t]/dt=(m_t-tz)/\sigma_t^3$, where $m_t$
is the posterior data mean. It interpolates $(m_t-tz)/t^2$ at earlier
nodes and integrates against $t^2/\sigma_t^3$. We chose its nodes from
the measure $t^2/\sigma_t$ after exploratory simulations. It is a
comparison for terminal contraction. All design exploration used
different noise draws from the table.

At .97 the minimax rule improves digit RMS by 10.7% while increasing WDBC
RMS by 86.1%. For minimax minus local interpolation the paired 95%
bootstrap intervals are $[-.01477,-.00202]$ and $[.05137,.13841]$.
[All intervals](nonlinear.csv) use 1,200 resamples of noise draws.
The data distributions are fixed across resamples.

This reversal isolates a limit of the theorem. A finite empirical target
is singular relative to a Gaussian. Even when its noisy marginal has a
smooth density, the trajectories need not be close to stationary.
The first-order risk ignores precisely how the model responds at the
displaced intermediate states. Ranking schedules for nonlinear
generation by that risk alone fails on these data.

## Relation to learned samplers and reproduction

[LEAP](https://arxiv.org/abs/2610.25918) fits linear extrapolations to
teacher trajectories. [SpanLift](https://arxiv.org/abs/2606.08672)
learns a spatial operator for residuals outside the scalar span. Our
question is when extra spatial degrees of freedom and stage feedback
can first affect the answer. At a stationary Gaussian base the worst-case
linear response remains unchanged even with sample-independent matrix
coefficients. Learned, sample-dependent operators and finite perturbations
can behave differently. No large neural denoiser or perceptual benchmark
was run.

Keep the sibling [learning-dynamics](../learning-dynamics/) folder.
Use Python 3.12 with NumPy, SciPy, mpmath, scikit-learn and threadpoolctl.
Run in this directory.

~~~sh
python minimax.py
python oscillatory.py
python experiment.py
~~~

[minimax.py](minimax.py) refines the candidate alternating modes and
proves both inequalities for every listed interval using integer
arithmetic. The two experiments load these times and weights. The
empirical experiment reads only the bundled scikit-learn data.
