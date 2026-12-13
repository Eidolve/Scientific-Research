# How far can four diffusion calls take a Gaussian sample?

**A sharp local result and a reversal at finite noise.** For a centered,
whitened variance-preserving diffusion, four evaluations suffice for
endpoint error $O(T^9)$ from the Gaussian start. Within explicit rules
using fixed times and scalar combinations, even $O(T^{10})$ is impossible
in general. Yet the locally optimal stage weights lose to a simpler
interpolation rule in seven of eight finite-interval experiments by point
estimate. Both rules use the same four times and the same final weights.

[Proof and lower-bound construction](proof.md) · [Solver](solver.py) ·
[Full results](results.csv) · [Transfer experiment](transfer.csv)

## Why these four times?

Draw an independent standard Gaussian $G$ and data vector $Z$ with mean
zero and covariance identity. The time variable measures signal amplitude.
The exact flow with marginals $tZ+\sqrt{1-t^2}G$ solves

$$
\frac{dx}{dt}=v(t,x)=
\frac{\mathbb E[Z\mid tZ+\sqrt{1-t^2}G=x]-tx}{1-t^2}.
$$

The posterior mean starts as $tx+O(t^2)$, so the velocity is $t^2 F(t,x)$.
That cancellation changes the integration measure to $s^2 ds$ after
scaling $t=Ts$. Use four [Gauss–Jacobi nodes and weights](https://dlmf.nist.gov/3.5#v)
for that measure on the unit interval. The normalized times are approximately
$0.2041,0.48295,0.7614,0.9515$. The weights integrate every polynomial
of degree at most seven exactly. No four-node quadrature can also integrate
the squared polynomial with those four roots.

A velocity evaluation moves the input of later evaluations. The first
term that records this dependence is an integral over the time triangle
$0<u<s<1$. The **ordered** rule uses its six free stage coefficients to
integrate all six monomials $s^p u^q$ with $p+q\le2$ against
$s^2u^2\,ds\,du$. The lower bound uses two independent Hermite
perturbations of an actual Gaussian density. A component of the flow
records one ordering of those perturbations while killing the reverse
ordering. A polynomial that vanishes at every stage with a predecessor
then exposes the missing moment.

The **interpolate** rule instead fits a polynomial to available values of
$F$ and integrates it up to the next stage, leaving the first stage at the
initial sample. The **frozen** rule evaluates every velocity at the initial
sample. All three share the same terminal quadrature. For the finite-noise
problems below, the interpolation rule is the strongest fixed choice.

~~~python
from solver import generate
samples = generate(velocity, gaussian_noise, end=0.97, calls=4, stages="interpolate")
~~~

Here `velocity(x,t)` returns a batch of velocities, with $t=0$ corresponding
to pure noise. Changing a pretrained model's data coordinates by whitening
also changes its noising path. The formula assumes that the supplied
velocity describes the stated path in those coordinates.

## Paired sampling experiments

The target at $T$ is a Gaussian mixture with one component per real data
point, mean $T Z_i$ and covariance $(1-T^2)I$. Its exact posterior mean
is a softmax-weighted average of the $Z_i$. This isolates numerical error
from neural score error. The posterior costs a dense comparison against
all data points. Direct mixture sampling is cheaper if the goal is only an
unpaired draw. We ask how well an integrator recovers the **particular
deterministic transport from a given noise vector**.

* **Digits** uses the 1,797 samples of [UCI handwritten digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
  bundled with scikit-learn. Keep 12 whitened principal components.
* **WDBC** uses the 569 rows of [UCI Wisconsin features](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
  without labels. Standardize columns and retain 10 whitened principal
  components. Both datasets use population covariance for whitening.
* We used an exploratory run of 80 digit trajectories to examine clocks
  and stage formulas. The table uses 1,536 other Gaussian draws per row,
  shared across methods. Error is root mean squared displacement per
  coordinate from 64-step angular RK4. Changing the reference to 32
  steps moved it by at most 0.00015 RMS over these settings.
* [DDIM](https://arxiv.org/abs/2010.02502) and
  [DPM-Solver++(2M)](https://arxiv.org/abs/2211.01095) use the known mean
  at zero for a free first update, then four posterior calls. RK4 and
  two-step Heun use three nonzero-time calls plus the known zero velocity.
  The comparison column takes the lowest observed RMS among DDIM, DPM++,
  and RK4 on each of three clocks, plus angular Heun. The clocks are
  linear in $t$, $\arcsin t$, and $\operatorname{arctanh}t$.

| Data | $T$ | Ordered | Interpolate | Best comparison | Method and clock |
|---|---:|---:|---:|---:|---|
| Digits | .700 | **.00120** | .00183 | .00893 | RK4, tanh |
| Digits | .900 | .02595 | **.02497** | .06412 | RK4, tanh |
| Digits | .970 | .09352 | **.08175** | .15193 | DPM++ 2M, angle |
| Digits | .995 | .18181 | **.15639** | .29603 | DDIM, angle |
| WDBC | .700 | .02143 | **.01544** | .04452 | RK4, linear |
| WDBC | .900 | .08923 | **.05056** | .17815 | DPM++ 2M, linear |
| WDBC | .970 | .19986 | **.13032** | .28811 | DPM++ 2M, linear |
| WDBC | .995 | .32445 | **.21630** | .43602 | DDIM, linear |

[results.csv](results.csv) reports 1,500-resample paired percentile
intervals for ordered RMS minus each row's RMS. On digits at .995 the
ordered-minus-interpolation interval is $[.02031,.03016]$. On WDBC at
.700 it spans zero. Intervals describe noise draws conditional on these
fixed datasets and are unadjusted for multiple comparisons.

**Why local order is insufficient.** On digits, halving $T$ from .2 to
.1 and then .05 gives ordered RMS errors $2.80\times10^{-9}$,
$3.29\times10^{-12}$ and $5.77\times10^{-15}$. Smaller errors approach
the float64 noise floor. At .995 the ordered method evaluates later
velocities with a large alternating linear combination of early ones.
The last stage multiplies the first velocity by about $3.04T$. This
suggests sensitivity to terms beyond the matched moments. Freezing every
stage gives .603 RMS at .995, so the shared terminal weights alone do
not explain the improvement.

**What the metric misses.** We also compare generated characteristic
functions with the exact mixture on 256 random frequency vectors of
length one or two. On digits at .995 the RMS discrepancy is .02260 for
interpolation, .08332 for angular DDIM, and .02083 for the reference.
At .700 all three of ordered, interpolation and the reference are near
.0230. Finite-sample variation limits this marginal comparison. The paired
gains do not establish a comparable change in perceptual quality.

## Can learned coefficients transfer?

Following the question raised by [Bespoke Solvers](https://arxiv.org/abs/2310.19075),
we fit ten scalar weights while holding the four times fixed. A second
fit keeps terminal weights and the three ordered equations of degree at
most one, leaving three free directions. Both start from the ordered rule.
We fit separately at each $T$ on 256 independent digit trajectories,
using nonlinear least squares and the exact posterior Jacobian from its
conditional covariance. We then freeze the coefficients for both datasets.
This separate experiment uses 32-step angular RK4 throughout.

| $T$ | Digits, 3 free | Digits, 10 free | WDBC, 3 free | WDBC, 10 free |
|---:|---:|---:|---:|---:|
| .700 | .00090 | .00074 | .03955 | .03136 |
| .900 | .02381 | .02187 | .09650 | .16132 |
| .970 | .08156 | .07316 | .14678 | .22403 |
| .995 | .15394 | .13539 | .23207 | .29469 |

At .995, fitting ten weights lowers digit error from .18180 to .13539.
Its transfer error on WDBC is .29469, behind fixed interpolation at .21630.
Retaining the low moments helps transfer in three of four settings.
This leaves a concrete design question about which higher terms can be
learned across distributions. No neural denoiser, large image generator
or perceptual benchmark was run.

## Reproduce

Run in this directory with Python 3.12, NumPy, SciPy, scikit-learn and
threadpoolctl. Inputs come with scikit-learn. No network access is needed.

~~~sh
python orders.py
python experiment.py
python fit.py
~~~

[orders.py](orders.py) measures small-$T$ error. [experiment.py](experiment.py)
regenerates [results.csv](results.csv). [fit.py](fit.py) regenerates
[transfer.csv](transfer.csv), including all fitted coefficients and optimizer
evaluation counts. Training costs one 127-call teacher trajectory per
training seed at each endpoint, plus four posterior evaluations with
covariance propagation per optimizer evaluation. Inference uses four
ordinary posterior means.

The probability-flow construction follows [Song et al.](https://arxiv.org/abs/2011.13456)
and the conditional velocity viewpoint of [Lipman et al.](https://arxiv.org/abs/2210.02747).
The weighted quadrature is classical. The specific result studied here is
the attainable order and its obstruction under causal stage evaluations
for the standardized Gaussian path.
