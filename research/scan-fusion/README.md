# Two scan directions, one prediction

**How much can a model save by adding two feature products that see different input partitions?** A scalar predictor is the sum of an inner product across a horizontal cut and an inner product across a vertical cut. Each side can learn arbitrary features from its own inputs. For independent pair interactions we obtain a sharp region of feasible widths at fixed relative prediction error. The controlling variables are the **entropies of squared singular values** and which endpoints each cut separates.

For two identical crossing factors with spectral entropy $h$ bits, one cut alone needs $2^{2nh+o(n)}$ coordinates for $n$ independent replicas. The best common width with both cuts is $2^{\sqrt2 nh+o(n)}$. Every fixed nonzero target correlation has the same threshold. But exploiting the exponent gap requires exponentially large terms that cancel. With independent mean-one gains of fixed positive variance, the threshold for beating the zero predictor by a nonvanishing amount reverts to $2h$.

| Result | Scope |
|---|---|
| [Width region and proof](theory.md) | Two arbitrary cuts, any fixed set of independent pair kernels with finite alphabets, nonuniform input laws |
| [Reliability, rare modes and noise](reliability.md) | Exact squared-error exponent with subexponential width slack, strong converse, optimal limiting risk for every fixed gain covariance |
| [Finite construction on handwriting](experiment.md) | A 535-coordinate realization of a 1,024-product kernel truncation, tested on a writer-disjoint split |
| [Numerical rates](rates.py) · [Experiment](digits.py) | Reproduce the calculations |

## Why this is a question about scans

Take an even $s\times s$ grid of independent fair bits. Pair each site with the site obtained by a half-turn. The target is the product of $(-1)^{xy}$ over these pairs. The score tests a global interaction and has unit magnitude on every input. This is a controlled problem about nonlocal computation.

A row-major recurrence passes through a state after the top half. If the state transitions are linear in that state with arbitrary token-dependent matrices, and the final readout is linear, a state of dimension $r$ gives a sum of at most $r$ products of a top function and a bottom function. Arbitrary position dependence is allowed. Affine transitions require one extra constant coordinate. For arbitrary deterministic transitions with $r$ discrete states the indicator expansion gives the same rank bound, now with $r$ counting states. The cut matters even if each half can do unlimited local computation. Running backwards exchanges the two factors. Summing multiple branches adds their cut ranks.

Use the same reasoning for column scans. Of the half-turn pairs, $s^2/4$ cross both cuts in each of the two possible orientations. Every pair matrix has two equal singular values under the uniform measure. Hence **any additive combination of the two types of scans** with cosine at least a fixed $\gamma>0$ needs maximum aggregate cut dimension at least

$$
2^{s^2/(2\sqrt2)-o(s^2)}.
$$

The exponent is tight for arbitrary half-image encoders. It is a lower bound for sequential encoders, which may pay more at earlier or later boundaries. On this problem any *single* matrix flattening argument based on the maximum ranks of individual products can be weak. For instance each of the two half-image cuts is crossed by every pair, yet a single unrestricted term of the other route can attain full matrix rank across it.

**Finite scale.** At cosine .8 the [calculation](rates.py) gives $\log_2$ maximum aggregate rank greater than 71, 325 and 1,377 at side lengths 16, 32 and 64. At 32, this is more than 325 **bits of discrete state** for a single finite-state branch per direction, or more than $2^{325}$ **linear coordinates** in one of the two orientations. A binary-valued score with at least 90% accuracy has cosine at least .8. Thresholding an unconstrained real score does not give that implication.

To reproduce the bound, transform each pair to a scaled identity by a local orthogonal Walsh transform. Put the two diagonal families at opposite ends of perpendicular unit-radius diameters. For $b=s^2/4$ the target price is $4b$ and hull width is $W=2\sqrt2$. The auxiliary centers for either cut are distance $t$ from the origin toward the midpoints of opposing edges. Use $0<t\le 1/\sqrt{2}$ so that the centers are in the hull. The arithmetic **Correlation with shared labels** theorem costs $W\log_2(\gamma^{-2})$ for absolute cosine $\gamma$. Adding the two routes costs at most $W$. Each of the $4b$ terminal wires has length $\sqrt{1+t^2-\sqrt2\,t}$. Thus

$$
\log_2 \max(r_H,r_V)\ \ge\
\frac{4b(1-\sqrt{1+t^2-\sqrt2\,t})-W[1+\log_2(\gamma^{-2})]}{2t}.
$$

Each tested $t$ gives a lower bound. For instance $s=32$, $\gamma=.8$ and $t=.1234$ give a lower bound above 325.93. The direct correlation theorem improves the bound from 305 bits obtained by averaging the score to relative error $1/6$ before applying the modular approximation inequality. The improvement concerns the finite penalty. Both arguments give the same limiting exponent.

**Change the route.** A single scan visiting the two members of each pair consecutively needs only a running sign and the first bit of the pending pair. A separate spatial permutation can also align opposite pixels before combining them. The exponential cost comes from requiring additive fusion *after* the two selected cuts. Exchanging information between paths earlier or multiplying their outputs changes the class.

[VMamba](https://arxiv.org/abs/2401.10166) motivates the row and column orders. Its stacked network mixes information between scans and includes nonlinear processing. This theorem concerns an isolated computation satisfying the stated split. It gives no width lower bound for the full VMamba architecture.

## The mathematical transfer

* [OpenAI, Euclidean geometry in the asymptotic spectrum of tensors](https://github.com/openai/math/tree/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026), [Euclidean prices](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/build/intro.tex) and [shifted crossing](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/build/curvature.tex). The first controls the sum of two incompatible factorizations. The second builds them with unequal widths. Its integral construction builds on [Anthropic's crossing](https://github.com/anthropics/formal-math/tree/main/eth) and [Khoruzhii's work](https://lemmata.iol.berlin/crossing-decomposition).
* [OpenAI, Arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex), theorems **Modular approximation of shared labels** and **Correlation with shared labels**. We use the arbitrary-real-tensor clause with zero modular term. Centering every pair at the origin makes the excess term vanish. The direct correlation form gives the tighter finite-size calculation. The [integer output study](../arithmetic-networks/) examines the genuinely modular case separately.
* [Sra, Euclidean Tensor Prices and Sharp Multiquadratic Composition Bounds](https://hexagonmath.org/pdf/2611.01066v1), Sections 1–3. The two auxiliary centers and the exact $\sqrt2$ crossing exponent are precedents. The generalization here uses input-weighted spectra, exclusive as well as shared interactions, fixed correlation and an error exponent. [Hayashi et al.](https://arxiv.org/abs/quant-ph/0206097) use spectral types for entanglement concentration. Our width constraint concerns the sum of two different matrix ranks.
* The [earlier finite noise study](../crossing-noise/) studies a specific width split at finite dimension. Here a separate stability calculation covers nonflat spectra in the many-copy regime.

The claims depend on the cited mathematical inputs. The asymptotic construction controls ranks. Its coefficients and runtime can be very large. The finite experiment uses an explicit elementary identity that can be evaluated without constructing the asymptotic decomposition.
