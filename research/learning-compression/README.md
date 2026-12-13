# Exact exchange for compressing a kernel learner to real examples

**Can a learner discard an early choice without retraining on every alternative?** We derive a way to score all $m(n-m)$ replacements of a size-$m$ training subset exactly for multi-output kernel ridge regression. It needs two diagonal vectors, two sets of active columns and two residual arrays. With $r$ explicit features the cost per search step including the update is $O(n(r+m+c)+cm(n-m))$ for $c$ outputs, with no full Gram matrix. No approximation to the retraining loss is required.

On the [UCI optical digits](https://doi.org/10.24432/C50P49) split, a **2,671-byte** payload retaining 100 of 3,823 labeled images classifies **1,727 of 1,797** images by different writers correctly. The full model gets 1,773. The subset has the lowest held-out squared error among the six subset methods at all three budgets. At 30 and 100 examples, a first-order selection rule classifies three more images correctly. The choice of loss matters.

[Run the released classifiers](digits.py) · [Selection algorithm](exchange.py) · [Direct comparison to refits](direct.py) · [Official split](official.csv) · [Five-fold results](folds.csv)

## 1. What is compressed?

[Cai et al., Theorem 1.1](https://arxiv.org/abs/2611.25011) bound the number of retained examples and side bits for binary VC classes. Their construction separates the representation size question from the computational cost of finding a representation. Here we fix a decoder and ask a different, computational question. Given $n$ labeled examples, keep $m$ **unaltered** examples, with their original class labels and unit weights. The decoder fits a specified kernel ridge model to this subset. We allow training errors and multiclass labels. We give no distribution-free sample compression bound.

Write $K$ for a positive semidefinite training Gram matrix, $Y$ for an $n\times c$ target matrix, and $S$ for the selected indices. Fix $\lambda>0$. Selection minimizes the full training error of the subset fit,

$$
L(S)=\|E\|_F^2,\quad
E=Y-K_{:S}(K_{SS}+\lambda I)^{-1}Y_S,\quad |S|=m.
$$

This is a discrete specialization of [bilevel data summarization](https://www.jmlr.org/papers/v25/21-1132.html). That work describes first-order selection through implicit gradients. [Zhou et al.](https://proceedings.mlr.press/v162/zhou22h.html) learn a sampling distribution to revise greedy choices. [Kernel dataset distillation](https://proceedings.neurips.cc/paper_files/paper/2024/hash/a1c716638d9b618a1a40a96f473c8250-Abstract-Conference.html) also permits constructed examples. We keep the discrete representation fixed and evaluate all paired finite changes. The central computational step is maintaining only the columns of a squared matrix touched by future exchanges. The underpinning inverse update is standard. We make no claim of priority for the ingredients or of global optimality.

## 2. The retraining identity

Define

$$
H=K-K_{:S}(K_{SS}+\lambda I)^{-1}K_{S:},\qquad
U=HE,\qquad G=H^2 .
$$

For an insertion use $I=(j)$ and $B=(\lambda)$. For an exchange use $I=(i,j)$, $i\in S$, $j\notin S$, and $B=\operatorname{diag}(-\lambda,\lambda)$. Put

$$
D=H_{:I},\qquad C=(B+H_{II})^{-1},\qquad P=C E_I.
$$

**Claim.** After the edit, $E'=E-DP$, $H'=H-DCD^\top$, and the exact reduction of the full squared error is

$$
\boxed{L(S)-L(S')=2\langle U_I,P\rangle_F-\langle P,G_{II}P\rangle_F.}
$$

**Proof.** Factor $K=XX^\top$ and put $M=(I_r+X_S^\top X_S/\lambda)^{-1}$. Here $I_r$ denotes the identity. The ridge solution is $W=M X_S^\top Y_S/\lambda$, $E=Y-XW$ and $H=XMX^\top$. The new inverse precision is $(M^{-1}+X_I^\top B^{-1}X_I)^{-1}$. Both precisions are positive definite because they are identity plus the feature covariance of a subset divided by $\lambda$. The determinant lemma therefore makes $B+H_{II}$ nonsingular, even on removal. Woodbury gives $M'=M-MX_I^\top C X_I M$. Subtracting the normal equations gives $W'-W=M X_I^\top C E_I$. These identities imply the residual and kernel updates. Expand $\|E-DP\|_F^2$ using $D^\top E=U_I$ and $D^\top D=G_{II}$.

For a single insertion, the gain is

$$
\frac{2 E_j\cdot U_j}{\lambda+H_{jj}}
-\frac{G_{jj}\|E_j\|^2}{(\lambda+H_{jj})^2}.
$$

The derivative at zero weight is $2 E_j\cdot U_j/\lambda$ for the reduction. It drops the finite denominators and the penalty for the size of the prediction update. Even exact insertion can leave the wrong example in the subset once later examples are added.

## 3. Keeping exchanges cheap

Every proposed exchange uses only the diagonals and active columns of $H,G$, plus the rows of $E,U$. The cross entries in the two-by-two blocks couple removal to insertion. The implementation expands these inverses into arrays across all pairs. It then accepts the largest positive reduction.

For the accepted edit set $A=DC$, $V=HD$, $T=D^\top D$ and $J=V-AT/2$. Direct expansion gives

$$
G'=G-JA^\top-AJ^\top,\qquad
U'=U-VP-A(U_I-TP).
$$

Before updating the active columns of $G$, replace the departing column by $V_{:\!,\mathrm{last}}=G_{:j}$. Then apply the rank-two terms restricted to the new active set and to the diagonal. The other columns are never needed. This avoids forming $H^2$ at initialization or refreshing an entire square of a matrix at every step.

With explicit features store $Z=XM$, so $H=ZX^\top$, $D=ZX_I^\top$, $V=Z(X^\top D)$ and $Z'=Z-AZ_I$. Update the active columns and diagonal of $H$ in the same way via $H'=H-AD^\top$. Initially $Z=X$ and $G_{ii}$ is the row dot product of $X(X^\top X)$ and $X$. All operations are exact in real arithmetic.

| Implementation | Initialization after receiving input | One full search and accepted exchange | Storage |
|---|---:|---:|---:|
| Dense $K$ | $O(n^2c)$ | $O(n^2+nc+cm(n-m))$ | $O(n^2+nc)$ |
| Explicit $X$ with $r$ columns | $O(nr^2+nrc)$ | $O(n(r+m+c)+cm(n-m))$ | $O(n(r+m+c)+r^2)$ |

An insertion has the same update costs and an $O(nc)$ scan. For an explicit representation with $r$ comparable to $n$, the advantage can disappear. All-pairs scanning is still expensive when $m$ is large.

**Numerical comparison.** [direct.py](direct.py) uses the first 512 digit images with a linear kernel and 30 retained examples after five exchanges. We compared all 14,460 possible replacements against solving every ridge system afresh. Both methods found the same best pair as the refits. Times are for scoring all candidates from the current state on one CPU thread, excluding initial construction and acceptance. They do not measure end-to-end training speedups.

| Scorer | Time per complete scan | Maximum absolute error in gain |
|---|---:|---:|
| Direct refits | 3.030 s | reference |
| One downdate per removal, then vectorized insertions | 90.19 ms | $3.98\times10^{-13}$ |
| Active columns, dense | 0.760 ms | $3.29\times10^{-11}$ |
| Active columns, feature space | 0.765 ms | $1.39\times10^{-11}$ |

The direct time is one pass. The other times are medians of 5, 100 and 100 scans respectively. Accumulated rounding explains why exact algebra need not give identical floating-point scores.

## 4. Different writers at deployment

The official split has 30 training writers and 13 other test writers. Each input is an $8\times8$ array of block counts. We normalize each row to unit Euclidean norm, set $K(x,z)=\exp(-1.5\|x-z\|^2)$ and $\lambda=0.1$. Targets are one-hot labels minus $1/c$ in each coordinate. Decoding uses the largest output. The same kernel, coefficients and label coding apply at every budget. No test label enters subset selection.

Each cell reports **accuracy in percent / mean summed squared error per test example**. The latter averages squared Euclidean distances to the centered class targets, with no softmax.

| Selection | 10 rows | 30 rows | 100 rows |
|---|---:|---:|---:|
| Balanced random | 64.66 / .5855 | 80.41 / .3951 | 89.48 / .2595 |
| Class k-means exemplars | 86.64 / .4030 | 91.21 / .2855 | 94.44 / .2067 |
| Class kernel herding | 85.75 / .4031 | 89.87 / .2959 | 94.49 / .2000 |
| Infinitesimal forward | 85.09 / .4257 | **91.99** / .3001 | **96.27** / .1789 |
| Exact forward | 79.35 / .4973 | 90.54 / .3032 | 94.94 / .1898 |
| Exact exchange | **87.81 / .3970** | 91.82 / **.2735** | 96.10 / **.1611** |
| All 3,823 rows | 98.66 / .0720 | 98.66 / .0720 | 98.66 / .0720 |

The first three methods allocate equally across classes. K-means uses ten starts and selects the real example closest to each cluster center. Herding greedily matches the class kernel mean without replacement. Infinitesimal forward follows the derivative in Section 2, with unit weights after insertion. This is a matched first-order baseline, not a reproduction of a general bilevel training package. Exact exchange starts from exact forward at each budget and reaches a strict one-exchange optimum after 14, 26 and 93 moves. The 100-row exchange phase took about 5.7 seconds here, excluding the Gram matrix and forward pass. This is extra work at compression time.

The compressed data are [three independent classifiers](digits.json) with **302, 842 and 2,671 bytes** respectively. Each row has 64 original counts and one original label, represented by 65 unsigned bytes. We used zlib level 9 on the concatenated rows for each classifier. The same encoding takes 96,697 bytes for all 3,823 training rows. The 100-row payload is 36.2 times smaller. These counts exclude the JSON and base64 transport, the fixed decoder, and temporary memory while solving the ridge system. They describe labeled data storage, not the minimum size of a general classifier.

## 5. How often does exchange help?

We also ran five-fold splits on all four classification datasets bundled with scikit-learn below. Digits here uses the 1,797 rows of the official test partition, so this experiment and Section 4 overlap. The contiguous folds keep the file order and make no assumption about writer identities. Other splits are stratified with shuffle seed 417. For tabular data the training fold supplies feature means and scales, shared across methods, and the RBF exponent coefficient is $1/d$ for $d$ features. Those models also need the preprocessing statistics at deployment.

| Data | Row budgets | Exact forward accuracy | Exact exchange accuracy | All training rows |
|---|---:|---:|---:|---:|
| Digits, shuffled | 10 / 30 / 100 | 79.19 / 92.32 / 96.77 | 87.81 / 94.49 / 97.89 | 99.05 |
| Digits, contiguous | 10 / 30 / 100 | 77.24 / 88.98 / 94.88 | 85.42 / 90.65 / 95.21 | 97.50 |
| Breast cancer | 2 / 6 / 20 | 93.50 / 94.02 / 95.43 | 94.38 / 96.13 / 97.01 | 97.36 |
| Wine | 3 / 9 / 30 | 94.38 / 96.07 / 96.63 | 94.38 / 96.63 / 97.75 | 97.19 |
| Iris | 3 / 9 / 30 | 86.67 / 97.33 / 94.67 | 94.67 / 95.33 / 94.67 | 95.33 |

Percentages pool out-of-fold predictions. Compared with exact forward, exchange decreased test squared error in 69 of 75 fold-budget comparisons. Accuracy improved in 46, tied in 19 and fell in 10. These are descriptive counts, with correlated folds and budgets. The strongest evidence is for better squared-loss compression in this specific model class. Selection on full training targets can overfit, local search can stop at a poor subset, and these results do not establish transfer to other decoders.

## Reproduction

From this directory, with NumPy, SciPy, scikit-learn and threadpoolctl installed, run the following commands. We used NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Only the final command requires the additional UCI training file.

```sh
python digits.py
python direct.py
python benchmark.py
python official.py /path/to/optdigits.tra
```

To use the released predictor with an array of 64 block counts per row, only NumPy is required.

```python
from digits import classifier

predict = classifier(size=100)
labels = predict(images)
```

**Data credit.** E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The released payloads select, reorder and compress rows from the training partition. The run used this [mirror](https://github.com/mctripp10/neural-network-handwritten-digit-recognition/tree/HEAD/data) of the UCI training file and scikit-learn's copy of the test partition.
