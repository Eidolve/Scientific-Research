# A bounded-energy construction for a truncated product kernel

The exponential rate result allows large cancellations. Here is a different construction giving **nearly half the feature products** on a finite spectral truncation with bounded component energy in the product model. The elementary square identity is the same as the dot and exterior product used in [our earlier work](../crossing-noise/). The change is to keep an irregular set of important spectral pairs and compress its diagonal correction by the rank of its mask.

## 1. A ragged set of modes

Let $s_1\ge\cdots\ge s_d>0$ be singular values of a pair kernel. Take two copies of that kernel. Absorb $\sqrt{s_i}$ into each endpoint feature so that $x_i z_i$ and $y_i w_i$ already include their singular values. Keep every pair in a symmetric set $S$ defined by $s_i s_j\ge\tau$, including all ties. This gives $r=|S|$ terms in

$$
T_S=\sum_{(i,j)\in S} x_i y_j z_i w_j.
$$

In the independent input model with the corresponding singular functions these are leading modes of the ordinary cut SVD. Let $\ell_i$ be row length and $d_0$ the number of diagonal entries retained. Define

$$
U=\sum_{l\in\{\ell_i:\ell_i>0\}}
\left(\sum_{i:\ell_i=l} x_i y_i\right)
\left(\sum_{j\le l} z_j w_j\right),
$$

$$
V=\sum_{\substack{i<j\\(i,j)\in S}}
(x_i w_j-x_j w_i)(z_i y_j-z_j y_i).
$$

Then $T_S=U+V$. In $U$ the coefficient mask for $x_i y_i z_j w_j$ is exactly the indicator of $S$. Each unordered off-diagonal pair in $V$ cancels the two corresponding cross terms in $U$ and supplies the desired two terms. Diagonal entries are already correct. This proof is pointwise, so it survives dependent inputs.

The positive-length rows are nested prefixes. The number $m$ of distinct lengths is the rank of the indicator matrix, since distinct positive prefixes are linearly independent. We have $m(m+1)/2\le r$ and the two cuts use exactly

$$
m+(r-d_0)/2\le r/2+\sqrt{2r}
$$

feature products. In the independent spectral model, interchange $y$ and $z$ in $T_S$ to get $U$, preserving the norm. Orthogonality gives $\langle T_S,U\rangle=\sum_{(i,i)\in S}s_i^4\ge0$. Hence $\|U\|^2+\|V\|^2\le3\|T_S\|^2$. This constant-factor saving costs no exponentially growing cancellation. The formula controls the number of terms across the specified cuts. Constructing the features, reading them and storing the two half representations have separate costs.

## 2. A prediction task with dependent patches

Use the [UCI Optical Recognition of Handwritten Digits dataset](https://doi.org/10.24432/C50P49), 3,823 training and 1,797 test images from different writers. Normalize each **whole image** to unit length, then give the encoders its top and bottom 32 pixels. A raw patch encoder would also need the image norm. Use the full-image similarity $K(I,J)=\exp(-1.5\|I-J\|^2)$. It factors into Gaussian similarities of corresponding halves. Predict by the label of the most similar training image.

Use a shared [Nyström](https://papers.nips.cc/paper_files/paper/2000/hash/19de10adbaa1b2ee13f77f679fa1483a-Abstract.html) map for the two patch positions. Sample 1,024 training patches, keep the leading 128 landmark eigenvectors and multiply by the kernel to landmarks times the inverse square roots of eigenvalues. Order product modes by landmark eigenvalue products. The ordinary product baseline uses the same feature map and takes as many leading pairs as the **combined** two-cut budget. The joint baseline samples 1,024 whole training images as landmarks and keeps that budget of full-image modes. Both landmark sets are chosen once with seed 238. The joint map sees correlations between halves. All methods use training features without test labels. The number of landmarks is equal, but the input dimension and feature evaluation work differ.

Each cell below gives relative Frobenius error against the full $1,797\times3,823$ kernel and the number of correct classifications. The exact Gaussian kernel gets **1,756** correct.

| Total width | Retained pairs | Two cuts | Product, one cut | Joint Nyström |
|---:|---:|---:|---:|---:|
| 10 | 17 | .07850 / 1,603 | .12587 / 1,386 | .07508 / 1,581 |
| 18 | 32 | .05574 / 1,702 | .07592 / 1,628 | .04538 / 1,668 |
| 37 | 64 | .03635 / 1,728 | .05126 / 1,715 | .02444 / 1,720 |
| 69 | 128 | .02049 / 1,739 | .03439 / 1,728 | .01391 / 1,729 |
| 139 | 257 | .01196 / 1,749 | .01940 / 1,741 | .00749 / 1,747 |
| 270 | 513 | .00673 / 1,751 | .01149 / 1,749 | .00440 / 1,746 |
| 535 | 1,024 | .00407 / 1,752 | .00650 / 1,751 | .00280 / 1,747 |

[Eight operating points](digits.csv) include width 6, where the joint map leads on both metrics. The lower scalar error of the joint map on every budget shows why the independent spectral assumption matters. More correct predictions at several budgets do not establish general superiority. These are descriptive comparisons on one test split and one landmark draw.

**Cost of the second pairing.** For all kernel matrices the code uses the pointwise identity to evaluate $T_S$ efficiently and recovers $V=T_S-U$ to measure energy. For 2,048 paired examples per budget it also evaluates both routed feature lists explicitly. The maximum discrepancy from direct evaluation was below $2.8\times10^{-15}$. At width 535 these two routes used 31 and 504 products. On the paired examples, after extracting patch features, explicit evaluation cost 14.1 microseconds per pair versus 18.3 for the uncompressed 1,024-product list. But allowing a final multiplication of two unrestricted 128-term patch similarities took about **0.27 microseconds** and evaluated a different, untruncated product of the two patch maps. Timing uses the median of five calls after one warmup, single-threaded NumPy on a shared CPU.

The vertical branch also mixes query patches with candidate patches, so it cannot precompute a separate embedding per gallery image. A conventional vector-search service may prefer the joint map. The benefit here is a finite construction under a specific routing constraint. The numbers do not imply a gain in end-to-end retrieval latency.

## Reproduce

Install NumPy, SciPy, scikit-learn and threadpoolctl. Use the original UCI `optdigits.tra`, also used by [the data selection experiment](../learning-compression/). The test split is distributed with scikit-learn.

~~~sh
python3 digits.py /path/to/optdigits.tra
python3 rates.py
~~~

Data credit goes to E. Alpaydin and C. Kaynak, UCI, 1998, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [model and proof](theory.md) assume product inputs only where stated.
