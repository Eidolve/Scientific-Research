# Which predictions are worth a bit of recurrent memory?

A cut rank tells us how much memory a sequence predictor needs to preserve **every** dependency. It can give a poor picture of what happens below that budget. Two 256-bit sources below have identical ranks at every prefix cut. With one bit of recurrent state their optimal expected log losses are **129 and 192 bits**. Even the full list of prefix ranks misses a gap that grows linearly with sequence length.

We give an exact weighted memory–loss frontier for uniform affine codes, including nonlinear recurrent predictors. For text we use a different, tractable family of predictors. A graph cut selects a set of contexts that a finite-state machine can actually update from a single index. The [included model](student.bin) has 9,550 states and yields **2.54305 bits per character** on held-out Tiny Shakespeare. A greedy selector at the same state count gives 2.55800. The exact code theorem applies to the structured sources only.

Run the sparse model with standard Python from this directory.

~~~sh
python3 student.py --prompt "ROMEO:"
~~~

## From a geometric cut to the lifespan of a prediction

[OpenAI, *Arithmetic tensor geometry*, Gaussian cut formula for abelian codes](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex#L6991-L7045) gives the common spectral value of a code tensor by integrating the logarithm of its flattening ranks over Gaussian hyperplane cuts. We use its one-dimensional specialization. For a uniform codeword $X$ from a linear code $C$ over $\mathbb F_q$,

$$
r(S)=\frac{|\pi_S C|\,|\pi_{S^c}C|}{|C|},
\qquad
\log_q r(S)=I_q(X_S;X_{S^c}).
$$

The entropy identity follows because projections are uniform on their images. It also holds on affine translates. With symbols at integer sites, the geometric value in bits is $\sum_{c=1}^{n-1}\log_2 r([c])$, since the absolute standard Gaussian has mean $\sqrt{2/\pi}$. [Forney's shortest-basis construction](https://arxiv.org/abs/0910.4336) identifies the exact state dimensions through active generators. We use the dual basis, which describes checks on the observed symbols.

The question here is what **fraction of the predictive benefit** survives each memory limit. [Jelassi et al.](https://proceedings.mlr.press/v235/jelassi24a.html) prove a fixed-state limitation for exact copying. [Hahn, Degen and Futrell](https://sites.socsci.uci.edu/~rfutrell/papers/hahn2021modeling.pdf) relate memory and surprisal to mutual information conditional on intervening words. Our calculation retains each pair of positions, a separate capacity on every cut and a separate value for each prediction. The key step is matching a simultaneous information bound with an executable predictor.

## An interval upper bound for any source

Consider a fixed finite sequence of random symbols $X_1,\ldots,X_n$. At step $j$ the predictor produces a probability distribution from its previous state $S_{j-1}$ and the time, observes $X_j$, and updates. After step $c$ there are at most $q^{m_c}$ states. The initial state has no information about the sequence. Updates may use fresh independent randomness. Model parameters and the clock are free. Every piece of persistent information about the observed sequence counts toward the state. All entropies and log losses in the theorem use base $q$.

For an optimal readout of a fixed machine, the gain over a position-only predictor at step $j$ is $g_j=I_q(X_j;S_{j-1})$. A misspecified readout obtains no larger gain. Define

$$
a_{ij}=I_q(X_i;X_j\mid X_{i+1:j-1}),\qquad i<j.
$$

For any cut $c<j$, the update rule gives the Markov chain from $X_j$ through $(S_c,X_{c+1:j-1})$ to $S_{j-1}$. Thus

$$
\left[g_j-\sum_{c<i<j} a_{ij}\right]_+
\le I_q(X_j;S_c\mid X_{c+1:j-1}).
$$

Summing over $j>c$ bounds the left side by $I_q(X_{c+1:n};S_c)\le m_c$. Also $g_j\le\sum_{i<j}a_{ij}$. For each $j$, distribute $g_j$ among positions $i<j$, filling the latest ones first up to their respective $a_{ij}$. The amount crossing cut $c$ is exactly the positive part above. Hence for any nonnegative weights $w_j$ the achievable weighted gain is bounded by

$$
\max_z \sum_{i<j}w_j z_{ij}
\quad\text{subject to}\quad
0\le z_{ij}\le a_{ij},\qquad
\sum_{i\le c<j}z_{ij}\le m_c\quad(1\le c<n).
\tag{1}
$$

This bound need not be tight on general data. Conditional mutual information can describe fractions of a symbol that cannot be carried separately by any finite machine.

## Exact weighted frontier for affine sources

**Theorem.** For a uniform affine code in $\mathbb F_q^n$, scalar symbols and integer capacities $m_c\ge0$, the minimum expected weighted log loss is

$$
\sum_j w_j H_q(X_j) - \operatorname{opt}(1).
$$

A deterministic predictor using only linear register updates and affine readouts for the retained checks achieves it. We allow arbitrary finite nonnegative weights.

**Proof.** Choose a basis of the dual of the translation space with distinct left endpoints and distinct right endpoints. Such a basis exists. Begin with any basis. When two nonzero rows share their first nonzero position, cancel that position from the longer row by the shorter, scaling over the field. Break ties arbitrarily. Do the same at the last nonzero position when needed. Each operation is invertible and strictly reduces the sum of the spans. The process terminates. Record the right-hand sides of the checks at any point of the affine code.

Every combination of basis rows has left and right endpoints equal to the outermost endpoints among its participating rows. Thus the dual words supported in an interval are spanned by exactly the rows contained in that interval. The marginal entropy of $X_{i:j}$ is its length minus their number, by rank-nullity. Consequently

$$
a_{ij}=H_q(X_{i:j-1})+H_q(X_{i+1:j})
-H_q(X_{i+1:j-1})-H_q(X_{i:j})
$$

counts precisely the rows of span $[i,j]$. Each count is zero or one. A singleton check fixes the symbol unconditionally and needs no state. Every other nonconstant symbol has marginal entropy one.

The remaining columns of the capacity matrix in (1) are intervals of consecutive ones. For any subset of cut rows, alternately sign the chosen rows in chronological order. Every column then sums to $0$ or $\pm1$, proving total unimodularity by the Ghouila-Houri criterion. Appending unit rows for box constraints preserves it. There is an integral optimum.

For each chosen interval $[i,j]$, accumulate its partial check in one field element from $i$ through $j-1$. Immediately before $j$ this register determines $X_j$, since the terminal coefficient is nonzero. Read and release it, and reuse the space for any check starting at $j$. Distinct right endpoints mean no two gains pay for the same prediction. Predict fixed symbols directly and emit the uniform law elsewhere. This implements the LP value and proves equality. $\square$

The result is simultaneous over memory cuts. It applies to arbitrary nonlinear encoders into the specified finite sets and does not impose a real-valued neural architecture or claim that a real scalar carries just one bit. For any fixed allocation the update schedule can be computed offline. The theorem concerns state size, without a bound on the amount of computation per token.

### A second interpretation for latent-state generators

For the unweighted objective the same optimum holds even for a time-inhomogeneous hidden Markov generator with at most $q^{m_c}$ latent states at each cut and joint symbol/transition kernels. Its filtering posterior may have many more than $q^{m_c}$ values. The proof here works on the generated probability law.

Choose any subset $U$ of cuts and partition the word into successive blocks. Conditional on a past, the generator's next block law is a mixture of at most $q^{m_c}$ laws indexed by the incoming state. It is pointwise at most $q^{m_c}$ times their uniform mixture. The first block uses the unconditional generated marginal. Taking negative logs and expectations under the true source gives

$$
\mathbb E[-\log_q Q(X)]\ge\sum_{B\text{ block}}H_q(X_B)-\sum_{c\in U}m_c .
$$

A generator assigning zero probability to a true word already has infinite loss. For an affine source the block entropy sum is $n$ minus the number of dual basis rows contained in blocks. Maximizing over $U$ gives the LP value in loss form. In fact the dual of the unit-weight interval packing covers each nonsingleton row either by a cut of cost $m_c$ or individually at cost one. The transposed interval matrix with unit columns again admits integral dual solutions. Truncating all cover variables to one preserves feasibility. The deterministic predictor above is itself a generator, completing the equality.

**Why the generator result needs uniform weights.** Let $B,C$ be independent fair bits and take $X=(B,C,B,0,C)$ with weights $(1,1,1,0.01,1)$. The one-bit recurrent predictor has optimal loss 3 bits. The two fresh bits cost 2 and the copy intervals $[1,3]$ and $[2,5]$ compete for the same bit at cut 2. A two-state generator can do strictly better on the weighted sum of conditional log losses.

1. Emit a fair bit and remember it. Emit a second independent fair bit. If the second bit is 1, flip the stored bit with probability $\delta$.
2. At step 3, draw a fresh $T\sim\mathrm{Bernoulli}(\delta)$, emit the stored bit XOR $T$ and replace the state by $T$.
3. At step 4, emit 0 with probability 1 if $T=1$ and with probability $\delta^3$ if $T=0$. Retain $T$ and emit it at step 5.

Write $D=(1-\delta)^2+\delta^2$ and $L=1+\delta(1-\delta)^2$. The probabilities assigned to the true symbols given their true prefixes are

| Source bit | Step 3 | Step 4 | Step 5 |
|---|---:|---:|---:|
| $C=0$ | $1-\delta$ | $\delta^3$ | $1$ |
| $C=1$ | $D$ | $\delta^2 L/D$ | $1/L$ |

For $C=1$, a correct third symbol requires both flips or neither. Their probabilities are $\delta^2$ and $(1-\delta)^2$. Observing the cheap fourth symbol multiplies the latter by $\delta^3$, so the posterior probability of both flips rises to $1/L$. Averaging the negative logs in each column over $C$ and applying the weights gives

$$
2-\tfrac12\log_2((1-\delta)D)
-0.005\log_2(\delta^5 L/D)+\tfrac12\log_2 L
=2.35639\ldots\quad\text{at }\delta=0.1.
$$

The generator spends log loss on a low-weight symbol to change its filtering posterior before the final prediction.

### Why the cut profile loses information

The number of checks crossing $c$ equals $\log_q r([c])$ by applying the interval entropy identity to the two sides. Integrating counts the total span $\sum_{i<j}(j-i)a_{ij}$. When only this **total** memory expenditure is constrained and allocated freely, the cheapest checks can always be retained first for unit weights. A per-step memory cap depends on the overlap structure of the intervals.

For an explicit separation, take $k$ independent fair bits. Using zero-based positions, introduce them at $0,1,3,\ldots,2k-3$ and repeat them at $2,4,\ldots,2k-2,2k-1$. In the nested source, repeat the second through last bits first and the first bit last. In the chain source, repeat them in input order. Both have the same starts and ends and therefore the same prefix ranks, with peak two bits and total $3k-2$ bit steps. At capacity one the nested schedule keeps $k-1$ short intervals. The chain has an interval intersection graph that is a path, so it keeps $\lceil k/2\rceil$. Their loss gap is $k-1-\lceil k/2\rceil$ for $k\ge2$.

### Learning the checks

[registers.py](registers.py) estimates the translation space by subtracting one observed word over $\mathbb F_2$, computes the annihilator, shortens the basis, solves the weighted LP, and executes the parity registers. We draw 256 training words and 1,024 further words from each source using 128 independent input bits per word. All learned spans had dimension 128, equal to the true dimension. The convolutional example interleaves two zero-initialized binary filters with octal masks 171 and 133. A previous-$b$-bit window is scored with its exact conditional distribution. By the interval proof this window captures exactly the checks of length $j-i\le b$. Losses are bits per entire 256-bit word.

| Source | Persistent bits | Register optimum | Previous-bits window |
|---|---:|---:|---:|
| Nested | 1 | 129 | 129 |
| Chain | 1 | 192 | 256 |
| Chain | 2 | 128 | 254 |
| Convolutional | 2 | 216 | 254 |
| Convolutional | 4 | 180 | 252 |
| Convolutional | 8 | 128 | 249 |

The [full table](registers.csv) also weights every fifth position five times as highly, starting at position zero. These structured examples demonstrate the theorem under full span recovery. Noiseless checks learned from an incomplete span can assign probability zero to unseen data.

## Applying the memory question to text

The parity registers have no reason to predict general text. We instead constrain the language model to a dictionary of suffix states and solve its selection problem exactly for a penalized objective. This is a separate result. The two constructions both decompose prediction gains and enforce that the information needed to update a state survives the next observation.

[Probabilistic suffix automata](https://doi.org/10.1007/BF00114008) use variable memory length. [Stolcke](https://arxiv.org/abs/cs/0006025) develops relative-entropy pruning of backoff language models. Here each candidate state has a fixed probability row, and two simultaneous dependencies make the optimization simple.

* A retained string must retain its immediate **prefix**. After appending a character, the prefix of any new matching state was itself a retained suffix of the old history. Thus the longest retained suffix of the old history and the new character suffice for the update.
* A retained string must retain its immediate **suffix**. All matching states are now a chain, so their incremental log gains telescope exactly.

For a context $u$ write $s(u)$ for its immediate suffix and $p_u$ for its emission row. On validation targets $r_t$ define a score

$$
G(u)=\sum_{t:\,X_{<t}\text{ ends in }u}\sum_a r_t(a)
\log_2\frac{p_u(a)}{p_{s(u)}(a)} .
$$

The improvement over the root equals the sum of the retained scores. For price $\lambda$ per nonroot state, maximize $\sum_{u\text{ retained}}(G(u)-\lambda)$. This is [maximum closure](https://doi.org/10.1287/mnsc.22.11.1268). Connect the source to positive-utility vertices with their utility as capacity, connect negative vertices to the sink with the opposite capacity, and add arcs to each required prefix and suffix with capacity exceeding all positive utility combined. Every minimum cut respects both dependencies. Its cost equals the total positive utility minus the achieved utility. The implementation rounds each score to the nearest $1/128$ bit before solving. The optimum is for that rounded penalized objective. It does not assert optimality at every hard state count or on the test distribution.

### Held-out results

We use the [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) corpus and the three [sibling Transformer checkpoints](../speculative-verification/models/) with seeds 10, 11, 12. The contiguous training, selection and test parts contain 1,003,854, 55,770 and 55,770 characters. The alphabet contains 65 characters. We score the last 55,738 positions in each of the latter two parts, resetting at split boundaries. The teachers use overlapping causal blocks with 32 through 63 preceding characters. The three teacher test losses are 2.50613, 2.45909 and 2.48222 bits per character.

The candidate set has 80,414 states including the root and all contexts up to length eight with at least ten training occurrences followed by a target. At the root each character receives half a pseudocount. At other states we add five counts distributed as the suffix probability row. The rows are fixed before selection. Validation targets are either observed one-hot characters or the full teacher distributions. The latter distil **state selection** only. We compare against selecting the most frequent contexts and against greedy insertion of contexts by validation score, adding their dependencies first. Each comparator uses exactly the same number of states as the corresponding cut.

| Selection on observed characters | States | Frequency | Greedy | Minimum cut |
|---|---:|---:|---:|---:|
| 128 bits per state | 141 | 3.39563 | 3.30649 | 3.27721 |
| 32 | 556 | 3.08810 | 2.95135 | 2.94142 |
| 8 | 1,587 | 2.91913 | 2.73178 | 2.71838 |
| 2 | 4,167 | 2.81032 | 2.59800 | 2.57727 |
| 0.5 | 9,550 | 2.73360 | 2.55800 | 2.54305 |

The table entries are held-out bits per character. Keeping the full dictionary gives 2.74008. At price 0.5 the selected machine's validation loss is 2.13016, leaving a substantial gap to its test loss. The observed-target selection does not depend on the Transformer seed.

With **teacher distributions** and price 0.5, the three cuts average 2,579 states. The mean forward KL from teacher to student is 0.49245 bits, versus 0.50306 for greedy and 0.71844 for frequency. On actual text, greedy slightly wins, 2.65749 against 2.66149 for the cut. These results come from one small corpus and three small teachers. [text.csv](text.csv) includes all prices, losses and state counts.

### What fits in memory

The released observed-target machine uses one persistent context index among 9,550 possibilities, representable in 14 bits. The [sparse reader](student.py) directly uses the 239,379-byte [parameter file](student.bin). Children have consecutive indices because contexts are ordered by length and lexicographic rank. Each state stores a suffix link, child range, final character and offset into sparse, variable-length character counts. The reader computes the probability vector using suffixes and uses temporary space for it. Fourteen bits describes the logical recurrent state only. Python objects, model weights, arithmetic temporaries and output storage are additional.

The dense experimental implementation uses 6,207,500 bytes of tables for the same machine. The archive column in the CSV measures a separate compressed NumPy representation of context identifiers and counts. The included sparse model was replayed directly on the test text with the same loss as the dense tables to within $10^{-12}$ bits per character.

## Reproduce

Use Python 3 and, for fitting and optimization, NumPy and SciPy. The direct sparse reader only uses the standard library. From this directory run

~~~sh
curl -fL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o /tmp/shakespeare.txt
python3 student.py --test /tmp/shakespeare.txt
python3 registers.py
OPENBLAS_NUM_THREADS=1 python3 automaton.py /tmp/shakespeare.txt --output /tmp/text.csv --export /tmp/student.bin
~~~

[automaton.py](automaton.py) uses the sibling Transformer definition and model files. It trains the context tables, scores the two sets of validation targets, selects states, compiles the transitions, and replays the held-out text. It also compares the additive prediction scores against direct execution for every selected machine.
