# Optimal verification of independent drafts by sparse random scores

**A one-step sampler, a training objective and a faster approximation.** Given a target distribution $p$ and $k$ independent drafts from $q$, sample exactly from $p$ while reusing a proposed token as often as possible. The optimal probability is known. Here we construct the conditional sampler by sorting once, exchanging probability between pairs of score bins and making a final correction. The construction uses at most $3V-2$ nonzero token–score pairs for a vocabulary of size $V$. It needs no iterative optimization.

On three character Transformers, four iid trigram drafts reached **91.235%** mean acceptance. Eight with recursive rejection reached **91.232%**. The difference in acceptance between these two settings is negligible. There is a substantial difference in the number of states to score. With the same four slots, training a new table on the exact rejection loss raised optimal acceptance to **92.400%** but hurt single-draft acceptance.

| Read next | Question answered |
|---|---|
| [Finite construction](#the-construction) · [Python](verify.py) · [C++](verifier.cpp) | How do we sample an optimal coupling? |
| [Weighted hits](weighted.md) | What if some tokens unlock longer continuations? |
| [Training](training.md) | Which draft distribution should a limited model learn? |
| [Ratio grouping](grouping.md) · [Scaling](scaling.md) | What survives with 128,000 tokens? |
| [Language experiment](#language-experiment) · [Run the models](#reproduce) | Does the gain in acceptance translate into speed? |

## What changed relative to earlier work

[SpecTr](https://arxiv.org/abs/2310.15141) formulates speculative verification as transport. [Khisti et al.](https://arxiv.org/abs/2410.18234) separate selection of a winning draft from coupling it to the target. [Hu et al.](https://arxiv.org/abs/2502.18779) use the dual to compute the optimal acceptance value. [Thomas and Pal](https://arxiv.org/abs/2511.15898) reduce the transport problem to a marginal allocation and a convex solve for conditional probabilities. Our contribution here is an explicit, finite realization of the sampler, including when the target marginal itself cannot be attained by a winner alone.

Two constructions outside language modeling explain the design.

* In [Dughmi, Kempe and Qiang, Algorithm 4](https://arxiv.org/pdf/1811.11417#page=22), iid bidders draw type-dependent dice to implement feasible interim allocations. A bidder is a draft position, its type is the sampled token and its die is a random score. Winning a highest-score contest ensures a token is actually present. We must handle infeasible requested winner probabilities as well.
* In [Jourdain and Margheriti](https://arxiv.org/abs/1808.01390), mass between ordered quantiles is rearranged to prescribe conditional means under convex order. Here the quantity to average is the rate of winning per unit of score probability. Exchanging a pair of equal masses controls this mean. A one-sided queue leaves exactly the unavoidable excess when a full match is impossible.

These connections concern the construction. The optimal value below is a prior result. The proof derives it again to establish that this particular sampler attains it.

## The construction

Write $D$ for the set of tokens in the iid tuple and $Y$ for the output. For a subset $S$, all drafts lie in $S$ with probability $q(S)^k$. At most $p(S)$ of that probability can be covered by outputs in $S$. Thus every exact sampler has

$$
\Pr(Y\notin D)\ \ge\ \max_S \{q(S)^k-p(S)\}.
$$

**Theorem.** The procedure below attains equality for every pair of probability vectors and every integer $k\ge1$. When $p,q$ are rational, every entry in the plan and the residual law is rational.

**1. Fix the score distribution.** Ignore zero-$q$ tokens until the final correction. In the following formulas relabel the remaining tokens in increasing order of $p_i/q_i$ with arbitrary tie breaking. Let

$$
x_i=\sum_{j\le i}q_j,\qquad w_i=x_i^k-x_{i-1}^k,\qquad v_i=w_i/q_i,\qquad x_0=0 .
$$

The slopes $v_i$ are nondecreasing by convexity. A joint mass matrix $M$ between token $i$ and score $j$ starts with $M_{ii}=q_i$ and all other entries zero. Preserve both marginals $q$. Independently for each sampled token $i$, draw score $j$ with probability $M_{ij}/q_i$. Take the first position of maximum score.

The largest score equals $j$ with probability $w_j$. Conditional on the complete score tuple, a position with score $j$ has token law $M_{ij}/q_j$, even if that score occurs several times. Therefore the winning token has marginal

$$
b_i=\sum_j M_{ij}v_j .
$$

Initially $b=w$. This linear identity is the reason to maintain a fixed score distribution.

**2. Move winning probability.** Sweep from left to right. Queue each index $i$ with $b_i<p_i$. At a later index $j$ with $b_j>p_j$, take the oldest queued $i$, set

$$
\delta=\min(p_i-b_i,b_j-p_j),\qquad z=\delta/(v_j-v_i),
$$

and subtract $z$ from both diagonal entries $M_{ii},M_{jj}$, adding it to both $M_{ij},M_{ji}$. This increases $b_i$ and decreases $b_j$ by $\delta$. Continue while there is a queued deficit and positive surplus. Do not take unused surplus forward.

Why is there enough diagonal mass? For every participating pair,

$$
v_i < p_i/q_i\le p_j/q_j < v_j .
$$

At $i$ the total incoming winning mass is at most $q_i(p_i/q_i-v_i)$. Each unit costs at most $1/(p_i/q_i-v_i)$ of diagonal mass. The donor bound follows using $v_j-p_j/q_j$. Both diagonals remain nonnegative. For $k=1$ all rates are one and no exchange is needed. Each exchange finishes a donor or recipient, and at most $V-1$ pairs are exchanged. The matrix has at most $V+2(V-1)$ nonzeros.

**3. Account for the surplus.** Let $C_j=\sum_{i\le j}(w_i-p_i)$, with $C_0=0$. Write $L_j$ for irrevocably unused surplus and $U_j$ for queued deficit after the first $j$ entries. Then $L_j-U_j=C_j$. A new surplus increases $L$ exactly by its excess over the previous queue. Thus

$$
L_j=\max(L_{j-1},C_j),\qquad L=\max_j C_j.
$$

After the sweep all unmatched positive differences $b_i-p_i$ sum to $L$. Zero-$q$ tokens add no surplus. Each $C_j$ is the lower bound on misses for a particular prefix.

**4. Correct the marginal.** Keep a winner $i$ with probability $\min(1,p_i/b_i)$ and otherwise sample from $(p-b)_+/L$. The latter branch is unused if $L=0$. The output mass at every token is $\min(p_i,b_i)+(p_i-b_i)_+=p_i$. The probability of a correction is $L$. A miss requires a correction, but the prefix bound forces at least $L$ misses. This proves optimality, rules out accidental hits on correction with positive probability and proves that some prefix attains the maximum over all subsets.

**Worked example.** For $p=(1/3,1/3,1/3)$, $q=(1/2,1/4,1/4)$, $k=2$, the original winner law is $(1/4,5/16,7/16)$ and the rates are $(1/2,5/4,7/4)$. Exchange mass $1/15$ between bins 1 and 3, then $1/24$ between 2 and 3. The winning law is exactly $p$. With $p=(1/8,3/8,1/2)$ instead, the event that both drafts are token 1 forces a miss rate of at least $1/8$, achieved by the same procedure with the new caps.

**Cost.** Sorting costs $O(V\log V)$, followed by linear work and space counting a power as a single operation. Repeated squaring adds $O(V\log(k+1))$ multiplications. Bit complexity is separate. The C++ implementation stores cumulative cuts and uses $O(k\log(V+1))$ work for the draws and up to $O(V)$ for a correction. Per-row alias tables would allow $O(k)$ draws after linear preprocessing. The readable Python reference scans lists. Floating-point implementations approximate the real arithmetic, including in categorical draws.

**Checks on the conditional law.** [verify.py](verify.py) exhausts 1,350 cases over pairs of denominator-four probability triples for one to three drafts, with and without token gains. It enumerates the joint law of every token and score, then includes the entire correction distribution in rational arithmetic. The [weighted allocation](weighted.py) also matches 64 independent tuple-level linear programs to $1.51\times10^{-14}$ in objective value.

## Random width at a fixed expected budget

An independent positive integer $K$ can be drawn before the iid proposals. Require the output marginal $p$ averaged over widths. Replace $x^k$ everywhere by $G(x)=\mathbb E[x^K]$. The largest score CDF becomes $G(x)$ and the same proof applies by convexity. For fixed mean width, mixing the two adjacent integers minimizes $G(x)$ simultaneously for all $x\in[0,1]$, by convexity in the integer exponent. This minimizes the optimal miss rate under an expected **number of draws** constraint. It need not minimize runtime with batching or deduplication.

For $q=(1/2,1/2)$ and equally likely widths one and two, choosing token 1 whenever present gives $p=(5/8,3/8)$ with a hit every time. Requiring the same $p$ conditional on each width reduces the best average hit probability to $15/16$. A scheduler using this relaxation must keep the width randomness internal to the generation step.

## Language experiment

[language.py](language.py) trains three 112,800-parameter causal Transformers from scratch on [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt). The 1,115,394 bytes contain 65 symbols. We take contiguous 90%, 5%, 5% splits for training, validation and test. The character inventory uses the full file. Each model has two pre-RMSNorm layers, four ALiBi heads, width 80, ReLU hidden width 160 and an untied output. Seeds 10, 11 and 12 each train for 6,000 updates of 12 windows of 64 characters, or 4,608,000 token presentations. The draft is a table estimated from training counts, interpolating each suffix with the shorter suffix at strength five.

### Same contexts and same proposal law

[acceptance.csv](acceptance.csv) gives exact-law calculations in double precision on 4,096 test starts sampled without replacement per model. The same starts are used for all models and windows can overlap. Mean target and draft losses are 1.72424 and 2.10410 nats. The recursive column uses $r_0=p$, $r_{j+1}=(r_j-q\sum_i r_{j,i})_+$ and acceptance $1-\sum_i r_{k,i}$. The deterministic list uses a different proposal mechanism and covers the target mass on the top $k$ draft tokens.

| Slots | Deterministic top list | Recursive iid | Sparse scores iid |
|---:|---:|---:|---:|
| 1 | 38.895% | 67.720% | 67.720% |
| 2 | 54.772% | 77.674% | 82.973% |
| 4 | 71.721% | 85.650% | 91.235% |
| 8 | 85.952% | 91.232% | 95.535% |

The largest of the winner mass error and the difference between its target overlap and an independent prefix scan was below $4.8\times10^{-15}$. Sampled frequencies are separate columns. These probabilities measure reusable next tokens, not accuracy against the next character in the file.

### Full generation

One forward pass scores the current prefix and one child per distinct proposal. On a hit the cached child distribution supplies one extra token. With no hit the next round begins immediately. The target-only path scores just the current prefix. The distinct baseline samples successively without replacement and updates the rejection proposal after each miss. It changes the tuple law. [UniVer](https://arxiv.org/abs/2605.04543) studies a broader multi-step tree problem. The optimality claim here is for one iid sibling set.

[Cached results](cached.csv) use a rolling 64-position window at **each layer**, with shared state and a mask preventing sibling attention. There are 2,048 emitted characters per run, three models and three prompts per model. Methods run in shuffled order. A replay against sequential cache updates over 256 tokens and dense prefill up to 64 gave a maximum probability discrepancy below $1.3\times10^{-6}$. The table gives mean counts and mean characters per call, then median throughput over nine runs.

| Method | Target calls | Scored rows | Characters/call | Characters/s |
|---|---:|---:|---:|---:|
| Target only | 2,048.0 | 2,048.0 | 1.000 | 2,849 |
| Top four | 1,186.1 | 5,930.6 | 1.727 | 2,656 |
| Recursive four | 1,105.9 | 4,233.8 | 1.852 | 2,936 |
| Distinct four | 1,076.3 | 5,381.7 | 1.903 | 2,448 |
| Sparse four | 1,072.6 | 4,112.7 | 1.909 | 2,969 |
| Recursive eight | 1,067.9 | 5,764.8 | 1.918 | 2,999 |
| Sparse eight | 1,045.1 | 5,656.1 | 1.960 | 2,776 |

Four sparse drafts used about 29% fewer scored rows than eight recursive drafts at similar call counts. Throughput is noisy. In particular, **means** for sparse four and recursive four are 3,057 and 3,173 characters/s, reversing the median ranking. Runs use one BLAS thread on a shared EPYC 7763 CPU, with other work running concurrently. Timings include sampling, Python dispatch, cache updates and C++ calls, excluding training and prompt prefill. Minor later changes add optional output capture, cap floating-point CDF indices and expose the winning position for grouping. Timings are those of the original runs.

[Uncached results](generation.csv) use 1,024 characters per model and recompute each truncated 64-character context from the beginning. Target only, sparse four and recursive four reached medians of 851, 625 and 569 characters/s. Hidden states of retained tokens in a rolling cache can still depend on earlier inputs. Therefore the two experiments have different effective histories. Comparisons are within each experiment. Neither establishes a GPU speedup.

**Sequential replay.** After the implementation edits above we repeated the [cached](cached-replay.csv), [uncached](generation-replay.csv) and [fixed-context](acceptance-replay.csv) experiments one after another. Every column other than timing matched the first set of runs. Median cached characters/s were 3,101 for target only, 3,085 for recursive four and 2,528 for sparse four. The cached speed ranking changed again. The median uncached rates were 1,029, 582 and 694 respectively. For a deployment decision, measure the verifier inside the target serving stack.

## Reproduce

Use Python 3, NumPy, SciPy for the independent LP comparison and a C++17 compiler. From this directory on Linux, run the following to generate a sample with one of the [three trained checkpoints](models).

~~~sh
export OPENBLAS_NUM_THREADS=1
curl -fL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o /tmp/shakespeare.txt
g++ -std=c++17 -O3 -shared -fPIC verifier.cpp -o verify.so
python3 cached.py /tmp/shakespeare.txt models --prompt 'ROMEO:' --length 256
~~~

Run the following for the exact enumerations, language experiments and table distillation. These commands write result CSVs in the current directory.

~~~sh
python3 verify.py
python3 weighted.py
python3 experiment.py /tmp/shakespeare.txt models
python3 cached.py /tmp/shakespeare.txt models
python3 distill.py /tmp/shakespeare.txt models
~~~

To train fresh models into a separate directory, run the following. To evaluate them, replace `models` in the commands above with `/tmp`. Numeric libraries can affect the optimization trajectory.

~~~sh
for seed in 10 11 12
do
  python3 language.py /tmp/shakespeare.txt "/tmp/model$seed.npz" --seed "$seed"
done
~~~
