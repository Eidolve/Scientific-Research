# Controlling the third matching

This calculation uses the notation of the [proof](README.md) and the weighted degree threshold $D=269/100$. Each normalized coordinate belongs to $[0,1]$. In all limits, the endpoint conventions on intervals affect a bounded number of grid positions per one-dimensional sum.

## The axial linear program

Choose $m=40$ bins $I_i=[i/m,(i+1)/m)$ with $0\le i<m$, closing the last interval at 1. Let $f_0(x,t,v)=a_{ijk}$ on $I_i\times I_j\times I_k$, with $x$ the proposed position in a row and $t,v$ the two earlier positions. Use the same array on columns. The [sparse table](axis.csv) gives each nonzero entry as a numerator divided by $10,000$. Entries are nonnegative and vanish unless both $|i+j+1-m|>1$ and $|i+k+1-m|>1$. Consequently the divisions by $|x+t-1|$ and $|x+v-1|$ in the main proof are bounded on the support.

The optional [solver](solve.py) uses SciPy and NumPy. Run `python3 solve.py > candidate.csv` to generate a table. Different optimal solutions are possible. We solved a linear program minimizing the largest of the line and bisector loads subject to this support and unit average at every candidate. Only feasibility of the rounded array is needed. The following equations specify the whole program.

1. **Unit mass.** For every $i$, $\sum_{j,k}a_{ijk}=m^2$. Thus $\int_0^1\int_0^1 f_0(x,t,v)\,dt\,dv=1$, giving $F_d(p)=1+O(1/n)$ uniformly.
2. **Line load.** At fixed anchor bins $j,k$ the limiting load is $m^{-1}\sum_i a_{ijk}$. Require this to be at most $D$.
3. **Bisector load.** For a vertical bisector $x=c/2$ the reflected partner has first coordinate $c-x$. Let $s=|1-c|$. In the expression for $G_B$, the other anchor contributes its free factor, cancelling its own denominator in $M_d$. The shared bisector's factor is kept outside the sum in (4). Hence the limiting load for $s>0$ is $N(c)/s$, where

$$
N(c)=\int_0^1\int_0^1 \big(f_0(x,c-x,v)+f_0(x,v,c-x)\big)\,dv\,dx,
$$

extending $f_0$ by zero outside its cube. For $s<1/m$ the load is zero. Each bin pair contributes a triangular function of $c$ from the length of $I_i\cap(c-I_j)$ or $I_i\cap(c-I_k)$. Its knots lie at multiples of $1/m$. To prove $N(c)\le D|1-c|$ it suffices to check those knots. At $c=0,2$ both inner contributions have zero length. At $c=(r+1)/m$, $0\le r\le 2m-2$, the exact inequalities after multiplication by $m^2$ are

$$
\sum_{i,j,k} a_{ijk}\big(\mathbf1_{i+j=r}+\mathbf1_{i+k=r}\big)
\ \le\ Dm|r+1-m| .
$$

These estimates pass uniformly to the grid. At fixed $c$, counting grid points in an interval differs from length times $n$ by $O(1)$, including in the reflected-bin intersections. There are a fixed number of bins, and on the support $s\ge 1/m$. The omitted equalities between candidate and anchor or the two anchors affect at most $O(1)$ positions per one-dimensional average for fixed other arguments. In the line average, the two anchors are distinct. In the bisector average, grid points fixed by the reflection occupy at most one column.

Both maximum loads in the table equal $1075883/400000=2.6897075$. The numerical optimizer is unnecessary for checking the inequalities.

## Diagonal lines and bisectors

Here the multiplier is one. Write $g$ for the absolute offset of a line of slope one, $z$ for the centered coordinate of the main text and $u=2|z-1/2|$. Define

$$
Q(g,u)=\frac13+\frac{(1+g)^3}{12}+\frac{(1+g)u^2}{4},\qquad
L(g)=\int_0^{1-g}\frac{du}{Q(g,u)^2}.
$$

For a present anchor at $t$, the free factor is $f(|z+t-1|)$ with $f(x)=2x-x^2$. Pair $z$ with $1-z$ and let $r,a$ be $|z-1/2|,|t-1/2|$ in decreasing order. The average of the factors is $2r-r^2-a^2\le3/4$. The average of their squares is

$$
(2r-r^2)^2+(4-12r+6r^2)a^2+a^4\le9/16.
$$

Indeed this is convex in $a^2$, and the two endpoints $a=0,r$ give $f(r)^2$ and $f(2r)^2/2$. Bound a product of two factors by the average of their squares. Thus zero, one or two anchors give loads at most $L(g),3L(g)/4,9L(g)/16$. The last never exceeds $D$ as verified by the first upper sum. Accounting for both offsets and both diagonal directions gives the total line excess bound

$$
4\int_0^1\left[g^2(L(g)-D)_++2g(3L(g)/4-D)_+\right]dg.
$$

Here the probability of exactly one anchor was bounded by $2g$.

A bisector $x+y=c$ has parameter $s=|1-c|$. Its free probability tends to $2s-s^2$. Reflection sends $(x,y)$ to $(c-y,c-x)$, so its domain inside the board is a square of side $1-s$. At absolute offset $g\le1-s$ this leaves a $z$ interval of length $1-s-g$. Centering that interval at $1/2$ can only increase the integral of $1/Q$, since this function is symmetric and decreases away from the center. Summing over both signs of the offset and both anchor colours gives

$$
b_B\le B(s)+o(1),\quad
B(s)=4\int_{\substack{g,u\ge0\\g+u\le1-s}}\frac{dg\,du}{Q(g,u)}.
$$

The possible intercepts on the unscaled grid are integers. Counting both signs of $1-c$ and both directions, the total bisector contribution is at most $4\int_0^1 (2s-s^2)(B(s)-D)_+\,ds$ in the limit.

The code uses $N=1024$ equal intervals. In each outer integral evaluate the increasing probability bound at the right endpoint and the decreasing load at the left. On the inner intervals or squares use $Q$ at the lower left, rounding reciprocal powers up to multiples of $10^{-10}$. For $s=k/N$ the cells with indices $i+j<N-k$ cover the closed triangle up to a null set. Summing first by $i+j$ computes all bisector bounds at once.

## Exact calculation

Run `python3 constants.py` from this directory. It reads the axial coefficients as integers and verifies every displayed constraint. The diagonal calculation uses integer ceilings and rational sums, giving line excess below $0.010600$ and bisector excess below $0.019741$. These include both diagonal directions. Decimal conversions in the code are only for display.
