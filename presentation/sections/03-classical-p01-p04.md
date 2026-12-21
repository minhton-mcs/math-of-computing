---
class: rmsprop-slide rmsprop-results quad-slide
---

# How fast does gradient descent converge?

On $f(x)=\tfrac12 x^\top Hx$, $H=\operatorname{diag}(1,20)$, gradient descent (GD) steps $x_{k+1}=x_k-\eta Hx_k$.

<div class="rms-results">
<div>
<GdZigzagContours />
<span class="evidence-source">Problem: GD on a quadratic · η = 2/21 from (1, 0.2)</span>
</div>
<div>

**One factor per direction**

For curvature $\lambda$, the error scales by $1-\eta\lambda$. Its magnitude shrinks when $|1-\eta\lambda|<1$.

<div class="rms-panel">

**Best fixed step**

$\eta^\star = \dfrac{2}{L+\mu} = \dfrac{2}{21}$

The two factors are $+19/21$ and $-19/21$. Both shrink the error by 9.5% per step.

</div>
</div>
</div>

<p class="quad-takeaway">The smallest curvature μ and the largest curvature L determine the best fixed step.</p>

<!--
Nguyễn Đức Lộc · P01 · Quadratic model

- On a quadratic, GD acts on each eigendirection separately: the error along curvature λ is multiplied by 1 − ηλ every step.
- The flat direction wants a large step, the steep one a small step. One fixed η has to serve both.
- The best choice balances the two extreme factors: 1 − ημ = −(1 − ηL), so η* = 2/(L + μ) = 2/21 here.
- Then both factors have magnitude 19/21, which is why the path zigzags across the steep direction while it creeps along the flat one.
-->

---
class: rmsprop-slide rmsprop-results quad-slide quad-threshold
---

# When does a step become too large?

Along the steepest direction, each step multiplies the error by $1-20\eta$.

<div class="rms-results">
<div>
<StepSizeSignedError />
<span class="evidence-source">Problem: Divergence threshold · Problem: Monotone decrease · L = 20</span>
</div>
<div>

<ul class="rms-swatches">
<li style="--c: var(--mc-green-700)"><b>η = 0.08</b> · the error changes sign and shrinks by 40% per step.</li>
<li style="--c: var(--mc-step-700)"><b>η = 0.10 = 2/L</b> · the error alternates between +1 and −1.</li>
<li style="--c: #c27c00"><b>η = 0.11</b> · the error grows in magnitude by 20% per step.</li>
</ul>

</div>
</div>

<p class="quad-takeaway">The monotone decrease bound guarantees f(x<sub>k</sub>) − f(x<sub>k+1</sub>) ≥ (η/2)‖∇f(x<sub>k</sub>)‖² for 0 &lt; η ≤ 1/L = 0.05.</p>

<!--
Nguyễn Đức Lộc · P03 and P04 · Stability and sufficient decrease

- P03: GD is stable exactly when every factor |1 − ηλ| is below 1. The steepest direction fails first, at η = 2/L.
- η = 0.08 gives factor −0.6, η = 0.10 gives −1, η = 0.11 gives −1.2.
- P04 asks for more than stability: a guaranteed loss decrease each step. Smoothness gives the bound for any η up to 1/L.
-->

---
class: rmsprop-slide rmsprop-results quad-slide
---

# Heavy-ball converges faster after an early rise

Heavy-ball adds a fraction of the last step. Nesterov uses a look-ahead gradient.

<div class="rms-results">
<div>
<HeavyBallLoss />
<span class="evidence-source">Problem: Optimal heavy-ball · seed 0 · μ = 1, L = 100</span>
</div>
<div>

**Asymptotic error factors**

Optimal tuning, $\kappa=L/\mu=100$. Smaller is faster.

<div class="quad-rates">

GD

$(\kappa-1)/(\kappa+1)\approx\mathbf{0.980}$

Heavy-ball

$(\sqrt\kappa-1)/(\sqrt\kappa+1)\approx\mathbf{0.818}$

</div>

<div class="rms-panel">

**Loss after 80 steps**

GD $0.0359$<br>Heavy-ball $2.13\times10^{-10}$

</div>
</div>
</div>

<p class="quad-takeaway">Heavy-ball loss rises from 0.88 to nearly 12 before falling below GD loss.</p>

<!--
Nguyễn Đức Lộc · P02 · Package A experiment

- Heavy-ball: x_{k+1} = x_k − η∇f(x_k) + β(x_k − x_{k−1}). Nesterov takes the gradient at the look-ahead point x_k + β(x_k − x_{k−1}).
- With Polyak's tuning the asymptotic factor drops from (κ − 1)/(κ + 1) to (√κ − 1)/(√κ + 1): 0.980 to 0.818 at κ = 100.
- The spectral radius is only the asymptotic rate. The endpoint recurrences have repeated roots, so the error contains k·ρ^k terms and can grow first: loss rises from 0.88 to about 12 by step 4.
- It crosses below GD near step 20 and ends at 2.13 × 10⁻¹⁰ after 80 steps, against 0.0359 for GD.
-->
