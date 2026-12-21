---
class: rmsprop-slide rmsprop-update ams-slide
---

# AMSGrad · Max second moment

Adam converged on logistic regression, yet its exponential average $v_t$ can forget rare large gradients and let step sizes rebound.

<div class="rms-split">
<div class="rms-panel">

**The update**

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1)\,g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2 \\
\hat{v}_t &= \max(\hat{v}_{t-1},\, v_t) \\
x_{t+1} &= \Pi_{\mathcal{F}}\!\left(x_t - \alpha_t\,\frac{m_t}{\sqrt{\hat{v}_t}+\epsilon}\right)
\end{aligned}
$$

- **One new line:** $\hat{v}_t = \max(\hat{v}_{t-1}, v_t)$ retains past spikes (Reddi et al., 2018, Alg. 2).
- On $\mathcal{F}=[-1,1]$, $\Pi_{\mathcal{F}}$ clips each step into the interval.

</div>
<div>

**Why Adam’s proof breaks**

<div class="chain">
<div class="chain-step problem">
<span>Hidden assumption in Adam</span>

Kingma &amp; Ba (2015) assumed $\Gamma_{t+1}=\sqrt{V_{t+1}}/\alpha_{t+1}-\sqrt{V_t}/\alpha_t \succeq 0$.

</div>
<div class="chain-step problem">
<span>Short-term memory</span>

When $v_t$ decays after a spike, $\Gamma_{t+1}<0$: step sizes jump up on wrong-direction steps.

</div>
<div class="chain-step solution">
<span>AMSGrad · long-term memory</span>

Non-decreasing $\hat{v}_t$ with $\alpha_t=\alpha/\sqrt{t}$ forces $\Gamma_{t+1}\succeq 0$ and restores $O(\sqrt{T})$ regret.

</div>
</div>

</div>
</div>

<!--
Nguyễn Thế Quang · WP C · AMSGrad and P11 (Slide 1/3 · ~40 s)
- Pick up from Minh's handoff: "Thanks, Minh. Adam converged on logistic regression, so why do we need AMSGrad?"
- On the optimizer map, the arrow from Adam to AMSGrad is "Step sizes can rebound."
- Point to the hidden assumption box: Kingma & Ba's proof assumed Γ_{t+1} = √V_{t+1}/α_{t+1} − √V_t/α_t ≥ 0 at every step.
- With an exponential moving average v_t, rare large gradients decay away quickly, so Γ_{t+1} can become negative and effective step sizes grow right when gradients point the wrong way.
- AMSGrad fixes this with a single line: keep the running maximum v̂_t = max(v̂_{t-1}, v_t). Combined with α_t = α/√t, Γ_{t+1} ≥ 0 holds automatically, restoring the O(√T) regret guarantee.
-->

---
class: rmsprop-slide rmsprop-setting ams-slide
---

# Problem: Adam non-convergence

On $\mathcal{F}=[-1,1]$, Reddi’s 3-step linear loss ($C>2$) has cycle loss $(C-2)x$, so **$x^\star=-1$**:

$$f_t(x)=\begin{cases} Cx, & t\bmod 3=1, \\ -x, & \text{otherwise}, \end{cases} \qquad \beta_1=0,\quad \beta_2=\frac{1}{1+C^2},\quad \alpha_t=\frac{\alpha}{\sqrt{t}}$$

<div class="rms-split rms-split-wide">
<div class="rms-panel">

**Why Adam drifts to $+1$**

- **Step 1 ($g_t=+C$):** $v_t\ge(1-\beta_2)C^2$ cancels $C$; left step $\le \alpha_t/\sqrt{1-\beta_2}$.
- **Steps 2–3 ($g_t=-1$):** $v_t$ forgets $C^2$; two right steps push $\ge\sqrt{2}\times$ further, giving $R_T\ge\frac{2C-4}{3}T$.
- **AMSGrad:** $\hat{v}_t$ keeps the $C^2$ scale, drifting $\propto -(C-2)<0$ to $-1$.

</div>
<div class="rms-panel">

**Checker &amp; invariants (R1–R3)**

- Independent scalar replay (never imports `Adam` or `AMSGrad`).
- **4 invariants:** optimum class, Adam drift, AMSGrad remedy, regret separation.
- **50 seeds:** $C\in[3,12]$, $T\in[900,1200]$.

</div>
</div>

<div class="rms-traps">

**2 key edge cases (R4)** · **$C=2$ &amp; $C=1.5<2$:** flat zero cycle loss (no unique optimum) at $C=2$ and flipped optimum $x^\star=+1$ for $C<2$. **Theorem 6 ($\epsilon=1$):** adding $\epsilon$ inside $\sqrt{v_t+\epsilon}$ still fails to save Adam.

</div>

<span class="evidence-source">50 Theorem 1 seeds + 5 adversarial cases (also C = 100 &amp; Sec. 5 β₁ = 0.9, β₂ = 0.99) · checker &lt; 0.2 s</span>

<!--
Nguyễn Thế Quang · WP C · P11 Setting & Edge Cases (Slide 2/3 · ~45 s)
- Introduce the 1D online counterexample on [-1, 1]: every 3 steps we see +Cx once and -x twice.
- Total loss over 3 steps is (C - 2)x. Since C > 2, the slope is positive, so the best point is x* = -1 and the worst is +1.
- Walk through the intuition without heavy algebra: on step 1, the large gradient +C is divided by √v_t ≈ √(1-β₂)C, so C cancels itself out. On steps 2 and 3, β₂ = 1/(1+C²) is small so v_t immediately forgets C²; the two wrong-direction steps are each large enough that together they push √2 times further right than step 1 pushed left.
- So Adam gets pinned at x = +1 with linear regret R_T ≥ (2C - 4)T/3, while AMSGrad keeps the C² denominator across all three steps and steadily walks to x* = -1.
- Highlight the 2 edge cases:
  1) C = 2 (degenerate: flat zero cycle loss, no unique optimum) and C = 1.5 < 2 (optimum flips to +1), testing whether the solver checks the math rather than hardcoding x* = -1.
  2) Theorem 6 (ε = 1 > 0 inside the root): answers the natural question "doesn't ε fix Adam?" — No, Adam still stays stuck at +1.
-->

---
class: rmsprop-slide rmsprop-results ams-slide
---

# Results · AMSGrad fixes Adam

Seed-0 trajectories (left) and 3-seed average regret (right) comparing WP B’s bias-corrected **Adam** and WP C’s **AMSGrad**.

<div class="rms-results">
<div>
<ReddiConvergenceChart />
<span class="evidence-source">Seed 0 · C = 8.73 · α = 0.604 · ε = 10⁻⁸ · Adam vs. AMSGrad</span>
</div>
<div>

<ul class="rms-swatches">
<li style="--c: #c27c00"><b>Adam</b> · rebounds to +1.00 every cycle (min +0.40).</li>
<li style="--c: #00875f"><b>AMSGrad</b> · hits −1 at step 37, ends at −0.996.</li>
</ul>

<table class="ams-table">
<thead><tr><th>Seed</th><th>C</th><th>Adam Rₜ/T</th><th>AMSGrad Rₜ/T</th></tr></thead>
<tbody>
<tr><td>0</td><td>8.73</td><td>4.505</td><td><strong>0.092</strong></td></tr>
<tr><td>1</td><td>7.61</td><td>3.763</td><td><strong>0.072</strong></td></tr>
<tr><td>2</td><td>5.35</td><td>2.253</td><td><strong>0.066</strong></td></tr>
</tbody>
</table>

<div class="rms-panel rms-conclusion">

**Conclusion**

AMSGrad cuts average regret **34–52×**; with $\beta_1=0.9,\beta_2=0.99$ Adam still drifts to $+1$ (AMSGrad $-0.67$). **Adam non-convergence checker · 55/55 passed.**

</div>

</div>
</div>

<!--
Nguyễn Thế Quang · WP C · P11 Results & Discovery Log (Slide 3/3 · ~45 s)
- On the left, seed 0 shows the first 120 steps (40 cycles) through OptimizationEnvironment using WP B's bias-corrected Adam and WP C's original Reddi AMSGrad.
- Amber (Adam): every time a spike pushes x down, steps 2 and 3 bounce it straight back to +1.00. Even bias correction cannot save it because (1 − β₂ᵗ) → 1 exponentially fast while the periodic sequence keeps repeating.
- Green (AMSGrad): remembers the spike scale across steps 2 and 3, steps down like a staircase, hits -1 at step 37, and stays at -0.996 through step 993.
- Read the 3-seed table: Adam's average regret stays bounded above 2.2–4.5 (matching Theorem 1's linear lower bound), whereas AMSGrad drops to 0.066–0.092 — a 34× to 52× reduction.
- Discovery-log highlight: we also tested Section 5 with practical momentum β₁ = 0.9, β₂ = 0.99 starting at x = 0. Adam dips negative on the very first spike, then drifts all the way to +1.00 by 200 cycles, while AMSGrad moves toward -1.
- Handoff to Slide 21 (the full optimizer mindmap): "That completes our tour from GD to AMSGrad. Putting every arrow and fix together gives the full optimizer map."
-->
