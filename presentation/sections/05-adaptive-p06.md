---
class: adaptive-slide adaptive-story
---

# AdaGrad · Scale each coordinate

<div class="adaptive-split">
<div class="chain">

<div class="chain-step problem">
<span>Problem</span>

Gradients differ in scale across coordinates. On $L=\tfrac12(100\,\theta_1^2+\theta_2^2)$, GD multiplies $\theta_1$ by $1-100\eta$ but $\theta_2$ by $1-\eta$.

</div>
<div class="chain-step problem">
<span>Consequence</span>

No single $\eta$ fits both. $\eta>0.02$ overshoots $\theta_1$ and diverges; $\eta<0.02$ shrinks $\theta_2$ by at most 2% per step.

</div>
<div class="chain-step solution">
<span>Solution · memory</span>

Each coordinate remembers its own squared gradients and divides by them.

$$s_t=s_{t-1}+g_t^2,\qquad \theta_t=\theta_{t-1}-\eta\,\frac{g_t}{\sqrt{s_t}+\epsilon}$$

</div>
</div>

<AdaptiveFlow stage="adagrad" />

</div>

<!--
- Problem: one learning rate is shared by every coordinate, but the gradients are not on the same scale. On this quadratic the steep direction is 100 times steeper than the flat one.
- Consequence: GD multiplies coordinate i by 1 − ηλᵢ. Stability in the steep direction needs η < 2/100 = 0.02. With that η the flat direction keeps at least 98% of its error each step, so it crawls. A larger η moves the flat direction faster but makes the steep one overshoot and blow up.
- Solution: give each coordinate a memory s of its own squared gradients and divide by its root. On the first step g/√(g²) = ±1, so every coordinate moves by about η regardless of its scale.
- On the map, this is the "Uneven coordinate scales" arrow from GD to AdaGrad.
-->

---
class: adaptive-slide adaptive-story
---

# Adam · Momentum and scaling

<div class="adaptive-split adaptive-split-wide">
<div class="chain">

<div class="chain-step problem">
<span>AdaGrad · no momentum</span>

Scales each coordinate, but forgets direction; the growing $s_t$ shrinks its steps.

</div>
<div class="chain-step problem">
<span>Momentum · one step size</span>

$m_t=\beta m_{t-1}+g_t$ carries past directions, but all coordinates share one $\eta$.

</div>
<div class="chain-step solution">
<span>Adam · combine both</span>

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad \hat m_t=\frac{m_t}{1-\beta_1^{\,t}}$$

$$v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\quad \hat v_t=\frac{v_t}{1-\beta_2^{\,t}}$$

$$\theta_t=\theta_{t-1}-\eta\,\hat m_t/(\sqrt{\hat v_t}+\epsilon)$$

</div>
</div>

<AdaptiveFlow stage="adam" />

</div>

<!--
- AdaGrad solved scaling, momentum solved direction. Each still has the other's problem: the arrows "No momentum" and "One step size" from the recap map.
- AdaGrad also keeps adding squares, so its steps only shrink. Adam uses an exponential average v instead, the change RMSProp introduced in Hoàng's section.
- Adam keeps a momentum average m and a squared-gradient average v, both starting at zero, and divides by the root of v per coordinate.
- Because m and v start at zero, early averages are too small. Adam divides by 1 − βᵗ. Whether that division really recovers the gradient mean is our anchor problem P06.
-->

---
class: adaptive-slide adaptive-story
---

# AdamW · Decouple weight decay

<div class="adaptive-split">
<div class="chain">

<div class="chain-step problem">
<span>L2 regularization</span>

Penalize large weights to help control overfitting. With $L_\lambda(\theta)=L(\theta)+\tfrac{\lambda}{2}\lVert\theta\rVert^2$, the gradient gains $\lambda\theta$.

</div>
<div class="chain-step problem">
<span>Adam couples the penalty</span>

With $g_t=\nabla L+\lambda\theta$, the penalty enters $m_t$ and $v_t$ and is divided by $\sqrt{\hat v_t}$. Coordinates with large gradients are barely penalized.

</div>
<div class="chain-step solution">
<span>AdamW · take it outside</span>

Moments use $g_t=\nabla L(\theta_{t-1})$ only; decay is applied directly.

$$\theta_t=\theta_{t-1}-\eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}+\lambda\,\theta_{t-1}\right)$$

</div>
</div>

<OverfitClassifier />

</div>

<!--
- The illustration shows a flexible classifier fitting every training point. Its boundary bends around individual examples, leaving a new class 0 sample in the class 1 region. This is a schematic example of overfitting.
- L2 regularization adds λ/2 times the squared norm to the loss. Its gradient λθ pulls every weight toward zero at the same relative rate. That is the intended "weight decay".
- In Adam the penalty gradient goes through the same per-coordinate scaling as the data gradient. A coordinate with a large v gets its penalty divided by a large number, so the decay is uneven. This is the recap arrow "L2 penalty gets rescaled".
- AdamW keeps the moments for the data gradient only and subtracts ηλθ separately, so every coordinate decays by the same factor.
- With λ = 0 AdamW is exactly Adam. We confirm this in the results.
-->

---
class: adaptive-slide adaptive-optimizers
---

# From GD to AdamW

<div class="adaptive-split">
<div class="adaptive-formulas">

<div class="formula-row">
<strong>GD</strong>

$\theta_t=\theta_{t-1}-\eta\,g_t,\quad g_t=\nabla L(\theta_{t-1})$

</div>
<div class="formula-row">
<strong>AdaGrad</strong>

$s_t=s_{t-1}+g_t^2,\quad \theta_t=\theta_{t-1}-\eta\,\dfrac{g_t}{\sqrt{s_t}+\epsilon}$

</div>
<div class="formula-row">
<strong>Adam</strong>

$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad \hat m_t=\dfrac{m_t}{1-\beta_1^{\,t}}$

$v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\quad \hat v_t=\dfrac{v_t}{1-\beta_2^{\,t}}$

$\theta_t=\theta_{t-1}-\eta\,\dfrac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$

</div>
<div class="formula-row">
<strong>AdamW</strong>

$\theta_t=\theta_{t-1}-\eta\left(\dfrac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}+\lambda\,\theta_{t-1}\right)$

</div>

<div class="adaptive-note">

Squares, roots and divisions act per coordinate. Buffers start at zero: $s_0=m_0=v_0=0$.

</div>

</div>

<AdaptiveFlow />

</div>

<!--
Tôn Thất Nhật Minh · adaptive optimizers.

- Read the flow on the right top to bottom. Each arrow is the limitation, each box is the fix.
- GD uses one step size for every coordinate. AdaGrad divides by the root of the summed squared gradients, so steep coordinates take smaller steps.
- That sum only grows, so AdaGrad's steps keep shrinking, and it has no momentum. Adam replaces the sum with exponential averages, keeps a momentum average m, and divides both averages by 1 − βᵗ.
- With an L2 penalty inside the gradient, Adam rescales the penalty too. AdamW subtracts ηλθ directly, outside the moments.
- The bias-correction denominators 1 − β₁ᵗ are what P06 tests. Why do we need them? Because m starts at zero.
-->

---
class: adaptive-slide adaptive-problem
---

# Problem: Adam bias correction

<div class="adam-recap">

**Adam** · $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\quad m_0=v_0=0$

$$\boxed{\hat m_t=\frac{m_t}{1-\beta_1^{\,t}}},\qquad \hat v_t=\frac{v_t}{1-\beta_2^{\,t}},\qquad \theta_t=\theta_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$

</div>

<div class="adaptive-split">
<div>

**Common mean** · Each step has the same expected gradient $\mu$.

**Expected first moment**

$$
\begin{aligned}
\text{Raw mean:}\quad &\mathbb E[m_t]=(1-\beta_1^{\,t})\mu \\
\text{Corrected mean:}\quad &\mathbb E[\hat m_t]=\mu
\end{aligned}
$$

<div class="adaptive-claim">

**First step with $\beta_1=0.9$**

Only **10% of the observed gradient** goes into the raw moment.

$g_1=2\ \Rightarrow\ m_1=0.2,\ \hat m_1=2$

</div>

</div>
<div>

**Invariants** · each within $10^{-12}$

- `uncorrected-expectation` · raw $\mathbb E[m_t]$
- `bias-corrected-mean` · $\mathbb E[\hat m_t]$

| Adversarial case | Raw mean | Corrected mean |
| --- | ---: | ---: |
| $\beta_1=0$ | $-2$ | $-2$ |
| $t=50$, bias $2^{-50}$ | $\approx1$ | $1$ |
| $\beta_1=1-10^{-6}$, $t=1$ | $3{\cdot}10^{-6}$ | $3$ |
| Means $(2,1)$, $\beta_1=\tfrac12$ | $1$ | $4/3$ |

</div>
</div>

<!--
- Say: “Imagine repeating the same setup. At each step, the gradient can vary from run to run, but its average across those runs is the same number, μ. That’s the common mean.”
- Say: “Take the simplest case where every gradient is 2. With β₁ = 0.9, Adam gives the starting zero 90% of the weight on the first step and gives the gradient only 10%. So the raw average says 0.2 even though the signal is 2. That pull toward zero is the bias. Divide by the 0.1 that went to the gradient and you get 2 back.”
- Unroll the update to see that the weight on the starting zero decays to β₁ᵗ. By linearity of expectation and the geometric series, the gradients contribute (1 − β₁ᵗ)μ. Dividing by their total weight restores μ in expectation.
- Adam updates parameters using a ratio of two moments. Both start at zero and can be biased by different amounts, so the raw ratio can produce a larger early step. The results slide shows this effect.
- The checker never runs Adam. It evaluates the closed forms, so the reference is independent of the optimizer code.
- Start from the reference pair (raw expectation, corrected expectation). Replace the corrected field with the raw value to simulate skipping bias correction. Replace the raw field with the corrected value to simulate assuming the raw moment is already unbiased. For the first-step example, the correct pair is (0.2, 2) and the two incorrect pairs are (0.2, 0.2) and (2, 2).
- Regular tasks keep the two targets at least 10⁻⁶ apart, above the 10⁻¹² tolerance. In edge cases where the targets agree within tolerance, generate incorrect submissions by adding 1 to one field at a time.
- Adversarial cases. β₁ = 0: no memory, nothing to correct. t = 50, β₁ = 0.5: the bias 2⁻⁵⁰ is below tolerance, both answers round to 1. β₁ = 0.999999, t = 1: the first weight is 10⁻⁶, which catches an ε in the denominator or an off-by-one step. Changing means (2, 1) with β₁ = 0.5: the hypothesis no longer applies. The corrected moment is a weighted average, (β₁μ₁ + μ₂)/(1 + β₁) = 4/3, not the latest mean 1.
-->

---
class: adaptive-slide adaptive-landscape
---

# Target · Binary logistic regression

Binary logistic regression classifies samples into two classes, 0 and 1.

<div class="adaptive-split">
<div>

**Prediction** · Apply the sigmoid to each logit.

$$z_i=x_i^\top w+b,\qquad p_i=\Pr(y_i=1\mid x_i)=\frac{1}{1+e^{-z_i}}$$

Predict class 1 if $p_i\ge 0.5$ and class 0 otherwise.

**Loss** · Penalize low probability on the observed label $y_i$.

$$\ell_i=-y_i\log p_i-(1-y_i)\log(1-p_i),\qquad L=\frac1n\sum_i\ell_i$$

**Gradient** · Use the prediction error $p_i-y_i$.

$$\nabla_w L=\frac1n\sum_i(p_i-y_i)x_i,\qquad \frac{\partial L}{\partial b}=\frac1n\sum_i(p_i-y_i)$$

</div>
<div>

<ClassifierComparison />

<p class="adaptive-note">Circles show class 0, squares show class 1.</p>

</div>
</div>

<!--
- Prediction: xᵢ is the feature column vector for sample i. The sigmoid maps the linear score zᵢ to a probability. The solid line shows where the trained model assigns probability 0.5. The synthetic cover illustration uses separate data from the benchmark.
- Loss: for sample i, the observed label puts all its mass on one class. Cross-entropy therefore takes the negative log of the probability assigned to that class. Minimizing it rewards higher probability on the observed label. The code evaluates the loss as softplus((1 − 2y)z), so it never takes the log of a rounded probability.
- Gradient: the sigmoid's derivative is σ(1 − σ). It cancels the 1/p and 1/(1 − p) from the log terms, leaving the residual p − y. Chain through z = wᵀx + b for the weights and the intercept.
- Every optimizer starts at zero and gets 150 full-batch steps at learning rate 0.1.
-->

---
class: adaptive-slide adaptive-results
---

# Results and discovery log

**Adam bias correction checker** · Accepted 54/54 reference answers and rejected 100/100 incorrect answers.

<div class="adaptive-results-grid">
<div>

| Seeds 0–2 | First step | Final gap |
| --- | ---: | ---: |
| **Adam, corrected** | 0.100 | $(4.7\text{–}9.2)\times10^{-9}$ |
| **Adam, raw** | 0.316 | $(1.2\text{–}5.8)\times10^{-9}$ |
| AdaGrad | 0.100 | $(0.10\text{–}4.8)\times10^{-3}$ |
| AdamW, $\lambda=0.1$ | 0.100 | $(0.25\text{–}2.9)\times10^{-4}$ |

<span class="evidence-source">First step = largest coordinate change</span>

**Zero weight decay** · AdamW with $\lambda=0$ matches Adam on all three seeds.

**Numerical stability** · Computing loss from logits with `np.logaddexp` avoids $\log(0)$.

<span class="evidence-source">Full batch · η = 0.1 · β₁ = 0.9 · β₂ = 0.999</span>

</div>

<P06LearningCurves />

</div>

<!--
- The checker accepts all 54 reference submissions. The 100 true negatives come from two deliberately incorrect submissions for each of the 50 regular tasks. Each gets one of the two fields right, scores 0.5, and is rejected.
- Compare the two Adam rows. They differ only in the division by 1 − βᵗ. After one step m holds 10% of the gradient and v holds 0.1% of the squared gradient, whose root is 3.2%. The raw first step is √10 ≈ 3.16 times η.
- The curves show seed 0 on a log step axis: every step up to 35, then the checkpoints every 10 steps, so the early steps get most of the width. Circles mark each optimizer's first loss rise: raw Adam at step 8, corrected Adam at step 26, AdamW at step 34; AdaGrad never rises. The top shows training cross-entropy. The log scale below resolves the distance to the exact minimum as both Adam variants converge.
- On this convex problem it recovers and even ends slightly closer to the minimum. So the correction protects the warm-up, not the final answer here. On a nonconvex landscape an early jump could change which minimum we reach; we did not test that.
- Moving gradient: P06 assumes a common mean. In training the gradient changes, so the corrected moment is a weighted average of past gradients, off by exactly β₁(g₁ − g₂)/(1 + β₁) at step 2.
- I learned to evaluate binary cross-entropy directly from logits. A large logit can make the float64 sigmoid round to 0 or 1, and the probability formula then tries to take log(0). With one of each label and a shared logit of either +1000 or −1000, the stable loss gives a mean of 500.
- AdamW with λ = 0 equals Adam exactly. AdaGrad never raises the loss, but its shrinking steps leave the largest gap. AdamW with decay minimizes the penalized loss, not the one we measure.
- These runs use one learning rate, so they do not rank the optimizers in general.
- Handoff to Quang: "Adam converged here. Quang shows a problem where it does not."
-->
