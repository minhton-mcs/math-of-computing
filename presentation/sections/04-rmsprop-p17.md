---
class: rmsprop-slide rmsprop-update
---

# RMSProp rescales each coordinate

So far, every optimizer stepped along the gradient itself. RMSProp keeps the direction, but gives each coordinate its own step size.

<div class="rms-split">
<div class="rms-panel">

**The update**

$$
\begin{aligned}
s_{k+1}&=\rho\,s_k+(1-\rho)\,g_k^2\\
x_{k+1}&=x_k-\eta\,\frac{g_k}{\sqrt{s_{k+1}}+\epsilon}\\
&=x_k-\eta\,P_k^{-1}g_k
\end{aligned}
$$

- $s$ averages the squared gradients of about the last 10 steps ($\rho=0.9$).
- Each gradient is divided by $\sqrt{s}$, its recent typical size: big gradients get smaller steps, small gradients get bigger ones.
- $P_k=\operatorname{diag}(\sqrt{s_{k+1}}+\epsilon)$ writes the same division as a matrix. $\epsilon$ avoids dividing by zero.

</div>
<div>

**What limits the step size?**

<div class="chain">
<div class="chain-step problem">
<span>Plain GD</span>

Each step multiplies the error by $I-\eta H$. It blows up once $\lambda_{\max}(H)>2/\eta$.

</div>
<div class="chain-step problem">
<span>RMSProp</span>

$P$ changes slowly, so near a point we treat it as fixed. The error is then multiplied by $I-\eta P^{-1}H$.

</div>
<div class="chain-step solution">
<span>Same rule</span>

Stable while $\lambda_{\max}(P^{-1}H)<2/\eta$. We compute this eigenvalue the same way as for GD.

</div>
</div>

</div>
</div>

<!--
Phạm Việt Hoàng · RMSProp and P17 · 7:05–7:35

- On the map, this is the "average gradient squares" box. Every coordinate keeps its own average s of squared gradients.
- The step divides the gradient by √s. A coordinate whose gradients are large gets a small step, and a quiet coordinate gets a large one. The direction of each coordinate's step is unchanged.
- The buffer s starts at zero. The denominator uses the new buffer s_{k+1}, even though the gradient is taken at x_k.
- Why the stability rule carries over: P changes slowly compared with x, so over a few steps we freeze it. Then RMSProp is GD on the rescaled problem, and the same 2/η limit applies to P⁻¹H instead of H.
- P⁻¹H is not symmetric, but it has the same eigenvalues as the symmetric P^{-1/2} H P^{-1/2}, so we compute it the same way.
-->

---
class: rmsprop-slide rmsprop-setting
---

# Setting · P17 on a tanh network

We train a tanh network of width four (8 parameters) on 33 samples of $y=\sin(3x)$, using full-batch steps. At every checkpoint we measure one number, the ratio $r$:

$$r=\frac{\text{sharpness}}{\text{largest sharpness the step can handle}}=\frac{\lambda_{\max}}{2/\eta}=\frac{\eta}{2}\,\lambda_{\max}$$

<div class="rms-split rms-split-wide">
<div class="rms-panel">

**What goes into $r$**

- **Sharpness $\lambda_{\max}$** · the largest Hessian eigenvalue: how strongly the loss curves in its sharpest direction.
- **$2/\eta$** · the sharpest curve a step of size $\eta$ can handle.
- **GD** uses $\lambda_{\max}(H)$. **RMSProp** uses the rescaled $\lambda_{\max}(P^{-1/2}HP^{-1/2})$.

</div>
<div class="rms-panel">

**How to read $r$**

- $r<1$ · stable, the error shrinks.
- $r=1$ · the edge of stability.
- $r>1$ · each step overshoots and the error grows.

</div>
</div>

<div class="rms-traps">

**Warm-up trap** · $s$ starts at $0$, so RMSProp's first $r$ is too high. We read its start at step 50. **Saddle trap** · where $g=0$, $P=\epsilon I$ gives $r=5\times10^{5}$, yet nothing moves: "not applicable", not "unstable".

</div>

<span class="evidence-source">50 seeds · 1,000 steps · GD η = 1 · RMSProp η = 0.01, ρ = 0.9 · eigenvalues checked on the dense Hessian</span>

<!--
Phạm Việt Hoàng · 7:35–8:10

- The whole problem is one number. r compares how sharp the loss is with how sharp a curve the step size can survive. The edge of stability (Cohen et al.) says training drifts until r reaches 1 and then stays there.
- The P17 prediction: r starts below 0.9, ends with a median between 0.9 and 1.1, and the loss still falls.
- The sharpness comes from Hessian–vector products and power iteration. The checker recomputes every eigenvalue from the dense 8 × 8 Hessian, an independent route.
- Warm-up: s starts at zero, so the first RMSProp steps divide by a tiny root, and the first r is inflated by about √10. That is why we read RMSProp's start at step 50.
- Saddle: at an exact saddle the gradient is zero, so s stays at zero and P = εI. The ratio is huge, but the step is zero and nothing moves. The checker expects "not applicable", not "unstable".
-->

---
class: rmsprop-slide rmsprop-results
---

# Results · r settles at 1 for both

The chart tracks the ratio $r$ from the previous slide over 1,000 training steps. The dashed line $r=1$ is the stability limit.

<div class="rms-results">
<div>
<EdgeOfStabilityChart />
<span class="evidence-source">Seed 0 · GD η = 1 · RMSProp η = 0.01 · r every 5 steps</span>
</div>
<div>

**How to read the chart**

<ul class="rms-swatches">
<li style="--c: #c27c00"><b>GD</b> · <em>r</em> crosses 1, then overshoots and drops back, again and again.</li>
<li style="--c: #00875f"><b>RMSProp</b> · after a jumpy start, <em>r</em> settles on 1 and stays.</li>
<li class="dashed" style="--c: #7d8590"><b>RMSProp, raw H</b> · the same run, with <em>r</em> from the raw Hessian H. It stays near 0.</li>
</ul>

<div class="rms-panel rms-conclusion">

**Conclusion**

Both settle at the edge of stability, $r=1$. For RMSProp, only the green line reaches it. The grey line, RMSProp with raw H, stays near 0. All 50 seeds agree: checker 53/53 passed.

</div>

</div>
</div>

<!--
Phạm Việt Hoàng · 8:10–8:50

- Amber, GD: r starts at 0.17 and the network sharpens slowly. It crosses 1 near step 480, overshoots, and falls back, near steps 660 and 870. Each time it climbs back toward 1. That is the edge of stability.
- Green, RMSProp: the warm-up spike peaks at 3.58 at step 115, off the top of the chart. After about step 200 it sits on 1 and stays inside the band.
- Grey dashed: the same RMSProp run, measured with the raw Hessian. It stays below 0.02 and would wrongly say RMSProp is far from the limit. For RMSProp only the rescaled sharpness marks the edge.
- All 50 seeds: GD starts at r = 0.16–0.19 and ends at 0.978–1.074; RMSProp starts at 0.11–0.21 (read at step 50, after warm-up) and ends at 0.994–1.006. Every seed starts below 0.9 and ends inside the band, so all 50 are classified as observed for both methods.
- The checker passes 53 of 53 cases: 50 seeds plus 3 adversarial cases, including the saddle.
- Handoff to Minh: "RMSProp keeps a running average of squared gradients. Minh starts from AdaGrad, which keeps their sum, and builds up to Adam."
-->
