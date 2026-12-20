---
speaker: D
---

# RMSProp rescales each coordinate

With current full-batch gradient $g_k$, RMSProp updates its average of squared gradients before taking the step.

$$
\begin{aligned}
s_{k+1}&=\rho s_k+(1-\rho)g_k^2,\\
P_k&=\operatorname{diag}\big(\sqrt{s_{k+1}}+\epsilon\big),\\
x_{k+1}&=x_k-\eta P_k^{-1}g_k.
\end{aligned}
$$

Squaring and taking square roots act coordinatewise. GD is the comparison with $P_k=I$.

<!--
Speaker D · 7:05–7:35
The adapter starts the squared-gradient buffer at zero. The denominator uses the new buffer s_{k+1}, even when the Hessian is evaluated at x_k. Setting P_k = I recovers GD.
-->

---
speaker: D
---

# Setting · P17 measures sharpness on a small MLP

Train a width-four tanh MLP on 33 samples of $y=\sin(3x)$. Estimate the top eigenvalue with Hessian-vector products.

$$
r_{\rm GD}=\frac{\eta}{2}\lambda_{\max}(H_k),\qquad
r_{\rm RMSProp}=\frac{\eta}{2}\lambda_{\max}(P_k^{-1/2}H_kP_k^{-1/2}).
$$

- **Question** · Does the governing ratio rise and settle near $1$?
- **Checks** · Eigenpair accuracy, the ratio trajectory and stationarity at a saddle.

<!--
Speaker D · 7:35–8:10
The symmetric preconditioned matrix has the same eigenvalues as P_k^{-1} H_k. The checker uses a post-warm-up checkpoint for the RMSProp rise condition. The near-saddle quartic probe tests the limits of Hessian-only reasoning. Source: docs/problems/P17.md.
-->

---
speaker: D
---

# Results · Both governing ratios approach one

| Method | Range of final-window medians | Runs classified as observed |
| --- | ---: | ---: |
| Full-batch GD | 0.978–1.074 | 50/50 |
| RMSProp | 0.994–1.006 | 50/50 |

**P17 checker · 53/53 cases passed.** At the exact saddle, the gradient was zero and the iterate stayed put.

<span class="evidence-source">50 regular seeds under the P17 checker settings · GD step 1 · RMSProp step 0.01.</span>

<!--
Speaker D · 8:10–8:50
Sources: docs/DISCOVERY_LOG.md and the current math-check case report. The 50 cases report both trajectory classifications and all 53 include three adversarial cases. RMSProp's raw Hessian can stay far below the threshold even as its preconditioned ratio approaches one. Handoff to B: RMSProp averages gradient magnitude. Adam also averages direction.
-->
