---
speaker: A
---

# GD scales each curvature mode

For a quadratic with symmetric Hessian $H$, the update uses the full gradient $Hx$.

$$
f(x)=\tfrac12 x^\top Hx,
\qquad x_{k+1}=x_k-\eta Hx_k.
$$

In an eigenvector direction with eigenvalue $\lambda_i$, the coordinate $z_i$ follows

$$
z_{i,k+1}=(1-\eta\lambda_i)z_{i,k}.
$$

The sign predicts a change of direction. The magnitude predicts shrinkage or growth.

<!--
Speaker A · 2:00–2:35
Diagonalize H with an orthogonal eigenbasis. Identify the gradient, step size and multiplier. All three GD questions use this quadratic or its L-smoothness bound.
-->

---
speaker: A
---

# Setting · Three questions on one quadratic

Let $L$ and $\mu$ be the largest and smallest eigenvalues of $H$.

| Anchor | Question | What the checker probes |
| --- | --- | --- |
| **P01 · Optimal step** | Which $\eta$ minimizes the worst-mode contraction? | Balance the endpoint multipliers. Test $\kappa=10^6$ and $\mu=0$. |
| **P03 · Divergence** | Does the top mode grow above $2/L$? | Check its initial amplitude and the exact boundary. |
| **P04 · Sufficient decrease** | What decrease does $0<\eta\le 1/L$ guarantee? | Check the descent inequality and a too-large step. |

<!--
Speaker A · 2:35–3:15
P01 assumes strong convexity. At mu = 0 the flat mode rules out uniform linear contraction and a unique minimax step. In P03, the top mode can only grow when excited. Explain each threshold: 1/L guarantees the stated decrease and 2/L is the top-mode stability boundary.
-->

---
speaker: A
---

# Results · The step size and the initial mode matter

| Anchor | Prediction and outcome | Cases passed |
| --- | --- | ---: |
| **P01** | $\eta^*=2/(L+\mu)$. At $\kappa=20$, predicted and measured contraction were both $0.904762$ across three seeds. | 52/52 |
| **P03** | At $\eta=2/L$, the top mode oscillates with fixed magnitude. Above it, an excited top mode grows. | 52/52 |
| **P04** | Checked $f(x_{k+1})\le f(x_k)-\tfrac\eta2\lVert\nabla f(x_k)\rVert^2$ for safe steps. A top-mode case above $2/L$ increased loss. | 52/52 |

<span class="evidence-source">P01 measurement from Arena seeds 0–2. Case counts from the anchor checker.</span>

<!--
Speaker A · 3:15–3:50
Use results/arena.json (P01, seeds 0–2, L = 20, mu = 1, 60 steps) and the math-check case report. The measured P01 factor uses successive square-root losses. P03 and P04 are checker-backed classifications. With a missing top component, the next excited mode determines the observed behavior.
-->

---
speaker: A
---

# Heavy-ball carries the previous step forward

Write $v_k=x_k-x_{k-1}$ for the previous displacement. Start with $v_0=0$.

$$
\text{Heavy-ball}\quad v_{k+1}=\beta v_k-\eta\nabla f(x_k),
\qquad x_{k+1}=x_k+v_{k+1}.
$$

Nesterov uses the same velocity rule with a look-ahead gradient.

$$
\text{Nesterov}\quad v_{k+1}=\beta v_k-\eta\nabla f(x_k+\beta v_k).
$$

<!--
Speaker A · 3:50–4:25
Point to the two gradient evaluation points. The P02 anchor studies heavy-ball on a strongly convex quadratic. Nesterov is a companion adapter and appears in the Rosenbrock Arena comparison.
-->

---
speaker: A
---

# Setting · P02 tunes momentum by its modal roots

For $0<\mu\le\lambda\le L$, a heavy-ball mode satisfies

$$
z_{k+1}=(1+\beta-\eta\lambda)z_k-\beta z_{k-1}.
$$

- **Question** · Which $\eta$ and $\beta$ minimize the worst modal root magnitude?
- **Checks** · Match the optimal parameters and the roots at $\mu$ and $L$.
- **Edge cases** · At $\kappa=1$, momentum vanishes. At $\kappa=10^6$, the optimal rate is close to one.

<!--
Speaker A · 4:25–4:50
Use the characteristic polynomial r² − (1 + beta − eta lambda)r + beta = 0. Explain why a repeated endpoint root can leave a polynomial transient on top of the spectral rate. See docs/problems/P02.md for the root checks and their tolerances.
-->

---
speaker: A
---

# Results · Momentum improves the quadratic rate

$$
\eta^*=\frac{4}{(\sqrt L+\sqrt\mu)^2},\qquad
\beta^*=q^2,\qquad q=\frac{\sqrt\kappa-1}{\sqrt\kappa+1}.
$$

| Method at $\kappa=100$ | Theoretical rate | Measured factor |
| --- | ---: | ---: |
| GD | 0.9802 | 0.9802 |
| Heavy-ball | 0.8182 | 0.8299 |

**P02 checker · 52/52 cases passed.** The finite-window measurement includes the transient.

<span class="evidence-source">Arena seeds 0–2 · 80 gradient evaluations per optimizer · median measured factor.</span>

<!--
Speaker A · 4:50–5:20
Source: results/arena.json, P02. The finite-window factor is estimated from square-root loss and the optimal heavy-ball endpoints have repeated roots. Both methods used the same per-run budget. Handoff to E: how does the picture change when every gradient is an estimate?
-->
