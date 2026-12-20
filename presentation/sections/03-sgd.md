---
speaker: E
---

# SGD uses a sampled gradient

On the stochastic quadratic, the gradient is $Hx_k+\xi_k$. The noise has mean zero and covariance $C/B$, with batch size $B$.

$$
x_{k+1}=x_k-\eta(Hx_k+\xi_k)=Ax_k-\eta\xi_k,
\qquad A=I-\eta H.
$$

For independent noise, taking covariance gives

$$
\Sigma_{k+1}=A\Sigma_k A^\top+\eta^2 C/B.
$$

<!--
Speaker E · 5:20–5:50
The step rule matches GD with a different gradient input. Explain why independent zero-mean noise removes cross terms. Rosenbrock is a companion Arena landscape with changing curvature.
-->

---
speaker: E
---

# Setting · P19 asks for the stationary covariance

- **Given** · $H$, noise covariance $C/B$, and a constant step size $\eta$.
- **Find** · The stationary covariance when $\rho(A)<1$ and the noise has finite variance.
- **Check** · Substitute into the discrete Lyapunov equation and verify symmetry and positive semidefiniteness.

$$
\Sigma=A\Sigma A^\top+\eta^2 C/B.
$$

Cauchy noise removes finite variance. A noisy flat mode can become a random walk.

<!--
Speaker E · 5:50–6:25
Work the scalar case quickly: sigma² = eta²(c/B)/(1-(1−eta lambda)²). The exact discrete solution retains the factor (2−eta lambda) in the denominator. Cauchy noise yields the undefined-noise-covariance classification, while a stability boundary or a singular case is classified separately.
-->

---
speaker: E
---

# Results · The discrete covariance matches the samples

| Prediction | Relative error against empirical covariance |
| --- | ---: |
| Discrete Lyapunov solution | **0.5–1.5%** |
| Continuous small-step approximation | **35.9–37.0%** |

**P19 checker · 54/54 cases passed.** The heavy-tailed case is classified as having undefined covariance.

<span class="evidence-source">Arena seeds 0–2 · 20,000 updates · first 200 discarded · relative Frobenius error.</span>

<!--
Speaker E · 6:25–7:05
Source: results/arena.json, P19. H = diag(1, 3), eta = 0.4, B = 2, C has unit diagonal and 0.4 off-diagonal terms. The discrete solution accounts for the finite step. Handoff to D: SGD changes the gradient supplied to the update. RMSProp changes how each coordinate uses that gradient.
-->
