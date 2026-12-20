---
speaker: E
---

# SGD uses a sampled gradient

On the stochastic quadratic, the gradient is $Hx_k+\xi_k$. The noise has mean zero and covariance $C/B$, with batch size $B$.

$$
x_{k+1}=x_k-\eta(Hx_k+\xi_k)=Ax_k-\eta\xi_k,
\qquad A=I-\eta H.
$$

The new noise is independent of $x_k$, so the cross terms vanish:

$$
\Sigma_{k+1}=A\Sigma_k A^\top+\eta^2 C/B.
$$

> Same update as GD, fed a noisy gradient. The iterates settle into a **cloud** around the minimum, not a point.

<!--
Speaker E · 5:20–5:50 (30 s)
- "Thanks, A. On the map, this is the 'sample gradients' arrow. Same quadratic, same step rule. The only change is that every gradient is now an estimate."
- Point at A = I − ηH: it is exactly GD's multiplier. The new piece is the noise term −ηξ_k.
- Why the cross terms vanish: x_k depends only on ξ_0 … ξ_{k−1}, so it is independent of ξ_k, and ξ_k has mean zero.
- Key message: the mean still goes to zero like GD, but the covariance does not. It settles at a floor.
-->

---
speaker: E
---

# Setting · P19 asks for the stationary covariance

What covariance remains near the minimum? The fixed point of the recursion, unique when every $|1-\eta\lambda_i|<1$.

$$
\Sigma=A\Sigma A^\top+\eta^2 C/B.
$$

- **Scalar case** · $\sigma^2=\frac{\eta c}{B\lambda(2-\eta\lambda)}$, while small-step theory gives $\frac{\eta c}{2B\lambda}$. The exact floor is larger by $2/(2-\eta\lambda)$.
- **No finite Σ** · Cauchy noise · $\eta\lambda_i=2$ · $\lambda_i=0$, a random walk even with $\eta<2/L$.
- **Checks** · Residual, an independent eigenbasis closed form, symmetry and PSD.

<!--
Speaker E · 5:50–6:25 (35 s)
- The answer is a fixed point: set Σ_{k+1} = Σ_k. It exists and is unique when every multiplier satisfies |1 − ηλ_i| < 1.
- Scalar formula: say "two minus eta lambda". The small-step (continuous / Ornstein–Uhlenbeck) theory drops that, which is fine only when ηλ is tiny.
- Failure cases in one breath: heavy tails, sitting on the 2/L boundary, and a flat direction. The flat one is the trap: η < 2/L is NOT enough. Every eigenvalue needs 0 < ηλ_i < 2.
- The checker never calls SciPy. It rebuilds Σ from the eigenbasis closed form, so the reference and the checker are independent routes.
-->

---
speaker: E
---

# Results · The finite step raises the noise floor

$H=\operatorname{diag}(1,3)$, $\eta=0.4$, $B=2$ · variance in each mode

| Mode | $\eta\lambda$ | Small-step theory | Discrete Lyapunov | Measured |
| --- | ---: | ---: | ---: | ---: |
| Slow, $\lambda=1$ | 0.4 | 0.100 | **0.125** | 0.123–0.127 |
| Fast, $\lambda=3$ | 1.2 | 0.033 | **0.083** | 0.082–0.084 |

> **Answer to P19** · A cloud centred at the minimum, with covariance given by the discrete Lyapunov equation. It grows with $\eta$, shrinks with $B$, and blows up as any $\eta\lambda_i\to 0$ or $2$.

Whole-matrix error: Lyapunov **0.5–1.5%**, small-step **36–37%**.

**P19 checker · 54/54 cases passed** (50 seeded + 4 adversarial). Under Cauchy noise the running second moment never settles.

<span class="evidence-source">Arena seeds 0–2 · 20,000 updates · first 200 discarded · relative Frobenius error.</span>

<!--
Speaker E · 6:25–7:05 (40 s)
- Read the fast row: the small-step theory predicts 0.033 but we measured 0.083, 2.5 times larger. That is exactly 2/(2 − ηλ) = 2/0.8 from the previous slide.
- In the slow mode the factor is only 1.25 (0.100 → 0.125). The bigger ηλ, the more the small-step theory under-predicts.
- Read the answer box aloud. It answers the P19 question on the overview map.
- The discrete solution sits inside the measured range for all three seeds. The leftover 0.5–1.5% is sampling error.
- Cauchy (H = 1, η = 0.5): the running second moment jumps around (seed 0: 10 → 515 → 3,327 → 1,949 → 19,010). There is no number to converge to, so the checker expects a classification, not a matrix.
- Handoff to D, the map's "scale each coordinate" arrow: "SGD changes the gradient that goes into the update. RMSProp changes how each coordinate uses that gradient. Over to D."
-->
