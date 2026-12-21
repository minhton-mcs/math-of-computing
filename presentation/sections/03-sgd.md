---
speaker: E
---

# SGD uses a sampled gradient

On a quadratic, the exact gradient $Hx$ lets us compute the stationary covariance.

On the stochastic quadratic, the gradient is $Hx_k+\xi_k$. The noise has mean zero and covariance $C/B$, where $C$ is the covariance for one sample and $B$ is the batch size.

$$
x_{k+1}=x_k-\eta(Hx_k+\xi_k)=\underbrace{Ax_k}_{\text{pull}}-\underbrace{\eta\xi_k}_{\text{kick}},
\qquad A=I-\eta H.
$$

$\Sigma$ = covariance of $x$, the size of the cloud. The new noise is independent of $x_k$, so the cross terms vanish:

$$
\Sigma_{k+1}=\underbrace{A\Sigma_k A^\top}_{\text{pull shrinks}}+\underbrace{\eta^2 C/B}_{\text{kick adds}}.
$$

> With a stable step and finite noise covariance, the iterates retain a spread around the minimum. Its covariance is the **noise floor**.

<!--
Speaker E · about 35 s
- "Thanks, A. On the map, this is the 'sample gradients' arrow. Same quadratic, same step rule. The only change is that every gradient is now an estimate."
- Why the bowl: the true slope Hx is known, so the floor can be computed exactly and checked. A smooth loss with a positive definite Hessian admits a local quadratic approximation.
- The gradient SGD sees is Hx plus noise ξ: zero on average, size C/B. C = covariance for one sample; averaging B samples divides it by B.
- The update splits in two: Ax_k is the pull (A = I − ηH, exactly GD's multiplier), −ηξ_k is a random kick.
- Σ = covariance of x, the size of the cloud. Each step the pull shrinks it (AΣAᵀ) and the kick adds η²C/B. No mixed pull × kick term: the new kick is independent of x and averages to zero.
- The pull only shrinks if 1 − ηλ is smaller than one in size (λ = how steep the bowl is in that direction). Back to that on the next slide.
- Box: the average still goes to the minimum like GD, but the spread never reaches zero. That spread is the noise floor: the persistent spread at a fixed step size.
-->

---
speaker: E
---

# Setting · P19 asks for the stationary covariance

**How high is the noise floor?** With finite noise covariance and $|1-\eta\lambda_i|<1$ in every mode, it is the unique fixed point of the recursion.

$$
\Sigma=A\Sigma A^\top+\eta^2 C/B.
$$

- **Scalar case** · $\sigma^2=\frac{\eta c}{B\lambda(2-\eta\lambda)}$, while small-step theory gives $\frac{\eta c}{2B\lambda}$. The exact floor is larger by $2/(2-\eta\lambda)$.
- **Failure cases** · Cauchy noise has no variance. A noisy mode with $\eta\lambda_i=2$ or $\lambda_i=0$ has no finite stationary covariance.
- **Checks** · Residual, an independent eigenbasis closed form, symmetry and PSD.

<!--
Speaker E · about 35 s
- P19 asks: how high is that noise floor? It is the fixed point: the pull shrinks the cloud exactly as much as the kick grows it. Unique when every multiplier 1 − ηλ is smaller than one in size.
- Scalar case: one direction, so everything is a single number. Point at the formula; don't read it out. The only difference from small-step theory is the term 2 − ηλ, which small-step theory replaces by 2 (fine only for tiny steps). So the real floor is higher by 2/(2 − ηλ), and slide 3 tests that factor.
- No finite Σ: an answer is only useful if we know when it applies. Cauchy noise (required edge case): no variance. ηλ = 2: the pull stops shrinking. λ = 0: a flat direction, no pull, a random walk.
- The trap: η < 2/L (L = steepest λ) is not enough. It only stops the step from being too big; a flat direction has no pull, so the check passes but the spread grows forever. Every direction needs 0 < ηλ < 2.
- Checks: the checker never calls SciPy. It rebuilds Σ from the eigenbasis closed form, and checks that Σ satisfies the equation and is symmetric with no negative variance.
-->

---
speaker: E
---

# Results · The finite step raises the noise floor

$H=\operatorname{diag}(1,3)$, $C=\begin{bmatrix}1&0.4\\0.4&1\end{bmatrix}$, $\eta=0.4$, $B=2$ · variance in each mode

| Mode | $\eta\lambda$ | Small-step theory | Discrete Lyapunov | Measured |
| --- | ---: | ---: | ---: | ---: |
| Slow, $\lambda=1$ | 0.4 | 0.100 | **0.125** | 0.123–0.127 |
| Fast, $\lambda=3$ | 1.2 | 0.033 | **0.083** | 0.082–0.084 |

> **Answer to P19** · Noise floor here: **0.125** (slow) and **0.083** (fast). In general, a cloud centred at the minimum, with covariance given by the discrete Lyapunov equation. In a noisy mode, variance grows as $\eta\lambda_i\to2$, or as $\lambda_i\to0$ at fixed $\eta$.

Whole-matrix error: Lyapunov **0.5–1.5%**, small-step **36–37%**.

**P19 checker · 54/54 cases passed** (50 seeded + 4 adversarial). Under Cauchy noise the running second moment never settles.

<span class="evidence-source">Arena seeds 0–2 · 20,000 updates · first 200 discarded · relative Frobenius error.</span>

<!--
Speaker E · about 40 s
- Test bowl: H = diag(1, 3), step 0.4, batch 2.
- Read the fast row: small-step theory predicts 0.033, the exact variance is 0.083, 2.5 times larger: exactly 2/0.8 from the previous slide. Slow mode: only 1.25 (0.100 → 0.125). The bigger ηλ, the more small-step theory under-predicts.
- Answer box: "So, how high is the noise floor? For our bowl, 0.125 and 0.083." Then read the general answer.
- Lyapunov is within 0.5–1.5% (sampling error); small-step is off by 36–37%, so it makes SGD look more precise than it is. To lower the real floor: smaller step or bigger batch.
- Checker: 54/54. Cauchy: the second moment never settles (seed 0: 10 → 515 → 3,327 → 1,949 → 19,010), so the checker expects a classification, not a number.
- Handoff to D: "SGD changes the gradient that goes into the update. RMSProp changes how each coordinate uses that gradient. Over to D."
-->
