---
speaker: B
---

# Adam averages direction and squared gradients

Start with $m_0=v_0=0$. At update $t$, use the gradient $g_t$.

$$
\begin{aligned}
m_t&=\beta_1 m_{t-1}+(1-\beta_1)g_t,
&\widehat m_t&=\frac{m_t}{1-\beta_1^t},\\
v_t&=\beta_2 v_{t-1}+(1-\beta_2)g_t^2,
&\widehat v_t&=\frac{v_t}{1-\beta_2^t},\\
x_{t+1}&=x_t-\eta\,\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
\end{aligned}
$$

**AdaGrad** accumulates $g_t^2$ over time. **AdamW** adds a separate decay step $-\eta\lambda x_t$.

<!--
Speaker B · 8:50–9:20
Point out that the buffers and divisions are coordinatewise. Adam's correction divides by the sum of the weights accumulated so far. In the implemented AdamW adapter the decay uses x_t and is separate from both moment updates.
-->

---
speaker: B
---

# Setting · P06 isolates first-moment bias

Assume the scalar gradients have common mean $\mu$ and the first moment starts at zero.

$$
m_t=(1-\beta_1)\sum_{k=1}^{t}\beta_1^{\,t-k}g_k.
$$

- **Question** · What are $\mathbb E[m_t]$ and $\mathbb E[\widehat m_t]$?
- **Checks** · Compare both expectations against their independent closed forms.
- **Edge case** · Change the mean between the first two gradients. What mean does the correction recover?

<!--
Speaker B · 9:20–9:55
Unroll the recurrence and take expectations. The geometric sum gives the finite weight total 1−beta_1^t. The expectation derivation only requires a common mean, so independence of the gradients is unnecessary. Logistic regression is a companion experiment with changing gradients.
-->

---
speaker: B
---

# Results · Bias correction recovers a constant mean

$$
\mathbb E[m_t]=(1-\beta_1^t)\mu,\qquad
\mathbb E[\widehat m_t]=\mu.
$$

**P06 checker · 54/54 cases passed.** At $\beta_1=0.5$ with two means $2$ and $1$, the corrected expectation is $4/3$.

In the companion logistic runs, the corrected moment differed from the current gradient at step two by **0.0056–0.0226** in norm, as the two-step recurrence predicted.

<span class="evidence-source">P06 changing-mean checker case and three logistic runs in the Arena.</span>

<!--
Speaker B · 9:55–10:35
Sources: docs/problems/P06.md, the math-check case report and results/P06-experiment-seed-{0,1,2}.json. The corrected moment at step two is a weighted average of the first two gradients. With a changing mean, its expectation is a weighted average of the two means. Handoff to C: can adaptive scaling still drive a bias-corrected optimizer toward the wrong point?
-->
