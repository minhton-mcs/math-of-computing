---
speaker: C
---

# AMSGrad keeps the largest squared-gradient average

Both online updates project onto the feasible interval after taking a step.

$$
\begin{aligned}
\text{Adam}\quad
x_{t+1}&=\Pi_{[-1,1]}\!\left(x_t-\alpha_t
  \frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}\right),\\
\text{AMSGrad}\quad
u_t&=\max(u_{t-1},v_t),\\
x_{t+1}&=\Pi_{[-1,1]}\!\left(x_t-\alpha_t
  \frac{m_t}{\sqrt{u_t}+\epsilon}\right).
\end{aligned}
$$

The running maximum keeps the denominator from shrinking after a gradient spike.

<!--
Speaker C · 10:35–11:05
These equations match the Arena comparison: bias-corrected Adam and the original Reddi-style AMSGrad moment convention with the configured epsilon. The standard P11 checker also exercises Reddi's original Adam recurrence without bias correction.
-->

---
speaker: C
---

# Setting · P11 places a gradient spike in each cycle

The feasible interval is $[-1,1]$. Each three-step cycle has slopes

$$
\underbrace{C,\;-1,\;-1}_{\text{cycle}},\qquad
\text{net slope}=C-2.
$$

- **Question** · For $C>2$, which optimizer approaches the hindsight optimum $x^\star=-1$?
- **Checks** · Endpoint, average regret and the comparator obtained from the net slope.
- **Edge case** · At $C=2$, the cumulative loss is flat over complete cycles.

<!--
Speaker C · 11:05–11:40
Explain why a positive summed slope minimizes the cumulative linear loss at the left endpoint. In the demonstrated Arena setting beta_1 = 0, beta_2 = 1/(1+C²), and alpha_t = alpha/sqrt(t). Average regret compares the online losses with the fixed hindsight comparator. A negative cycle slope reverses the comparator.
-->

---
speaker: C
---

# Results · AMSGrad moves toward the better boundary

The optimum is $-1$. The observed outcomes after **993** updates on seed 0 were

| Method | Final iterate | Average regret |
| --- | ---: | ---: |
| Bias-corrected Adam | $+1.0000$ | 4.5052 |
| Reddi-style AMSGrad | $-0.9956$ | 0.0919 |

**P11 checker · 55/55 cases passed.** The measured seed-0 summary also passed all four P11 invariants.

<span class="evidence-source">Arena seed 0 · same sequence and budget for both methods.</span>

<!--
Speaker C · 11:40–12:20
Sources: results/arena.json, results/p11-experiment-seed-0.json and the math-check case report. Clarify that this is finite-run evidence on the designated construction. Handoff: the Arena puts this test next to the quadratic, logistic, MLP and Rosenbrock comparisons.
-->
