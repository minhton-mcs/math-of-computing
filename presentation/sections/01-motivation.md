---
speaker: A
---

# Motivation · Same gradient, different outcome

Gradient descent on $f(x)=x^2$ from $x_0=1$. Only the step size changes.

<div class="opening-paths">
  <div><strong>Small step · η = 0.25</strong><span>1 → 0.5 → 0.25 → 0.125</span></div>
  <div><strong>Large step · η = 1.25</strong><span>1 → −1.5 → 2.25 → −3.375</span></div>
</div>

- Step size, momentum and adaptivity are usually tuned by trial and error.
- On simple landscapes, convergence theory predicts the outcome **exactly**.
- We test where those predictions hold, and where noise or adaptive scaling breaks them.

<!--
Speaker A · 0:10–0:35
These are exact GD iterates. Ask the audience why one run settles and the other explodes. Do not give the answer yet: the multiplier 1 − 2η returns on the closing slide. Every block of the talk asks the same kind of question for a different optimizer.
-->

---
speaker: A
---

# Where the syllabus enters

| Course idea | What it lets us predict |
| --- | --- |
| **Calculus and matrix calculus** | Gradients set the direction. The Hessian describes how slope changes. |
| **Linear algebra** | Eigenvalues expose the stiff directions of a quadratic. |
| **Numerical analysis** | Conditioning controls rates. Stability limits the step size. |
| **Probability** | Gradient noise can leave a persistent covariance around a minimum. |

> We turn each prediction into a seeded problem with a checker.

<!--
Speaker A · 0:35–1:00
Use the opening example to contrast the slope, which sets the update direction, and curvature, which limits the step. Later the SGD block adds randomness and the MLP block estimates curvature through Hessian-vector products.
-->

---
speaker: A
---

# How the work is divided

| Package | Optimizer implementation | Landscape and anchor ownership |
| --- | --- | --- |
| **A** | GD, heavy-ball, Nesterov | Quadratic · P01, P02, P03, P04 |
| **E** | SGD | Stochastic quadratic and Rosenbrock · P19 |
| **D** | RMSProp | Small tanh MLP · P17 |
| **B** | AdaGrad, Adam, AdamW | Logistic regression and scalar gradient sequence · P06 |
| **C** | AMSGrad | Reddi online sequence · P11 |

Each package owns its derivations, seeded instances, checker and worked solutions. The team shares the benchmark harness and discovery log.

<!--
Speaker A · 1:00–1:25
Introduce members in A, E, D, B, C order. The rows follow the approved work packages from docs/PROJECT_SPEC.md. Mention the shared optimizer interface and shared result format. P11 uses B's Adam, P17 uses A's GD and P19 uses A's quadratic.
-->

---
speaker: A
---

# How the optimizer questions connect

<div class="optimizer-map">
  <article class="map-gd">
    <h3>Gradient descent</h3>
    <p><b>P01</b> How fast can GD contract?</p>
    <p><b>P03</b> When does GD diverge?</p>
    <p><b>P04</b> When is decrease guaranteed?</p>
  </article>
  <div class="map-link map-momentum"><span>Add momentum</span><b aria-hidden="true">→</b></div>
  <article class="map-hb">
    <h3>Heavy-ball</h3>
    <p><b>P02</b> What is the optimal momentum rate?</p>
    <small>Nesterov evaluates a look-ahead gradient.</small>
  </article>
  <div class="map-link map-noise"><span>Sample gradients</span><b aria-hidden="true">→</b></div>
  <article class="map-sgd">
    <h3>SGD</h3>
    <p><b>P19</b> What covariance remains near the minimum?</p>
  </article>
  <div class="map-link map-scale"><span>Scale each coordinate</span><b aria-hidden="true">↓</b></div>
  <article class="map-rmsprop">
    <h3>GD and RMSProp</h3>
    <p><b>P17</b> Which sharpness governs stability?</p>
  </article>
  <div class="map-link map-direction"><span>Average direction</span><b aria-hidden="true">←</b></div>
  <article class="map-adam">
    <h3>Adam</h3>
    <p><b>P06</b> When does bias correction recover the mean?</p>
    <small>Companion methods · AdaGrad and AdamW</small>
  </article>
  <div class="map-link map-memory"><span>Keep peak scale</span><b aria-hidden="true">←</b></div>
  <article class="map-amsgrad">
    <h3>Adam and AMSGrad</h3>
    <p><b>P11</b> Can adaptive steps favor the wrong boundary?</p>
  </article>
</div>

<!--
Speaker A · 1:25–2:00
Follow the top row left to right, then the bottom row right to left. The arrows name the conceptual handoffs in the talk. Each block presents the update, its anchor setting and its results. The shared Arena then compares selected configurations across the five landscapes.
-->
