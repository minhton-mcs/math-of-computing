---
speaker: C
---

# What the shared Arena measured

**21 scenario runs** across seven scenarios and three seeds. The scenarios cover five landscapes, with selected optimizers and settings for each.

| Example | What the saved runs showed |
| --- | --- |
| **Noisy Rosenbrock · 200 updates** | Final clean loss was 3.72–3.93 for GD and SGD and 2.13–2.47 for Nesterov. |
| **MLP · GD with step size 2** | Two seeds completed 3,000 steps. Seed 1 diverged at step 306. |

**Anchor checker · 424/424 cases passed.** All eight anchors still await verified status.

<span class="evidence-source">Arena seeds 0–2 and the anchor checker CLI.</span>

<!--
Speaker C · 12:20–13:20
Source: results/arena.json. Seven scenarios are P01, P02, P06, P11, P17, P19 and noisy Rosenbrock. Quadratic objectives are reused for P01, P02 and P19. On Rosenbrock the GD and SGD traces coincide because the runner supplies the same noisy gradient and same step size. Nesterov uses the same step and gradient evaluation budget, with momentum 0.8. The matched settings support the finite-budget comparison. The full project verification CLI returns a failing summary while any required anchor lacks verified metadata, even though every executed case passes.
-->
