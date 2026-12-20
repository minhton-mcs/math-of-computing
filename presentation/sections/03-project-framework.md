---
class: project-framework
---

# What each problem must cover

Each prediction becomes a problem that a machine can check.

<ol class="framework-terms">
  <li><strong>Optimizer</strong><span>update rule</span></li>
  <li><strong>Landscape</strong><span>loss and gradient</span></li>
  <li><strong>Problem</strong><span>prediction, reference</span></li>
  <li><strong>Checker</strong><span>grades each answer</span></li>
</ol>

<div class="framework-cards">
<section>

## Invariants

At least two named identities or inequalities, each checked separately.

**P01** · GD with the optimal step $\eta^\star = 2/(L+\mu)$

- $\max_i |1-\eta^\star\lambda_i| = (\kappa-1)/(\kappa+1)$
- $1-\eta^\star\mu = -(1-\eta^\star L)$

</section>
<section>

## Adversarial cases

At least two. One is degenerate, ill-conditioned, or reasoning-breaking.

**P01** · both from the lecturer brief

- $\kappa = 10^6$: rate near $1$, taken from the formula
- $\mu = 0$: no strong convexity, so no linear rate

</section>
</div>

<p class="framework-also"><strong>Also required</strong> independent reference and tolerance · 50+ seeded instances · rule-citing worked solution</p>

<!--
Four terms carry the rest of the talk. The optimizer is the update rule. The landscape supplies the loss and its gradient. A problem states one prediction about that pair and computes the reference answer independently of our implementation. The checker grades an answer against that reference.

Two parts decide whether a problem tests the theory or only repeats it. Invariants are identities or inequalities the answer must satisfy. The checker reports each one separately, so a failure shows which part of the reasoning broke.

Take P01. Its spectral-radius invariant says the worst eigenmode contracts by (kappa minus 1) over (kappa plus 1) per step. Its minimax-eigenmodes invariant says that, with the optimal step, the slowest and fastest modes contract equally fast in opposite directions.

Adversarial cases are inputs chosen to break a step of the argument. With kappa equal to ten to the sixth, the rate is so close to one that estimating it from a trajectory would take an impractically long run, so the checker uses the formula. With mu equal to zero, strong convexity is gone, kappa is undefined, and the uniform linear rate no longer holds. The checker expects that classification instead of a number.

Every problem also has at least fifty seeded instances with the same solution structure, and a worked solution that names the rule behind each step. Next, who presents which problem.
-->
