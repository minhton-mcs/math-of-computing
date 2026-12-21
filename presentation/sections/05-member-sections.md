---
class: member-slide
---

# Nguyễn Đức Lộc

<MemberFocus optimizer="Gradient Descent · Heavy-ball · Nesterov" landscape="Quadratic" anchors="P01–P04">
  How do step size, momentum, and conditioning determine descent, stability, and rate?
</MemberFocus>

<!--
Present the update rule, landscape and assumptions. Derive a prediction for the anchor, then show the independent reference, named invariants, seeded instances and an adversarial case. Compare one representative result with the prediction.

Use the quadratic modes to explain optimal GD and heavy-ball rates, the divergence threshold, and sufficient decrease. Introduce Nesterov as the look-ahead variant. The four anchors here cover GD and heavy-ball.
-->

---
class: member-slide
---

# Nguyễn Thế Quang

<MemberFocus optimizer="AMSGrad · Adam baseline" landscape="Reddi’s online counterexample" anchors="P11 · Adam non-convergence">
  Why can Adam move toward the wrong endpoint, and what changes with AMSGrad?
</MemberFocus>

<!--
Present the projected updates and online loss sequence. State the optimal fixed comparator and describe how Adam's scaling can favor the wrong endpoint. Explain the effect of AMSGrad's running maximum. Show the independent reference, named invariants, seeded instances, an adversarial case, and one measured result.
-->
