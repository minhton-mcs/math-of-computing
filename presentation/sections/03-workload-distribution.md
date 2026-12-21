---
class: workload
---

# Workload distribution

| | Member | Optimizer | Landscape | Anchor problems |
| --- | --- | --- | --- | --- |
| 1 | **Nguyễn Đức Lộc** | GD · Heavy-ball · Nesterov | Quadratic | GD on a quadratic<br>Optimal heavy-ball<br>Divergence threshold<br>Monotone decrease |
| 2 | **Lê Vũ Thanh Trúc** | SGD | Stochastic quadratic · Rosenbrock | SGD stationary covariance |
| 3 | **Phạm Việt Hoàng** | RMSProp | Small tanh MLP | Edge of stability |
| 4 | **Tôn Thất Nhật Minh** | AdaGrad · Adam · AdamW | Logistic regression | Adam bias correction |
| 5 | **Nguyễn Thế Quang** | AMSGrad | Reddi online problem | Adam non-convergence |

<!--
Each of us owns one work package: its optimizers, its landscape, and its anchor problems. The order moves from the simplest update to the most adaptive. We start with the classical methods on the quadratic, add sampled gradients with SGD, then curvature on a neural network with RMSProp. Adaptive steps come next with Adam, and the order ends with AMSGrad's fix for Adam's non-convergence.

Three anchors build on another package's work. P19 reuses the quadratic, P17 uses GD as its baseline, and P11 uses Adam.
-->
