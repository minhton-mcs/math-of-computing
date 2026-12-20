---
class: optimizer-recap
---

# The full optimizer mindmap

<OptimizerMap />

<!--
Read each arrow as a limitation and each destination box as a response. Full-batch GD spends a full data pass per update, shares one step scale across coordinates, and can zigzag in narrow valleys. SGD samples the data, heavy-ball adds momentum, and AdaGrad tracks coordinate-wise gradient history. Nesterov evaluates the gradient at a look-ahead point. RMSProp replaces AdaGrad's growing sum with an exponential average of squared gradients.

The two arrows entering Adam show what each branch lacks. Momentum still uses one scale across coordinates, while the RMSProp variant shown here does not average the update direction. Adam combines gradient momentum with adaptive scaling. AMSGrad keeps a running maximum of the second-moment estimate to address specific convergence failures. AdamW decouples weight decay from the gradient used by the adaptive optimizer.

Return to the research questions. Does the chosen quantity converge, under what conditions, and at what rate?
-->
