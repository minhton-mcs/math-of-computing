---
speaker: C
---

# The prediction depends on the assumptions

The opening paths follow $x_{k+1}=(1-2\eta)x_k$ on $f(x)=x^2$.

| Opening path | Multiplier | Predicted behavior |
| --- | ---: | --- |
| Small step, $\eta=0.25$ | $0.5$ | Contracts toward zero |
| Large step, $\eta=1.25$ | $-1.5$ | Alternates and grows |

The same approach lets us predict a finite noise floor when variance exists and an adaptive failure when the gradient sequence changes how steps are scaled.

<!--
Speaker C · 13:20–14:00
Return to the opening trajectories. Close with three examples: P01 predicts an exact contraction; P19 needs finite variance and stable dynamics; P11 shows how changing second-moment scale can outweigh the sign of the summed gradients. Leave one minute for transitions or overrun. Use the anchor backups for individual questions.
-->
