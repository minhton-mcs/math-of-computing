---
class: gradient-update
---

# Every optimizer is the same update

<div class="update-goal">

Goal: choose the weights $\theta$ to minimize the loss $L(\theta)$, which measures how inaccurate the model currently is.

</div>

<div class="update-stage">
<UpdateStepIllustration />
<div class="update-panel">
<div class="update-eq" aria-label="theta t plus one equals theta t plus eta t times p t">
<div class="eq-term eq-theta">

$\theta_{t+1}$

<small>new weights</small>

</div>
<div class="eq-term eq-op">

$=$

</div>
<div class="eq-term eq-theta">

$\theta_t$

<small>old weights</small>

</div>
<div class="eq-term eq-op">

$+$

</div>
<div class="eq-term eq-eta">

$\eta_t$

<small>how quickly</small>

</div>
<div class="eq-term eq-op">

$\cdot$

</div>
<div class="eq-term eq-p">

$p_t$

<small>where we head</small>

</div>
</div>
</div>
</div>

<!--
Training chooses the weights theta to minimize the loss L of theta, which measures how inaccurate the model currently is.

Every optimizer in this talk takes the same step. The new weights are the old weights plus how quickly times where we head. The step size eta_t says how quickly to move, and the direction p_t says which way.

The background shows gradient descent on a quadratic loss, drawn as contours. The path starts at the top right and zigzags toward the minimum, and each step is shorter than the one before because the gradient shrinks. For the highlighted step from theta_t to theta_{t+1}, the gold arrow answers where, and the blue bracket answers how quickly.

SGD heads along the negative gradient, Momentum along a running average of gradients, and Adam along a bias-corrected average rescaled per coordinate. Optimizers differ mainly in how they choose p_t.

Our research question is when convergence theory predicts what these optimizers actually do, and when it breaks.
-->
