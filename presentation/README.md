# Optimizer Arena

A 15-minute Slidev presentation for the Mathematics of Computing capstone. The opening uses an illustrative binary classifier to motivate gradient-based updates. The talk asks when convergence theory predicts observed behavior and when its assumptions break.

[View the slides on GitHub Pages](https://minhton-mcs.github.io/math-of-computing/).

## Storyboard

| Slide | Purpose |
| --- | --- |
| 1 · Optimizer Arena | Overlay the initial and learned decision boundaries for the same synthetic binary classifier. |
| 2 · Every optimizer is the same update | Write every optimizer as $\theta_{t+1}=\theta_t+\eta_t p_t$, over a background of gradient-descent steps on loss contours, with one step annotated. |
| 3 · Workload distribution | List each member’s optimizers, landscape, and anchor problems in presenting order. |
| 4 · How fast does gradient descent converge? | Nguyễn Đức Lộc: P01 GD zigzag on $H=\operatorname{diag}(1,20)$ and the best fixed step $\eta^\star=2/(L+\mu)$. |
| 5 · When does a step become too large? | P03 signed error along the steepest direction for $\eta=0.08,\,0.10,\,0.11$, and the P04 sufficient-decrease bound for $\eta\le 1/L$. |
| 6 · Heavy-ball converges faster after an early rise | P02 seed-0 losses for GD and heavy-ball on $\kappa=100$, with the asymptotic factors 0.980 and 0.818. |
| 7–9 · Problem: SGD stationary covariance | Derive the SGD covariance recursion, state the stationary covariance problem, and compare theory with the measured noise floor. |
| 10 · RMSProp rescales each coordinate | Phạm Việt Hoàng: give each coordinate its own step size, then carry GD's $2/\eta$ stability limit over to $P^{-1}H$. |
| 11 · Problem: Edge of stability | Define the ratio $r=(\eta/2)\lambda_{\max}$ on a width-four tanh network, how to read it, and the warm-up and saddle traps. |
| 12 · Results · r settles at 1 for both | Chart the seed-0 ratio for GD, RMSProp and RMSProp's raw Hessian, then conclude that both settle at the edge, that only the rescaled sharpness shows it for RMSProp, and that all 50 seeds agree. |
| 13 · AdaGrad · Scale each coordinate | Tôn Thất Nhật Minh: uneven coordinate scales rule out a single learning rate, so AdaGrad keeps a per-coordinate memory of squared gradients. |
| 14 · Adam · Momentum and scaling | AdaGrad and momentum each fix one problem; Adam merges them, with bias-corrected averages. |
| 15 · AdamW · Decouple weight decay | Illustrate a misclassified test sample at an overfit decision boundary, then show how AdamW moves weight decay outside the moments. |
| 16 · From GD to AdamW | Summarize the four updates beside their branch of the optimizer map. |
| 17 · Problem: Adam bias correction | Compare the expected raw and corrected first moments, illustrate the 10% first-step weight at $\beta_1=0.9$, and show the checker invariants and adversarial cases. |
| 18 · Target · Binary logistic regression | Revisit the cover’s classifier to explain prediction, cross-entropy, and the residual gradient. |
| 19 · Results and discovery log | Compare the P06 checker and the three-seed summary with seed-0 learning curves for training loss and its gap to the exact minimum. |
| 20 · AMSGrad · Max second moment | Nguyễn Thế Quang: show why Adam’s exponential average can violate $\Gamma_{t+1}\succeq 0$ and how AMSGrad’s running maximum $\hat{v}_t$ restores $O(\sqrt{T})$ regret. |
| 21 · Problem: Adam non-convergence | State Reddi’s 3-step linear counterexample ($x^\star=-1$), explain why Adam gets pinned at $+1$, and highlight the checker invariants plus the $C\le 2$ and Theorem 6 ($\epsilon>0$) edge cases. |
| 22 · Results · AMSGrad fixes Adam | Chart seed-0 iterate trajectories for WP B’s bias-corrected Adam vs. WP C’s AMSGrad, summarize 3-seed average regret (34–52× reduction), and confirm the 55/55 P11 checker and Section 5 momentum check. |
| 23 · The full optimizer mindmap | Read each limitation on an arrow and the corresponding change inside the next optimizer box. |
| 24 · Thank you for your attention | Invite questions alongside an illustration of steps toward an objective minimum. |

The [capstone brief](../docs/Capstone_Project_Topics.pdf), [project specification](../docs/PROJECT_SPEC.md), [shared interfaces](../docs/INTERFACES.md), and [problem registry](../PROBLEMS.md) define the team’s eight-anchor scope and presentation topics. Use the [discovery log](../docs/DISCOVERY_LOG.md) and linked results when preparing member evidence.

For each member section, explain the optimizer update and landscape, state the anchor prediction, describe the checker and its cases, and compare a representative result with the prediction. The syllabus connections belong in the [report introduction](../report/sections/01-introduction.tex).

## Open the deck

Use Node.js 22.22.0 or newer. If you use `nvm` and your Node version is older, run `nvm install 22` to install and activate a supported Node.js 22 release. Confirm the version with `node --version`.

From the repository root, enter `presentation/` and finish installing dependencies before starting Slidev.

```sh
cd presentation
npm ci
npm run dev
```

Open the local URL printed by Slidev. Edit the introduction in `slides.md` and the imported files in `sections/`. The presenting order is in `sections/03-workload-distribution.md`. Edit the P01–P04 slides in `sections/03-classical-p01-p04.md`, the SGD slides in `sections/03-sgd.md`, the RMSProp and P17 slides in `sections/04-rmsprop-p17.md`, the adaptive-optimizer and P06 slides in `sections/05-adaptive-p06.md`, and the AMSGrad and P11 slides in `sections/06-amsgrad-p11.md`. Presenter notes hold the examples, assumptions, and handoffs. The [deck design](design-system.md) describes the type and color defaults.

After `npm ci` completes, run `npm run export` from `presentation/` to generate `build/optimizer-arena.pdf`. If you interrupted the install and see `slidev: not found`, rerun `npm ci`. If the browser is missing, run `npx playwright-chromium install chromium` and retry. Run `npm run build` to generate the static deck in `dist/`.

## Hosted deck

The deck is published at <https://minhton-mcs.github.io/math-of-computing/>, and the presenter view is at `/presenter`. The [deploy workflow](../.github/workflows/deploy-slides.yml) runs on every push to `master` that changes `presentation/`. It installs dependencies with Node.js 22, builds with `slidev build --base /math-of-computing/` so asset URLs include the repository path, and deploys `dist/` to GitHub Pages. To redeploy without a change, run **Deploy slides** from the repository's Actions tab. Only committed and pushed slides appear online; `dist/` stays untracked.

A stopwatch in the top-right corner of every slide counts up from 0:00. Click the time to start or pause it and the arrow to reset it. [`global-top.vue`](global-top.vue) defines it on Slidev's shared timer state, so it matches the presenter-view timer and keeps running when you change slides. It is hidden in the PDF export.

The content slides show the presenter’s name at the bottom left. Edit the `speaker` entries in [`slides.md`](slides.md) to change who presents each section.

To present, prefer `npm run dev` on your own laptop with `http://localhost:3030/presenter` on your screen, and keep the exported PDF as an offline fallback.
