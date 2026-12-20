# Optimizer Arena

A 15-minute Slidev presentation for the Mathematics of Computing capstone. The opening uses an illustrative binary classifier to motivate gradient-based updates. The talk asks when convergence theory predicts observed behavior and when its assumptions break.

## Storyboard

| Slide | Purpose |
| --- | --- |
| 1 · Optimizer Arena | Overlay the initial and learned decision boundaries for the same synthetic binary classifier. |
| 2 · Every optimizer is the same update | Write every optimizer as $\theta_{t+1}=\theta_t+\eta_t p_t$, over a background of gradient-descent steps on loss contours, with one step annotated. |
| 3 · Workload distribution | List each member’s optimizers, landscape, and anchor problems in presenting order. |
| 4 · Nguyễn Đức Lộc | Quadratic landscape with GD, heavy-ball, and Nesterov. |
| 5–7 · SGD and P19 | Derive the SGD covariance recursion, state the stationary covariance problem, and compare theory with the measured noise floor. |
| 8 · Phạm Việt Hoàng | RMSProp and the GD baseline on a small tanh neural network. |
| 9 · AdaGrad · Scale each coordinate | Tôn Thất Nhật Minh: uneven coordinate scales rule out a single learning rate, so AdaGrad keeps a per-coordinate memory of squared gradients. |
| 10 · Adam · Momentum and scaling | AdaGrad and momentum each fix one problem; Adam merges them, with bias-corrected averages. |
| 11 · AdamW · Decouple weight decay | Define L2 regularization, show how Adam rescales the penalty, and move the decay outside the moments. |
| 12 · From GD to AdamW | Summarize the four updates beside their branch of the optimizer map. |
| 13 · P06 · Adam bias correction | Restate the Adam update, then give the hypothesis, the worked solution, the two invariants, and the four adversarial cases. |
| 14 · Target · Binary logistic regression | Define the prediction, derive the cross-entropy loss and its gradient, and give the exact minimum. |
| 15 · Results and discovery log | Compare the checker and the logistic experiment with the P06 prediction. |
| 16 · Nguyễn Thế Quang | AMSGrad and the Adam baseline on Reddi’s online counterexample. |
| 17 · The full optimizer mindmap | Read each limitation on an arrow and the corresponding change inside the next optimizer box. |
| 18 · Thank you for your attention | Invite questions alongside an illustration of steps toward an objective minimum. |

The [capstone brief](../docs/Capstone_Project_Topics.pdf), [project specification](../docs/PROJECT_SPEC.md), [shared interfaces](../docs/INTERFACES.md), and [problem registry](../PROBLEMS.md) define the team’s eight-anchor scope and presentation topics. Use the [discovery log](../docs/DISCOVERY_LOG.md) and linked results when preparing member evidence.

For each member section, explain the optimizer update and landscape, state the anchor prediction, describe the checker and its cases, and compare a representative result with the prediction. The syllabus connections belong in the [report introduction](../report/sections/01-introduction.tex).

## Open the deck

Use Node.js 22.22 or newer and run these commands from the repository root.

```sh
cd presentation
npm ci
npm run dev
```

Open the local URL printed by Slidev. Edit the introduction in `slides.md` and the imported files in `sections/`. The presenting order is in `sections/03-workload-distribution.md`. Edit the member slides in `sections/05-member-sections.md`, the SGD slides in `sections/03-sgd.md`, and the adaptive-optimizer and P06 slides in `sections/05-adaptive-p06.md`. Presenter notes hold the examples, assumptions, and handoffs. The [deck design](design-system.md) describes the type and color defaults.

Run `npm run export` from `presentation/` to generate `build/optimizer-arena.pdf`. If the browser is missing, run `npx playwright-chromium install chromium` and retry. Run `npm run build` to generate the static deck in `dist/`.
