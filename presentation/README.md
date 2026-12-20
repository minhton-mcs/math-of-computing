# Optimizer Arena · 15-minute presentation plan

The audience is the Mathematics of Computing class and lecturer. Open with two gradient descent trajectories from the same starting point, then ask when theory predicts which behavior we get. Present live from Slidev. Use the slides for equations, anchor questions and evidence, and the notes for derivations and handoffs.

## Storyboard

Plan 14 minutes of delivery including handoffs, with one minute of buffer. The project map follows the talk order. Each optimizer block has a math slide, a problem-setting slide and a results slide.

| Time | Slides | Speaker | Focus |
| --- | ---: | --- | --- |
| 0:00–0:10 | 1 | A | Title. State the guiding question. |
| 0:10–0:35 | 2 | A | Motivation. Predict which of two exact GD paths settles, and why tuning by theory matters. |
| 0:35–1:00 | 3 | A | Syllabus connections. Gradients, curvature, numerical stability and gradient noise. |
| 1:00–1:25 | 4 | A | Workload distribution. Identify each package's optimizers, landscape and anchors. |
| 1:25–2:00 | 5 | A | Project overview. Follow the arrows from GD to AMSGrad and preview all eight anchor questions. |
| 2:00–3:50 | 6–8 | A | GD on quadratics. Modal update → P01, P03 and P04 settings → measured contraction and local checker evidence. |
| 3:50–5:20 | 9–11 | A | Heavy-ball. Compare current-gradient and look-ahead momentum → P02 modal roots → measured versus asymptotic rates. |
| 5:20–7:05 | 12–14 | E | SGD. Sampled gradient and covariance recursion → P19 stability and finite-variance setting → predicted versus measured covariance. |
| 7:05–8:50 | 15–17 | D | GD and RMSProp. Preconditioned update → P17 small MLP and saddle probe → normalized sharpness and checker outcomes. |
| 8:50–10:35 | 18–20 | B | Adam. Moment updates and related adapters → P06 raw and corrected expectations → checker outcome and changing-gradient diagnostic. |
| 10:35–12:20 | 21–23 | C | Adam and AMSGrad. Projected updates → P11 Reddi cycle and comparator → final iterates and average regret. |
| 12:20–13:20 | 24 | C | Shared Arena. Report actual scenario and seed coverage, with one cross-scenario comparison. |
| 13:20–14:00 | 25 | C | Return to the opening paths and state which assumptions made the predictions work. |

## Evidence and rehearsal

The [problem registry](../PROBLEMS.md) and [project specification](../docs/PROJECT_SPEC.md) define ownership and scope. The [Arena artifact](../results/arena.json), [saved checker outputs](../results/README.md) and [discovery log](../docs/DISCOVERY_LOG.md) support the results. The slide notes identify the setup or source for each outcome. Use checker counts as evidence of exercised cases. The project completion gate also requires review and verified anchor metadata.

Use the processing order on the overview slide for handoffs. Each speaker explains the optimizer rule, the question it lets the team test, and one assumption that changes the answer. Use the eight anchor backups for individual questioning, followed by the Arena protocol. Keep the complete worked solutions in the linked problem statements.

## Open the deck

Use Node.js 22.22 or newer and run these commands from the repository root.

```sh
cd presentation
npm ci
npm run dev
```

Open the local URL printed by Slidev. Use presenter view for the timing, evidence references and handoffs. Edit `sections/` for speaker content and `backup/anchors.md` for discussion slides.

Run `npm run export` from `presentation/` to generate `build/optimizer-arena.pdf`. If the browser is missing, run `npx playwright-chromium install chromium` and retry. Run `npm run build` to generate the static deck in `dist/`.
