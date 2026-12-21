# Problem registry

P11 is verified. The other seven required anchors are registered as `implemented` and await review. Each owner maintains the problem in [the Python package](src/math_of_computing/problems/), the linked statement and worked solution, and targeted tests.

## Required anchors

| ID | Owner | Type | Dependency | Optimizer(s) | Landscape | Question / expected result | Reference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P01 | A | Anchor | Independent | GD | Quadratic | [GD on a quadratic](docs/problems/P01.md). $\eta^\star=2/(L+\mu)$, parameter contraction $(\kappa-1)/(\kappa+1)$ measured within ±1%. | Lecturer PDF; [Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/) |
| P02 | A | Anchor | Independent | Heavy-ball | Quadratic | [Optimal heavy-ball](docs/problems/P02.md). $\alpha=4/(\sqrt{L}+\sqrt{\mu})^2$, $\beta=q^2$ and rate $q=(\sqrt{\kappa}-1)/(\sqrt{\kappa}+1)$. | Lecturer PDF; [Polyak 1964](https://doi.org/10.1016/0041-5553(64)90137-5) |
| P03 | A | Anchor | Independent | GD | Quadratic | [Divergence threshold](docs/problems/P03.md). Confirm divergence for $\eta>2/L$ with a nonzero top eigencomponent. | Lecturer PDF; [Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/) |
| P04 | A | Anchor | Independent | GD | Quadratic | [Monotone decrease](docs/problems/P04.md). For an $L$-smooth function and $0<\eta\le 1/L$, GD satisfies $f(x_{k+1})\le f(x_k)-\frac{\eta}{2}\lVert\nabla f(x_k)\rVert^2$. | Lecturer PDF; [Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/) |
| P06 | B | Anchor | Independent | Adam | Stationary gradient sequence | [Adam bias correction](docs/problems/P06.md). Implemented with 50 regular cases and four adversarial cases, pending review. Under stationarity and $m_0=0$, $\mathbb{E}[m_t]=(1-\beta_1^t)\mathbb{E}[g]$, so $m_t/(1-\beta_1^t)$ is unbiased. | Lecturer PDF; [Kingma & Ba](https://arxiv.org/abs/1412.6980) |
| P11 | C | Anchor | WP B: Adam | Adam, AMSGrad | Reddi online problem | [Adam non-convergence](docs/problems/P11.md). Verified across 50 regular and five adversarial cases. Adam drifts toward $+1$ while AMSGrad approaches the optimum $-1$ on the Reddi sequence. Run `math-experiment --problem P11` for the three-seed adapter comparison. | Lecturer PDF; [Reddi et al.](https://openreview.net/references/pdf?id=HJRTlSAPf) |
| P17 | D | Anchor | WP A: GD | GD, RMSProp | Small MLP | [Edge of stability](docs/problems/P17.md). Use power iteration with Hessian-vector products to test whether sharpness rises to about $2/\eta$ under full-batch GD; part (b) tests RMSProp's preconditioned sharpness $\lambda_{\max}(P^{-1}H)$ against the same threshold. All 50 regular seeds were classified `observed` in both parts. The experiment runs both registered adapters through the shared environment. | Lecturer PDF; [Cohen et al. 2021](https://arxiv.org/abs/2103.00065); [Cohen et al. 2022](https://arxiv.org/abs/2207.14484) |
| P19 | E | Anchor | WP A: Quadratic | SGD | Quadratic | [SGD stationary covariance](docs/problems/P19.md). Solve $\Sigma=(I-\eta H)\Sigma(I-\eta H)+\eta^2 C/B$ with `scipy.linalg.solve_discrete_lyapunov`. | Lecturer PDF; [Mandt et al.](https://www.jmlr.org/papers/v18/17-214.html) |

## Registered extensions

These four optional problems have `implemented` status. Run an individual checker with `uv run math-check --problem PXX --output results/PXX.json`.

| ID | Owner | Dependency | Optimizer | Setting | Problem |
| --- | --- | --- | --- | --- | --- |
| P05 | A | Independent | Nesterov | Quadratic | [Look-ahead acceleration and its spectral rate](docs/problems/P05.md) |
| P10 | C | Independent | AMSGrad | Spike-and-tail gradients | [Effective learning-rate monotonicity and spike lock-in](docs/problems/P10.md) |
| P12 | C | Independent | AMSGrad | Online convex losses on a box | [Regret and preconditioned momentum bounds](docs/problems/P12.md) |
| P13 | C | Independent | AMSGrad | Projection onto a box or ball | [Weighted and Euclidean projection](docs/problems/P13.md) |

## Verification and coverage

Run `uv run math-check --output results/checker_results.json` to check the eight required anchors. Each anchor needs `verified` metadata, at least 50 regular instances, two named invariants and two adversarial cases. See the [completion gate](AGENTS.md#problem-completion-gate). The nine optimizers and five landscapes have their own registration, test and benchmark requirements.

Run `uv run math-experiment --arena` to benchmark P01, P02, P06, P11, P17 and P19 together with Rosenbrock across three seeds. The benchmark report supports the discovery log. Anchor verification uses the checker command above. [Arena report format](docs/INTERFACES.md#optimizer-arena)
