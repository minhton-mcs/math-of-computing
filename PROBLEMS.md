# Problem registry

These eight anchors form the required set. Each owner maintains the problem in [the Python package](src/math_of_computing/problems/), the linked statement and worked solution, and targeted tests. WP B supplies the registered Adam adapter and P06 checker. P17 and P19 are implemented and registered, awaiting peer review before `verified`.

| ID | Owner | Type | Dependency | Optimizer(s) | Landscape | Question / expected result | Reference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P01 | A | Anchor | Independent | GD | Quadratic | [GD on a quadratic](docs/problems/P01.md). $\eta^\star=2/(L+\mu)$, parameter contraction $(\kappa-1)/(\kappa+1)$ measured within ±1%. | Lecturer PDF; [Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/) |
| P02 | A | Anchor | Independent | Heavy-ball | Quadratic | [Optimal heavy-ball](docs/problems/P02.md). $\alpha=4/(\sqrt{L}+\sqrt{\mu})^2$, $\beta=q^2$ and rate $q=(\sqrt{\kappa}-1)/(\sqrt{\kappa}+1)$. | Lecturer PDF; [Polyak 1964](https://doi.org/10.1016/0041-5553(64)90137-5) |
| P03 | A | Anchor | Independent | GD | Quadratic | [Divergence threshold](docs/problems/P03.md). Confirm divergence for $\eta>2/L$ with a nonzero top eigencomponent. | Lecturer PDF; [Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/) |
| P04 | A | Anchor | Independent | GD | Quadratic | [Monotone decrease](docs/problems/P04.md). For an $L$-smooth function and $0<\eta\le 1/L$, GD satisfies $f(x_{k+1})\le f(x_k)-\frac{\eta}{2}\lVert\nabla f(x_k)\rVert^2$. | Lecturer PDF; [Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/) |
| P06 | B | Anchor | Independent | Adam | Stationary gradient sequence | [Adam bias correction](docs/problems/P06.md). Implemented with 50 regular cases and four adversarial cases, pending review. Under stationarity and $m_0=0$, $\mathbb{E}[m_t]=(1-\beta_1^t)\mathbb{E}[g]$, so $m_t/(1-\beta_1^t)$ is unbiased. | Lecturer PDF; [Kingma & Ba](https://arxiv.org/abs/1412.6980) |
| P11 | C | Anchor | WP B: Adam | Adam, AMSGrad | Reddi online problem | [Adam non-convergence](docs/problems/P11.md). Adam drifts toward $+1$ while AMSGrad approaches the optimum $-1$ on the Reddi sequence. | Lecturer PDF; [Reddi et al.](https://openreview.net/references/pdf?id=HJRTlSAPf) |
| P17 | D | Anchor | WP A: GD | GD, RMSProp | Small MLP | [Edge of stability](docs/problems/P17.md). Use power iteration with Hessian-vector products to test whether sharpness rises to about $2/\eta$ under full-batch GD; part (b) tests RMSProp's preconditioned sharpness $\lambda_{\max}(P^{-1}H)$ against the same threshold. Implemented: all 50 regular seeds `observed` in both parts. | Lecturer PDF; [Cohen et al. 2021](https://arxiv.org/abs/2103.00065); [Cohen et al. 2022](https://arxiv.org/abs/2207.14484) |
| P19 | E | Anchor | WP A: Quadratic | SGD | Quadratic | [SGD stationary covariance](docs/problems/P19.md). Solve $\Sigma=(I-\eta H)\Sigma(I-\eta H)+\eta^2 C/B$ with `scipy.linalg.solve_discrete_lyapunov`. | Lecturer PDF; [Mandt et al.](https://www.jmlr.org/papers/v18/17-214.html) |

## Verification and coverage

Run `uv run math-check --output results/checker_results.json`. Each listed ID needs verified anchor metadata, at least 50 regular instances, two named invariants and two adversarial cases. See the [completion gate](AGENTS.md#problem-completion-gate). The nine optimizers and five landscapes retain their own registration, test and benchmark requirements. They need no extra problem IDs.
