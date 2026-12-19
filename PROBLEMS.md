# Problem registry

Each work package completes, registers, and tests its own file in `src/math_of_computing/problems/`, with its statement and solution in `docs/problems/PXX.md`. The repository provides shared discovery, environment, checker, and experiment mechanisms; no work package owns another package's registrations or targeted tests.

Extension slots are independent unless a dependency is explicitly approved here.

| ID | Owner | Type | Dependency | Optimizer(s) | Landscape | Question / expected result | Reference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P01 | A | Anchor | Independent | GD | Quadratic | Derive `eta*=2/(L+mu)` and parameter contraction `(kappa-1)/(kappa+1)`; measured rate within ±1%. | Lecturer PDF; [Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/) |
| P02 | A | Anchor | Independent | Heavy-ball | Quadratic | Derive Polyak parameters and asymptotic rate `(sqrt(kappa)-1)/(sqrt(kappa)+1)`. | Lecturer PDF; [Polyak 1964](https://doi.org/10.1016/0041-5553(64)90137-5) |
| P03 | A | Anchor | Independent | GD | Quadratic | Classify the spectral stability boundary and demonstrate divergence for `eta>2/L` with an excited unstable mode. | Lecturer PDF; [Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/) |
| P04 | A | Anchor | Independent | GD | Quadratic | Verify `f(x_next) <= f(x) - eta/2 ||grad f(x)||^2` for `eta<=1/L`. | Lecturer PDF; [Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/) |
| P05 | A | Extension | Independent | Nesterov |  |  |  |
| P06 | B | Anchor | Independent | Adam |  | Prove and check first-moment bias correction under a stationary gradient mean. | Lecturer PDF; [Kingma & Ba](https://arxiv.org/abs/1412.6980) |
| P07 | B | Extension | Independent | AdaGrad |  |  |  |
| P08 | B | Extension | Independent | AdamW |  |  |  |
| P09 | B | Extension | Independent | AdaGrad, Adam, AdamW |  |  |  |
| P10 | C | Extension | Independent | AMSGrad | Reddi online / synthetic | *(Proposal)* Prove $\Gamma_{t+1} \succeq 0$ under non-increasing $\alpha_t$ and derive exact early-spike lock-in threshold $c_{\text{crit}} = \sqrt{1-\beta_2}\,S$. | [Reddi et al. (2018)](https://openreview.net/references/pdf?id=HJRTlSAPf) Sec. 3 Eq. (2), Sec. 4 Alg. 2 |
| P11 | C | Anchor | WP B: Adam | Adam, AMSGrad | Reddi online problem | Reproduce Adam drift toward `+1` although the optimum is `-1`, and the paper's AMSGrad remedy. | Lecturer PDF; [Reddi et al.](https://openreview.net/references/pdf?id=HJRTlSAPf) |
| P12 | C | Extension | Independent | AMSGrad | Reddi online / bounded box | *(Proposal)* Verify Theorem 4 regret bound and Lemma 2 preconditioned-momentum bound on $d$-D separable convex sequences; classify $\gamma \ge 1$ breakdown. | [Reddi et al. (2018)](https://openreview.net/references/pdf?id=HJRTlSAPf) Sec. 4 Thm. 4, App. D Lemma 2 |
| P13 | C | Extension | Independent | AMSGrad | Bounded box vs. $\ell_2$-ball | *(Proposal)* Solve exact $\sqrt{\hat{V}_t}$-weighted projection via KKT secular equation; verify Lemma 4 non-expansiveness and expose Euclidean-projection violation on anisotropic $\ell_2$-balls. | [Reddi et al. (2018)](https://openreview.net/references/pdf?id=HJRTlSAPf) Sec. 4 Alg. 2, App. G Lemma 4 |
| P14 | D | Extension | Independent | RMSProp |  |  |  |
| P15 | D | Extension | Independent | RMSProp |  |  |  |
| P16 | D | Extension | Independent | RMSProp |  |  |  |
| P17 | D | Anchor | WP A: GD | GD | Small MLP | Measure Hessian sharpness by HVP/power iteration and test its approach to about `2/eta`. | Lecturer PDF; [Cohen et al.](https://arxiv.org/abs/2103.00065) |
| P18 | E | Extension (proposal) | Independent | SGD | Rosenbrock | Closed-form `lambda_max(H(x*))`, linear stability threshold `eta<2/lambda_max`; nonlinear period-2 orbit just above it. [Proposal](docs/problems/P18.md) | Wu, Ma & E (NeurIPS 2018) |
| P19 | E | Anchor | WP A: Quadratic | SGD | Quadratic | Solve `Sigma=A Sigma A^T + eta^2 C/B` independently with the discrete Lyapunov equation. | Lecturer PDF; [Mandt et al.](https://www.jmlr.org/papers/v18/17-214.html) |
| P20 | E | Extension (proposal) | Independent | SGD | Rosenbrock | Robbins–Monro `eta_t=c/(t+t0)`: MSE exponent `min(1, 2c mu)` and regime. [Proposal](docs/problems/P20.md) | [Nemirovski et al. 2009](https://doi.org/10.1137/070704277) |
| P21 | E | Extension (proposal) | Independent | SGD | Rosenbrock | Exact expected one-step change of Gaussian-noise SGD and critical noise level; where the L-smooth descent bound fails. [Proposal](docs/problems/P21.md) | [Bottou, Curtis & Nocedal 2018](https://arxiv.org/abs/1606.04838) |

## Coverage gate

The final registry must exercise all nine optimizers and all five required landscapes meaningfully. The eight anchors cover GD, heavy-ball, Adam, AMSGrad, SGD, Quadratic, Small MLP, and the Reddi online problem. Extension approval must close Nesterov, AdaGrad, RMSProp, AdamW, Logistic regression, and Rosenbrock coverage without duplicating an anchor.
