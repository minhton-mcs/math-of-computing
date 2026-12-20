# Eight anchor problems · implementation guide

**Question.** When does convergence theory predict observed optimizer behavior, and where do its assumptions break? The [lecturer PDF](Capstone_Project_Topics.pdf) sets the common rules on pp. 1–3 and the eight Topic 3 targets on p. 6. This guide consolidates the [problem drafts](problems/) and proposes concrete inputs, outputs and checks. It does not certify any implementation.

| Anchor | Owner | Depends on | Evidence to produce |
| --- | --- | --- | --- |
| [P01](problems/P01.md) | A | Independent | Optimal GD step and measured parameter contraction |
| [P02](problems/P02.md) | A | Independent | Heavy-ball parameters and characteristic roots |
| [P03](problems/P03.md) | A | Independent | Spectral threshold and an actual diverging run |
| [P04](problems/P04.md) | A | Independent | Descent bound and measured slack |
| [P06](problems/P06.md) | B | Independent | Adam moment expectations |
| [P11](problems/P11.md) | C | B's Adam | Two projected online traces and the comparator |
| [P17](problems/P17.md) | D | A's GD | Full-batch loss and Hessian sharpness traces |
| [P19](problems/P19.md) | E | A's quadratic | Stationary covariance and residual |

## What every implementation must deliver

Build the [eight required optimizers plus approved SGD](OPTIMIZERS.md) and [five required landscapes](LANDSCAPES.md) behind the [shared interfaces](INTERFACES.md). Benchmark across seeds, measure convergence rates and expose the iterate as environment state with hyperparameter actions. Use NumPy/SciPy only, handwritten gradients and float64 central differences with relative error below `1e-6` (see the shared near-zero rule). No autodiff or ML frameworks. Use seeded synthetic data or bundled data under 5 MB, offline. Only optional bonus work may download pretrained weights. Limit each full CPU training run to 30 minutes and each checker to 10 seconds. Compare at least one exactly solvable case to its closed form. Falling loss alone cannot establish correctness.

| PDF rule | Implementation and review |
| --- | --- |
| R1 | Specify task, output shapes, domains and tolerances. Give an independent closed-form or numerical answer. Grade everything automatically. |
| R2 | `check(submission, task)` returns a `CheckResult` with pass/fail, score in `[0,1]` and each named invariant. Reject malformed, wrong-shaped and nonfinite answers without raising. Time reference plus check together for the runner. |
| R3 | Test at least two named identities or inequalities. Check outputs against task data independently of the candidate adapter. |
| R4 | Add at least two adversarial cases per problem. At least one must be degenerate, ill-conditioned or expose a broken reasoning step. The four PDF cases below are mandatory. |
| R5 | Generate at least 50 distinct, reproducible regular tasks per problem, one schema and solution method. The team counts adversarial tasks separately. |
| R6 | Complete the [problem template](PROBLEM_TEMPLATE.md) in each linked draft. Number the derivation and justify every step by a rule, including exceptional branches. |
| R7 | Preserve actual hypotheses, dead ends, evidence and insights for the [shared discovery log](DISCOVERY_LOG.md). Develop a cross-domain connection, e.g. P02 damping or P19 fluctuation–dissipation. |
| R8 | Run `uv run math-check --output results/checker_results.json` for every generated and adversarial case. Run benchmarks [once per seed](PROJECT_SPEC.md#problem-set-requirements) with separate outputs. |

**Course and team scope.** The course requires at least 20 problems. The [team plan](EXTENSION_PROPOSALS.md) has 21 including these eight. The [project specification](PROJECT_SPEC.md) gives the exact grading, report sections, deadlines and approved five-member exception. M1 requires the library, quadratics and five checked problems. M2 requires 15 problems, the generator, Adam/AMSGrad and Lyapunov analysis. Freeze with all checkers passing, the edge experiment, environment and draft log. Submit the repository, 10–15 page report and 15-minute presentation. Each member defends their own work. Passing requires at least 15/30 and R1, R2 and R8.

**Repository workflow.** Complete the matching draft in [`problems/`](../src/math_of_computing/problems/) and its linked statement. Implement `generate`, `adversarial_cases`, `reference_solution`, `incorrect_submissions` and `check`. Keep drafts unregistered. Register once in the same file when runnable, run the [contract tests](../tests/contracts/test_problem_contract.py) and mark verified only after the [completion gate](../AGENTS.md#problem-completion-gate). Use [experiment modules](../src/math_of_computing/experiments/) for the measured runs.

**Per-problem review.** For each ID, report I1 and I2 separately under their invariant names. Run A1 and A2 as distinct tasks, plus A3 for P17. The category beside each case identifies the R4 risk. A case can exercise both invariants. It does not count as another invariant.

**Suggested checker defaults.** Unless a case overrides them, use componentwise `abs(actual-ref) <= 1e-10 + 1e-8*abs(ref)` for short, well-scaled float64 calculations. This allows rounding while resolving sign, indexing and scale errors. Compare labels exactly. For an undefined quantity return a status and omit the numeric value. On exceptional tasks keep both invariant names and check the failed hypothesis and its consequence. Score the fraction of satisfied invariants and pass only if all outputs and invariants pass. Supply a known wrong answer to `incorrect_submissions` and test that it fails. Use seeds 0–49 with `default_rng(seed)` and verify uniqueness. The concrete generators, horizons and thresholds below are proposals except where the PDF or existing drafts fix them.

## P01 · Optimal GD on a quadratic

**Task.** Given symmetric positive definite `H` and nonzero `x0`, return `eta_star, rho_star, rho_measured` and applicability. Generate diagonal spectra with endpoints `mu=1` and `L` sampled in `[2,100]`. Use nonzero components only at the two endpoints for the measurement.

1. **Spectral theorem.** Each error coordinate scales by `1-eta*lambda`. Convexity of the absolute affine function puts the worst magnitude at an endpoint.
2. **Minimax balance.** Set `1-eta*mu = -(1-eta*L)`. The optimum is `eta_star=2/(L+mu)` and `rho_star=(L-mu)/(L+mu)=(kappa-1)/(kappa+1)`.
3. **Euclidean norm.** Both endpoint magnitudes equal this factor. Run GD and measure `norm(x1)/norm(x0)`. Require **±1% relative agreement** with the factor. The loss ratio on these inputs is its square. For `L=mu`, require a zero next iterate to absolute tolerance `1e-10`.

**R3 · Invariants**

- **I1** `optimal-step` — Recover the extreme eigenvalues of `H` and check `eta_star*(L+mu)=2`.
- **I2** `spectral-contraction` — Check `rho_star=max_i abs(1-eta_star*lambda_i)` and `abs(rho_measured-rho_star)<=0.01*rho_star` on endpoint inputs. Reject a loss ratio in place of a norm ratio.

**R4 · Adversarial cases**

- **A1 · ill-conditioned** — **PDF case.** `H=diag(1,10^6)`, `x0=(1,1)/sqrt(2)`. Expect `2/1000001` and `999999/1000001`. Check step, factor and one-step ratio with relative error at most `1e-8` and zero absolute slack. Reject `2/L`.
- **A2 · reasoning-breaking** — **PDF loss of strong convexity.** `H=diag(0,1)`, `x0=(1,1)`. Report the theorem inapplicable, undefined finite condition number and no unique minimax step. The first coordinate persists for every step. At `eta=2` the second oscillates. No uniform parameter contraction below one exists even if the loss can fall.

## P02 · Optimal heavy-ball

**Task.** For a symmetric positive definite quadratic, return `alpha, beta, rho`, the modal root magnitudes and the first iterate `x1`. Generate `H=diag(1,s,s²)` with `s` sampled in `[1.2,20]`, nonzero `x0` and `x_minus1=x0`. See [Polyak (1964)](https://doi.org/10.1016/0041-5553(64)90137-5).

1. **Eigenmode recurrence.** From `x_next=x-alpha*Hx+beta*(x-x_prev)`, obtain `r²-(1+beta-alpha*lambda)r+beta=0`.
2. **Root bound.** For both roots inside radius `q<1`, evaluating the factored polynomial at 1 gives `(1-q)² <= alpha*lambda <= (1+q)²`. Divide the endpoint bounds to get `sqrt(kappa) <= (1+q)/(1-q)`.
3. **Attainment.** Set `q=(sqrt(L)-sqrt(mu))/(sqrt(L)+sqrt(mu))`, `alpha=4/(sqrt(L)+sqrt(mu))²`, `beta=q²`. Endpoints give repeated roots `+q,-q`. Interior conjugate roots have product `q²`, hence modulus `q`. This attains the lower bound.

**R3 · Invariants**

- **I1** `polyak-parameters` — Check `alpha*mu=(1-sqrt(beta))²` and `alpha*L=(1+sqrt(beta))²` for `0<=beta<1`. From rest require `x1=x0-alpha*H@x0`.
- **I2** `asymptotic-rate` — Compute modal roots independently from the characteristic polynomial. Check the submitted magnitudes and `rho=max_i max(abs(r_i+),abs(r_i-))=sqrt(beta)`. Use the repeated-root formula near zero discriminant to avoid numerical root splitting.

**R4 · Adversarial cases**

- **A1 · degenerate** — With `H=4I`, expect `alpha=1/4, beta=rho=0` and one-step termination.
- **A2 · reasoning-breaking** — With `H=diag(1,9)`, `x0=x_minus1=(1,0)`, the upper mode stays absent. The lower repeated root gives `rho=1/2` but the first norm ratio is `3/4`. A polynomial transient can multiply the asymptotic exponential.

## P03 · GD stability and observed divergence

**Task.** Return the spectral radius, global stability class, trajectory class and a trace of the top coordinate for 20 steps. Use `H=diag(1,L)`, seeded `L` in `[3,12]`, `x0=(1,1)` and `eta*L` cycling through `1.5, 2, 2.2`.

1. **Diagonalization.** Compute `r_i=1-eta*lambda_i`. For positive definite `H`, every mode contracts exactly when `0<eta<2/L`.
2. **Geometric progression.** At equality the top mode flips sign. Above it an excited top component grows in magnitude as `abs(r_top)^k`. Determine the actual trajectory using only nonzero initial components.

**R3 · Invariants**

- **I1** `spectral-boundary` — Check `rho=max_i abs(1-eta*lambda_i)` and classify it below, at or above 1 with a `1e-12` roundoff band.
- **I2** `unstable-mode` — Check `x_top[k]=(1-eta*L)^k*x_top[0]` for every measured step. Require growth when `eta*L>2` and the top component is excited. Classify the trajectory using its active modes.

**R4 · Adversarial cases**

- **A1 · degenerate** — `H=diag(1,4), eta=0.5, x0=(0,1)` gives a bounded two-cycle.
- **A2 · reasoning-breaking** — With `H=diag(1,4)`, `eta=0.6, x0=(1,0)` gives a globally unstable map but a decaying trajectory with factor 0.4. Use diagonal data to preserve exact zeros.

## P04 · Smoothness descent bound

**Task.** Return `x_next, f_next, bound, slack` and whether the theorem applies. Use seeded two-dimensional SPD quadratics with spectrum in `[1,10]`, nonzero points and `eta*L` in `(0,1]`. The proof applies to any differentiable function with an L-Lipschitz gradient along the step. Convexity is unnecessary. See [Boyd and Vandenberghe, §9.3](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf).

1. **Descent lemma.** For `g=grad f(x)` and `d=-eta*g`, substitute into `f(x+d) <= f(x)+gᵀd+L*norm(d)²/2`.
2. **Step restriction.** Since `1-L*eta/2 >= 1/2`, the upper bound simplifies to `bound=f(x)-eta*norm(g)²/2`.
3. **Quadratic expansion.** Independently compute `slack=bound-f_next=eta*(gᵀg-eta*gᵀHg)/2`.

**R3 · Invariants**

- **I1** `step-bound` — Check `x_next=x-eta*Hx` and that applicability equals `0<eta*lambda_max(H)<=1` when the tight bound is used.
- **I2** `descent-inequality` — Check `bound-f_next=eta*(gᵀg-eta*gᵀHg)/2=slack`. When applicable, require `slack>=-1e-10*max(1,abs(f(x)))` to allow cancellation. A decrease alone is insufficient.

**R4 · Adversarial cases**

- **A1 · degenerate** — With `H=diag(1,4), eta=1/4, x=(0,0)`, the gradient vanishes, the point stays fixed and slack is zero. Avoid dividing by the gradient norm.
- **A2 · reasoning-breaking** — For scalar `H=1, x=1, eta=1.5`, loss drops to 0.125 but the proposed bound is −0.25. Report an inapplicable guarantee and negative slack.

## P06 · Adam first-moment bias correction

**Task.** For a sequence of finite gradient means `a_i=E[g_i]`, `m_0=0`, `0<=b=beta1<1` and integer `t>=1`, return `E[m_t], E[m_hat_t]` and whether the constant-mean argument applies. Generate a seeded vector in ℝ³ repeated for 1–50 steps with `b` in `[0,0.999]`. This is a synthetic stream. See [Kingma and Ba, Algorithm 1 and §3](https://arxiv.org/pdf/1412.6980).

1. **Linearity of expectation.** Unroll `m_t=b*m_prev+(1-b)*g_t` to get `E[m_t]=(1-b)*sum_i b^(t-i)*a_i` for `i=1..t`. Independence is unnecessary.
2. **Geometric sum.** If all means equal `a`, the expectation is `(1-b^t)*a`. Divide by `1-b^t` to recover `a`. This claim concerns the first moment only.

**R3 · Invariants**

- **I1** `uncorrected-expectation` — Check `E[m_t]=(1-b)*sum_i b^(t-i)*a_i` using the task means directly.
- **I2** `bias-corrected-mean` — Check `E[m_hat_t]=sum_i b^(t-i)*a_i / sum_i b^(t-i)`. For constant means this must equal `a`. Use stable denominators as in [Adam](OPTIMIZERS.md).

**R4 · Adversarial cases**

- **A1 · degenerate** — With `b=0, t=2, a_1=a_2=3`, both expectations equal 3. The latest sample receives weight one. Separately reject `b=1` or `t=0` as undefined correction.
- **A2 · reasoning-breaking** — For `a_1=0,a_2=2,b=0.5`, the raw mean is 1 and corrected mean is `4/3`. The stationary argument fails for the current mean of 2.

## P11 · Adam and AMSGrad online

**Task.** Return the fixed comparator, both projected paths `x_1..x_(T+1)`, running maximum and average regrets. Reproduce [Reddi, Kale and Kumar, Appendix A and Algorithms 1–2](https://openreview.net/references/pdf?id=HJRTlSAPf). Use the [paper modes](OPTIMIZERS.md), `x_1=1`, `T=3000`, `C=3+seed%5`, `alpha=0.40+0.01*(seed//5)` for seeds 0–49. Also run from zero to show movement toward the wrong endpoint.

1. **Linear minimization.** On `[-1,1]`, `f_t(x)=g_t*x` with repeating slopes `(C,-1,-1)`. Each complete cycle has slope `C-2>0`, so `x_star=-1`.
2. **Paper recurrence.** Use `beta1=0, b=beta2=1/(1+C²), eta_t=alpha/sqrt(t)` with `0<alpha<sqrt(1-b)`. Starting at `v_0=h_0=0`, compute `v_t=b*v_prev+(1-b)*g_t²`, `h_t=max(h_prev,v_t)`. Clip `x_t-eta_t*g_t/sqrt(scale)` to the interval each step. Use `scale=v_t` for Adam and `h_t` for AMSGrad. No bias correction or epsilon here.
3. **Online regret.** Compute `sum_t g_t*(x_t-x_star)/T` before each update. Adam quickly forgets the large slope. AMSGrad retains its scale across both small steps.

**R3 · Invariants**

- **I1** `adam-drift` — Replay the raw second moment independently. Check `x_Adam[t+1]=clip(x_Adam[t]-eta_t*g_t/sqrt(v_t),-1,1)` throughout and `x_Adam[T+1]>=0.99` on the regular grid.
- **I2** `amsgrad-remedy` — Check `h_t=max(v_1,...,v_t)`, the projected recurrence with `h_t` in the denominator, and `x_AMSGrad[T+1]<=-0.99` on the regular grid. Recompute both regrets from incoming decisions. Apply neither endpoint threshold to the short cases below.

**R4 · Adversarial cases**

- **A1 · degenerate** — `C=2,T=3,alpha=0.4` gives a tied comparator over the entire interval. Do not claim a unique optimum.
- **A2 · reasoning-breaking** — `C=3,T=1,alpha=0.4` gives identical first steps strictly inside the box and a unique comparator −1. The long-run diagnostic is premature. This case detects bias correction and off-by-one slopes.

## P17 · MLP edge of stability

**Task.** Measure the empirical phenomenon in [Cohen et al., §§2–3](https://arxiv.org/pdf/2103.00065). Return checkpoint losses, largest algebraic Hessian eigenvalues, unit eigenvectors, eigenpair residuals, normalized sharpness and a classification for each seed. Use the [bias-free tanh network](LANDSCAPES.md) with `d=1,m=4`, 33 equally spaced inputs from −1 to 1, `y=sin(3*x)`, half mean squared error and `default_rng(seed).normal(0,0.1,8)`. Take 1,000 full-batch GD steps at `eta=1`. Sample at step 0 and every 50 steps.

1. **Local quadratic model.** The largest curvature gives the reference scale `2/eta`. Form `r_k=eta*lambda_max(H_k)/2`. Neural-network curvature changes during training, so this is an empirical test.
2. **Power iteration with HVPs.** For these eight parameters use shift `s=sqrt(sum_j norm(H e_j)²)`, a Frobenius upper bound. Normalize `Hq+s*q` repeatedly. Try three starts seeded by `[seed, step, restart]` for restarts 0–2, each capped at 2,000 iterations. Restart on a zero product. Keep the largest original Rayleigh quotient `lambda=qᵀHq` among unit vectors satisfying `norm(Hq-lambda*q) <= 1e-6*max(1,abs(lambda))`. A small residual alone cannot identify the largest eigenvalue.
3. **Independent reference.** Replay the small full-batch model with explicit derivatives, form the dense Hessian from the prediction derivatives and compare to `eigvalsh(H)[-1]` within `1e-5*max(1,abs(lambda_ref))`. This allows iterative error well below the empirical band. Use the returned vectors to recompute residuals. Check losses and reported ratios as well.
4. **Proposed decision rule.** Record `observed` if `r_0<0.9`, the median of the last five ratios is in `[0.9,1.1]` and their mean loss is below initial loss. Otherwise record `not_observed` for a valid run. Report the fraction over all seeds and list failed or inapplicable runs separately. The PDF specifies approximate agreement only.

**If no start converges.** Closely spaced top eigenvalues can slow scalar iteration at initialization. Retry with four seeded orthonormal columns `Q` (restart 3). Apply the shifted HVP to each column and orthonormalize by QR. At each iteration lift the top eigenvector of `QᵀHQ` back through `Q` and test the same residual. Flag unresolved estimates after 250 block iterations.

**R3 · Invariants**

- **I1** `hvp-eigenvalue` — For unit `q`, require `norm(Hq-lambda*q)<=1e-6*max(1,abs(lambda))` and agreement with the largest signed dense eigenvalue as in step 3.
- **I2** `edge-of-stability` — Check `r_k=eta*lambda_max(H_k)/2` at each checkpoint. Recompute the step 4 inequalities and require the matching label. A valid negative observation can pass.

**R4 · Adversarial cases**

- **A1 · degenerate** — **Exact saddle.** For `v*tanh(w*x)`, one sample `(1,1)`, half squared error, `(w,v)=(0,0)` and `eta=0.1`, the gradient is zero and the Hessian is `[[0,-1],[-1,0]]`. Eigenvalues ±1 prove a saddle. GD stays fixed. Require `edge_of_stability_not_applicable`, with sharpness 1 against threshold 20.
- **A2 · reasoning-breaking** — Start unshifted iteration there at `q=(1,1)/sqrt(2)`. Its Rayleigh quotient stays −1. Flag estimator failure even though the absolute value happens to match +1.
- **A3 · degenerate** — **PDF near-saddle higher-order case.** With samples `(1,1),(2,-0.5)` and half mean squared error, the gradient and Hessian vanish at the origin. Along `v=c*w` the leading loss change is `(1.25*c²-0.5*c)*w^4`. At `w=0.05`, verify a decrease for `v=0.01` and an increase for `v=-0.01`. Require `edge_of_stability_not_applicable` for GD at the origin and skip zero-vector normalization. See [P17 A3](problems/P17.md#a3--pdf-near-saddle-case-with-fourth-order-variation) for the numerical targets.

## P19 · Stationary SGD covariance

**Task.** Return applicability, `A`, spectral radius and the finite stationary covariance when defined. Generate seeded SPD `H` in dimensions 2–5 with eigenvalues in `[1,5]`, `C=RRᵀ` from a seeded dense matrix, integer `B=1..32` and `eta*L` in `[0.2,1.8]`. Assume independent, centered additive gradient noise with covariance `C/B`, independent of the current iterate.

1. **Linear dynamics.** Write `x_next=A*x-eta*xi` with `A=I-eta*H`. Check the noise model and `rho(A)<1` before solving.
2. **Covariance addition.** Cross terms vanish by independence. At stationarity `Sigma=A Sigma Aᵀ + Q` with `Q=eta²*C/B`. The transpose equals `A` here.
3. **Discrete Lyapunov equation.** Use [`scipy.linalg.solve_discrete_lyapunov(A,Q)`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve_discrete_lyapunov.html). Independently diagonalize `A=U diag(a) Uᵀ`. In this basis each covariance entry is `(UᵀQU)_ij/(1-a_i*a_j)`. Rotate back. [Mandt et al.](https://www.jmlr.org/papers/v18/17-214.html) provide context for the continuous-time approximation.

**R3 · Invariants**

- **I1** `lyapunov-residual` — Require `norm(Sigma-A@Sigma@A.T-Q,"fro")<=1e-9*max(1,norm(Q,"fro"))` for these well-separated spectra.
- **I2** `stationary-covariance` — Check `Sigma=Sigmaᵀ`, `lambda_min(Sigma)>=-1e-10*max(1,norm(Sigma,2))` and agreement with the independent eigenbasis solution. Reject a missing factor of `eta` or a second division by `B`.

**R4 · Adversarial cases**

- **A1 · reasoning-breaking** — **PDF heavy tails.** `H=[1], eta=0.5, B=1` and independent standard Cauchy noise give `A=0.5` but no finite noise variance. Return `covariance_undefined_heavy_tailed` without a matrix. Neither scale nor finite sample variance is a substitute.
- **A2 · degenerate** — `H=[1], eta=2, B=1, C=[1]` gives `A=-1` and the contradiction `Sigma=Sigma+4`. Return `unstable_or_boundary` before invoking the solver.
