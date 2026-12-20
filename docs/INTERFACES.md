# Shared interfaces

The interfaces live in `math_of_computing.core`. Adapters validate inputs at the seam and keep implementation details local.

## Common numerical contract

- Parameters are one-dimensional, finite `numpy.float64` arrays. Adapters return fresh arrays and never mutate caller input.
- Shapes, domains, hyperparameters, and non-finite values are validated explicitly; invalid implementation inputs raise `ValueError`.
- Seeds are integers consumed through `numpy.random.Generator`, never ambient global randomness.
- A stochastic/online context is sampled once per optimizer step. Every loss/gradient evaluation during that step sees the identical context.
- Central differences use `(f(x+h e_i)-f(x-h e_i))/(2h)`, normally `h=1e-5`. Let `s=max(||g||,||g_fd||)`: when `s>=1e-8`, require relative error `||g-g_fd||/s < 1e-6`; otherwise require absolute error `<1e-10`.

## Optimizer

```python
state = optimizer.initialize(params)
result = optimizer.step(params, state, gradient_fn, context, action=None)
```

`initialize` produces zero-based state with the same parameter geometry. The first `step` has `context.step == 1`. `StepResult` contains new parameters, new state, and diagnostics. `action` is an optional mapping of validated per-step hyperparameter overrides used by the environment.

The optimizer receives the `StepContext`. Its gradient callback takes the evaluation point and the frozen payload as in `gradient_fn(params, context.data)`. The default payload is `None`.

Algorithm conventions:

- Heavy-ball stores velocity and applies `v_t=beta*v_(t-1)-eta*g(x_t)`, `x_(t+1)=x_t+v_t`.
- Nesterov uses the same velocity convention and evaluates the gradient at `x_t+beta*v_(t-1)`.
- AdaGrad/RMSProp/Adam-family epsilon is added outside the square root.
- RMSProp stores `square_avg` and applies `v_t=rho*v_(t-1)+(1-rho)*g_t^2`, `x_(t+1)=x_t-eta*g_t/(sqrt(v_t)+epsilon)` with `v_0=0` and no bias correction (defaults `eta=1e-3`, `rho=0.9`, `epsilon=1e-8`).
- Adam and AdamW bias-correct first and second moments. AdamW applies decoupled shrinkage `(1-eta*weight_decay)*x` outside the gradient moments.
- P11 names and implements the original Reddi AMSGrad algorithm/configuration exactly. Any later bias-corrected variant receives a distinct configuration name and cannot silently replace the anchor method.
- SGD is a separate stateless adapter whose gradient is stochastic only through the frozen context.

Optimizers propose an update. The environment applies a supported landscape projection afterward, so unconstrained adapters contain no projection branch.

## Landscape capabilities

Every `Landscape` provides:

```python
params = landscape.initialize(seed)
value = landscape.loss(params, context)
gradient = landscape.grad(params, context)
```

`HvpLandscape` additionally provides `hvp(params, vector, context)`. `ProjectedLandscape` provides deterministic `project(params)`. Reddi uses interval projection; ordinary landscapes do not implement the projection capability. An MLP owns its flat-vector packing scheme and documents parameter slices.

Every registered landscape also supplies small deterministic gradient-check cases. HVP implementations are checked against an independent dense Hessian or finite differences of the handwritten gradient, within a problem-specific stated tolerance.

## Optimization environment

`OptimizationEnvironment` accepts an optimizer and landscape adapter instead of constructing them. `reset(seed)` initializes the iterate, optimizer state, and its `numpy.random.Generator`. `step(action)` asks the injected context factory for one context, freezes it for that step, calls the optimizer, applies projection if supported, stores internal optimizer state, and returns the new iterate, loss, and diagnostics.

The public environment state is the iterate required by the brief. Momentum/moment state remains internal but is exposed in diagnostics for verification; therefore callers must not assume the iterate alone is a Markov state for adaptive optimizers.

## Problem

```python
task = problem.generate(seed)
reference = problem.reference_solution(task)
edge_cases = problem.adversarial_cases()
result = problem.check(submission, task)
wrong = problem.incorrect_submissions(task)
```

`ProblemMetadata` declares ID, owner, type, dependencies, optimizer/landscape coverage, source, invariant names, regular instance count, and status. Status is `draft` while the file has no registration call, `implemented` for a runnable problem under review, and `verified` only after the completion gate passes. `AdversarialCase` declares its category and expected task. Invalid submissions return a failed `CheckResult`; they do not crash the all-checker runner.

`CheckResult` contains `passed`, score in `[0,1]`, per-invariant `InvariantResult` values, case ID, checker runtime, and optional diagnostics. Expected answers must come from formulas or numerical references independent of the candidate implementation.

## WP B adapters

The registered adapters use the vector contract in `core.py`. AdamW reuses Adam’s validation and moment updates and applies decay to the previous parameters.

- AdaGrad, Adam, and AdamW validate inputs in `initialize` and `step`. Their state starts at step zero and each call consumes the next one-based `StepContext`. The gradient callback receives `context.data`. The `_update` methods receive validated copies and return the next iterate and raw buffers. AdaGrad uses `sum_squares`. Adam and AdamW store raw `m` and `v` and use temporary `m_corrected` and `v_corrected` for the parameter update. All three require positive finite `learning_rate` and `eps`. Adam and AdamW accept fixed betas in `[0, 1)`, AdamW accepts nonnegative finite `weight_decay`, and the only per-step action is `learning_rate`.
- Logistic regression takes a feature matrix and one binary label per row. It stores copies of the data and packs one weight per feature followed by the intercept. It starts at zero, uses a stable sigmoid for the gradient and computes mean binary cross-entropy directly from signed logits. The registered fixture has four rows and two features.
- [P06](problems/P06.md) generates `StationaryGradientTask(beta1, t, gradient_mean)`. The positive integer `t` counts completed updates starting at 1. The changing-mean exception supplies two means for two steps. Submit the finite scalars `expected_m` and `expected_m_corrected`. Each is graded separately with absolute tolerance `1e-12`. Both must pass.

## Registries and results

Optimizer, landscape, problem, and experiment registries reject objects that do not satisfy their runtime interface and reject duplicate names/IDs. The problem registry also rejects `draft` metadata. Templates, draft files, and proposal-only rows have no registration call.

### Runtime discovery contract

Registration is decentralized. A work package edits or adds a file directly in `optimizers`, `landscapes`, `problems`, or `experiments`. The same file invokes the corresponding `register_*` function once when complete; owners do not edit registry dictionaries, runners, or a central import list.

Registry reads (`get_*` and `iter_*`) automatically import domain modules recursively before returning. Discovery is deterministic by module name and idempotent within a Python process. Draft and template modules are safe to import because they do not register. Import, invalid-interface, draft-registration, and duplicate-registration errors are surfaced rather than silently skipped.

Member-owned targeted tests must prove the adapter contract and registration. Project integration tests separately prove that fresh-process checker and experiment CLIs discover runtime modules without manual imports.

`math-check` writes JSON with schema version, scope, summary and per-case results. The default `all` scope runs the registered anchors P01–P04, P06, P11, P17 and P19. Summary counts apply only to that scope. It reports `required_verified_problems=8` and lists absent or unverified IDs in `missing_verified_anchors`. It exits nonzero if that list is nonempty or any case fails. Use `--problem PXX` to check one registered problem without applying the project-wide verification quota.

`math-experiment` accepts `--all` or `--problem PXX`. An experiment result records seed, configuration, iteration/gradient budget, losses, convergence metrics, runtime, and method-specific diagnostics. Long experiment runs remain separate from checker execution.

### P06 companion benchmark

The experiment fixes three distinct feature rows and samples a positive-label count from 2–4, 8–10 and 6–8 respectively for the three groups of 12 observations. The same dataset and zero initialization are used for all methods. Each group can match its own empirical class probability, so the average binary entropy of the three proportions is the minimum unregularized loss.

Each run records 150 training gradients plus two diagnostic evaluations per optimizer. `losses` includes step zero and every tenth update. `loss_gap_factor` is the geometric per-step factor $((L_{150}-L_*)/(L_0-L_*))^{1/150}$ over this finite run. The Adam variants also report `step_2_tracking_error`, the Euclidean distance between the corrected second-step first moment and the gradient used at that step. The analytic checker runs independently of this benchmark.

### P11 Adam and AMSGrad comparison

P11's experiment runs the shared Adam and original Reddi AMSGrad adapters under `bias-corrected-adam-vs-reddi-amsgrad` with `eps=1e-8`. Each method's `metrics.traces` entry contains `T+1` iterates, including the initial value, and `T` online losses and cumulative regret values. Loss at round `t` uses the iterate before that round's update. `metrics.checker` records the outcome of comparing the measured summary against the independent P11 reference.
