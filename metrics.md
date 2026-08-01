# Metrics — verification framework

Standard verification + coding-profile preferences + **the formalism as a verification metric**.
A function is **done** only when all its applicable **S / F / P** checks pass, each logged in `agent.log`
with evidence (assert output / number).

## Standard verification (S)
- **S1 Unit correctness** — pure function matches hand-computed values.
- **S2 Determinism** — same seed → identical output.
- **S3 Shape/dtype + jittability** — arrays correct; jittable fns compile under `jax.jit`.
- **S4 Property/statistical** — properties hold over many seeds (e.g. drift variance ∝ `nu²·t`).
- **S5 Edge cases** — `N=1, nu=0, ε=0, delay=0` degenerate correctly.
- **S6 Regression** — results stored; reruns reproduce within tolerance.
- **S7 Reproducibility** — works across N and across differnet methods in the harness and observes identical behavior within margin.

## Formalism as verification metric (F) — problem-statement math turned into tests

- **F1 Belief validity** — `b_i^in` a valid distribution (≥0, Σ=1) after every SE update; variance `P≥0`.
- **F2 Martingale drift** — `E[ref_{t+1}|ref_t]=ref_t`; belief mean unbiased (`E[m−ref]≈0`).
- **F3 Non-stationarity budget `η` (W1)** — realized `sup_t ||T_{t+1}−T_t||_TV ≤ η`.
- **F4 Co-adaptation budget `ε`** — realized teammate action-dist drift/step bounded by `ε`.
  Per §5, co-adaptation is the responsive drift of neighbors' **action distributions**
  `ρ_{j,t}=π_j(·|b_{j,t})∈Δ(𝒜_j)`, with the residual beyond the tracked `(r,k)` bounded by `ε`.
  The **literal** target — realized `sup_t ||ρ_{j,t+1}−ρ_{j,t}||_TV ≤ ε` — is well-defined and is the
  metric **only for stochastic-policy teammates**, where `ρ_j` is a genuine distribution and TV lives
  in `[0,1]`. **Deterministic-controller baseline (as instantiated in `coadapt.py`):** the teammates
  are deterministic PD controllers, so `ρ_{j,t}` is a **point mass** and `||ρ_{j,t+1}−ρ_{j,t}||_TV`
  degenerates into an *unnormalized* L2 change of the acceleration action, which carries the action's
  arbitrary (accel) units and is **not confined to `[0,1]`** (a TV distance would be). Two independent,
  verifiable reasons the literal TV target cannot be read off this baseline: (a) a deterministic PD
  controller makes `ρ_{j,t}` a **point mass**, which has no genuine TV distribution over `Δ(𝒜_j)` other
  than the trivial `{0,1}` indicator; (b) the surrogate actually computed is a raw L2 action change in
  accel units, so it can and does exceed `1` and is not a probability metric. The literal `TV ≤ ε` bound
  is therefore **ill-defined** (not measurable) for the deterministic instantiation.
  For that baseline F4 is instead verified via the exact **measurable** property that the budget SCALES
  WITH / is PROPORTIONAL TO `ε` (rather than a literal `≤ ε`): let `drift(ε)` be the realized per-step
  teammate-action change. Verify (i) `drift = 0` **exactly** at `ε=0`; (ii) `drift` **strictly monotone
  increasing** in `ε`; (iii) `drift(ε) ≤ C·ε` for a fixed constant `C` (linear scaling with the `ε`
  budget). This SHARPENS the target: it names the exact measurable property and the precise reason the
  literal TV bound cannot be read off a point-mass `ρ_j`, while keeping the literal `TV ≤ ε` target where
  `ρ_j` is a genuine distribution.
- **F5 Containment (W2)** — true drift stays inside the configured `(η,ε)` budgets (logged).
- **F6 Boundedness (W1)** — `team_r ∈ (0,1]` for all positions within the configured `[low,high]` band
  (per §4 the reward `r_i=mean_i exp(-err_i)`, `err_i≥0`, so each term ∈ (0,1] and the mean ∈ (0,1]);
  no NaN/inf; robust value finite for finite budgets. **Float boundary (measured against the code's
  `jnp.exp`, not numpy/libm):** the reward computes `jnp.mean(jnp.exp(-err))` in float32
  (`platoon.py:301`), and under `jnp.exp`/float32 `exp(-err)` underflows to exactly `0.0` for
  `err ≳ 87.3` (verified against `reward()`: `jnp.exp(-float32(87.33))≈1.18e-38` nonzero,
  `jnp.exp(-float32(87.34))=0.0`; this is backend-dependent — jaxlib's `exp` truncates ~15 bits of
  mantissa earlier than libm, so numpy's own boundary near `err≈103` does NOT describe the code).
  This underflow can occur ONLY for out-of-band inputs (`err` far outside `[low,high]`), where
  `team_r` may equal `0`; the in-band `(0,1]` guarantee is unweakened. Test in-band inputs for strict
  `team_r ∈ (0,1]`, and treat `team_r == 0` only under explicit out-of-band `err ≳ 87.3` inputs
  (measured against `jnp.exp`) — not as an F6 failure.
- **F7 Baseline ordering** — `oracle ≥ method ≥ random` per cell; normalized skill `m=r→0, m=o→1`.
- **F8 Belief closes the LEARNER gap, not the TASK gap** — at `η=0`, `belief_filter ≈ oracle`; as `η`
  grows its skill falls toward the same wall (martingale ⇒ no escape). Pass/fail comparison.
- **F9 Diameter monotonicity** — collapse increases with graph diameter (line/ring > star) at matched
  `(η,ε)`.
- **F10 Decentralization** — action depends only on own obs + tracked neighbors; gradients don't couple
  (reuse portable's `test_decentralization`).
- **F11 Non-convergence (W3)** — under responsive `ε>0`, best-response need not converge; DETECT
  oscillation/non-convergence (a diagnostic to report, not a failure).
- **F12, the oracle and random has reasonable literature expected behavior. All comparison methods have literature expected behavior.


## Preference checks (P; from the coding profile)
- **P1** new code commented + docstrings.
- **P2** reuse / no duplicated logic + absolute imports with package prefix.
- **P3** file-size bound (< ~500–800 lines).
- **P4** verifiable outputs (claim ↔ test/number).
- **P5** minimal new files.
- **P6** all new code under `unverified/`.
- **P7** the code is reseach driven and is readable. Focus more on research and algorithmic correctness.

## Per-step applicable checks (quick map)

| Step | Function | Key checks |
|------|----------|-----------|
| 1 | `dynamics_step` | S1 (double-integrator analytic), S2, S3(jit), F6, P1/P2 |
| 2 | `drift_reference` | S1, S4 (var ∝ nu²·t), S5(nu=0), F2, F3, F6 |
| 3 | `observe` | S1, S3, F10 (locality), edge delay=0/d |
| 4 | `reward` | S1 (formation), F6 (in-band `team_r∈(0,1]`; `=0` only out-of-band `err≳87.3` under `jnp.exp`/float32), F7 partial, topology-general |
| 5 | `step` | S1 (full step), S3(jit), F6 |
| 6 | `PlatoonEnv` | S3 (rollout shapes), F6, runs under reused rollout |
| 7 | `random/oracle` | F7 (ordering), S4, P7,F12 |
| 8 | solver interface | S1 (registry roundtrip), P2 |
| 9 | `normalized_skill` | S1 (m=r→0,m=o→1),P7, F12 oracle-optional path |
| 10 | attach solvers | F7, solver-agnostic; belief_filter≈oracle at η=0, P7, F12 |
| 11 | `coadapt_train` | S1 (eps=0 recovers), F4 (det. baseline: drift=0 at ε=0, ↑monotone in ε, drift≤C·ε — budget PROPORTIONAL to ε; literal TV≤ε only for stochastic ρ_j), P7, F12 |
| 12 | `sweep` | S1 (cell↔direct run), F9 (diameter), P7, F12 |
| 13 | `plot_surface` | S1 (figure from known grid), P7 |

## Demonstration acceptance (end-to-end)

The `(η × ε)` surface per topology/solver shows normalized skill decreasing along `η` and/or `ε`, the
`η=0, ε=0` corner ≈ oracle, and diameter monotonicity (F9) — i.e. the harness is NOT confounded like the
old near-random-floor data. Cross-solver: collapse worsens as belief structure weakens (explicit →
implicit → memoryless), while `η`-collapse persists even for explicit belief (F8).
