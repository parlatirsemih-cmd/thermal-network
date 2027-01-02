# Decisions

Format: date, decision, alternatives, rationale. Status: *accepted*, *proposed*
(waiting for the owner), *superseded*.

---

## D-001 Package layout and build backend — accepted

Date: 2026-11-27.

**Decision.** `src/` layout, `pyproject.toml` with the `hatchling` backend.

**Alternatives.** Flat layout; `setuptools`; `poetry`.

**Rationale.** The `src/` layout forces tests to import the *installed*
package, which catches packaging mistakes early. Hatchling needs no extra
config for a pure-Python package; setuptools works too but carries more
legacy options. Poetry adds a lock-file workflow we do not need yet.

---

## D-002 Network representation — accepted

Date: 2026-11-27.

**Decision.** Boundary nodes are ordinary nodes with infinite capacitance and
a fixed temperature. Radiative links store a single exchange factor
$R = \varepsilon_{\text{eff}} A F$ [m²]. Parallel links between the same pair
are allowed and add up.

**Alternatives.** Boundaries as a separate list of Dirichlet conditions;
radiative links storing $\varepsilon$, $A$, $F$ separately.

**Rationale.** One temperature array for all nodes keeps indexing simple and
lets `net_heat` report the heat absorbed by each boundary, which gives an
energy-conservation check for free. Storing only $R$ keeps v0.1 honest: the
user owns the view-factor assumption. Splitting it into $\varepsilon, A, F$
belongs with the Monte Carlo view-factor work (v0.2).

**Risk.** Users may enter $\varepsilon A$ when they mean $\varepsilon A F$, or
forget the gray-body two-surface correction. Document examples.

---

## D-003 Unimplemented core tests are `xfail(strict=True)` — accepted

Date: 2026-11-27.

**Decision.** Analytic tests for the solver core are written before the core,
marked `xfail(raises=NotImplementedError, strict=True)`.

**Alternatives.** Leave them failing (red CI); `skip`; write them later.

**Rationale.** CI stays green, and `raises=NotImplementedError` means a
*buggy* implementation shows up as a real failure, not as an expected one.
`strict=True` makes the run fail as soon as a test unexpectedly passes, so the
marker must be removed once the core works.

**Status.** All markers were removed as the core was completed in Phase 0;
the policy applies again to future core features.

---

## D-004 License — accepted

Date: 2026-11-27.

**Decision.** Apache-2.0.

**Alternatives.** MIT.

| | MIT | Apache-2.0 |
|---|---|---|
| Length / readability | Very short | Long, more formal |
| Explicit patent grant | No | Yes, with patent-retaliation clause |
| Requirements on redistributors | Keep copyright + license text | Same, plus state changes, keep `NOTICE` |
| Compatible with GPLv2 | Yes | No (GPLv3 yes) |
| Common in scientific Python | NumPy/SciPy use BSD-3 (similar to MIT) | Common in industry-backed projects |

**Rationale.** The explicit patent grant and patent-retaliation clause give
companies (the long-term audience: TVAC correlation, ECSS reporting) more
legal certainty than MIT. The extra obligations (state changes, keep NOTICE)
are small for users. GPLv2 incompatibility is not relevant for this project.
No per-file license headers, to keep sources short.

---

## D-005 Core dependencies: NumPy and SciPy only — accepted

Date: 2026-11-27.

**Decision.** Runtime dependencies are `numpy` and `scipy`. Matplotlib and
YAML support will be optional extras when they are needed.

**Rationale.** A solver library should install fast and not pull plotting
stacks into headless CI or embedded use.

---

## D-006 Display math uses fenced `math` blocks — accepted

Date: 2026-11-27.

**Decision.** Display equations in Markdown are written as fenced code blocks
with the `math` info string; inline math stays `$...$` without
backslash-punctuation escapes such as `\,` or `\|`.

**Alternatives.** `$$ ... $$` blocks; images of equations.

**Rationale.** GitHub parses Markdown inside `$$` blocks before rendering the
math: lines starting with `+` became list items, `\\` became `\` and `\,`
became `,`. Fenced blocks are passed through untouched. When the docs move to
MkDocs, configure `pymdownx.superfences` with a custom `math` fence
(arithmatex) so the same files render there too.

---

## D-007 Jacobian as a separate function — accepted

Date: 2026-11-27.

**Decision.** `jacobian(model, T)` in `solvers.py` returns the dense matrix
J_ik = dF_i/dT_k for all nodes, in the same index order as `net_heat`.
The solvers extract the diffusion-node block they need.

**Alternatives.** Build the Jacobian inside `solve_steady`; let SciPy
approximate it by finite differences; return only the diffusion-node block.

**Rationale.** The same matrix is needed by the steady solver, by the implicit
transient solver (C/dt - J) and later for sensitivities. As its own function it
can be tested against a finite-difference derivative of `net_heat`, which is
the standard way to catch Jacobian errors. Dense storage is enough for
hundreds of nodes; switch to sparse when models grow.

---

## D-008 Steady-state convergence: step criterion in kelvin — accepted

Date: 2026-11-27.

**Decision.** `solve_steady` stops when the full (undamped) Newton step
satisfies max|ΔT| < tol, with tol in kelvin (default 1e-9 K).

**Alternatives.** Residual max|F| < tol in watts; both criteria; relative
criteria.

**Rationale.** Users care about temperatures, so tol has the unit of the
answer. Near the solution Newton converges quadratically, so the last step
bounds the remaining error. A residual in watts maps to a temperature error
only through the network's conductances, which vary by orders of magnitude
between models.

The residual is also a poor stopping test at high temperatures: it cannot
get below its rounding floor $\varepsilon \sigma R T^4$ (seen in a test model
at 31 700 K: floor ~4e-6 W while the last Newton step was 1e-12 K). The
residual is still reported in error messages.

---

## D-009 Newton step control: per-node relative limit — accepted

Date: 2026-11-27.

**Decision.** Each component of the Newton step is limited separately: in one
iteration a node's temperature stays within $[T/2, 2T]$ (`STEP_FACTOR = 2`,
applied by `_limit_step`). This also keeps every temperature above 0 K. A node
at exactly 0 K (possible as a transient initial state) has no upper limit,
since $2 \cdot 0 = 0$ would pin it there.

**Alternatives.** Undamped Newton; scaling the whole step so that no node
changes by more than 100 K, which keeps the Newton direction; per-node
absolute clipping; backtracking line search; Picard (secant) iteration;
pseudo-transient continuation.

**Rationale.** Measured on 3000 random networks (2–5 diffusion nodes,
$q \ge 0$, mixed links, each node guessed independently in 5–2000 K) with
`max_iter = 50`:

| Damping | Converged | Median iterations |
|---|---|---|
| Whole-step scaling, 100 K | 2588 | 18 |
| Line search on that | 2588 | 18 |
| Pseudo-transient continuation | 2651 | 20 |
| Per-node clip, ±100 K | 2732 | 16 |
| Undamped, never below $T/2$ | 2981 | 10 |
| **Per-node, within $[T/2, 2T]$** | **3000** | **10** |

Whole-step scaling fails when one node's step is huge and meaningless: a cold
node radiating to a hot neighbour has an own slope $4\sigma R T^3 \approx 0$,
the Jacobian is nearly singular, and scaling the step to that node freezes all
others (`test_cold_node_next_to_hot_node`: 12 of 16 guesses fail). A relative
limit fits radiation, which scales with $T^4$: 100 K is a lot at 50 K and
little at 2000 K. Undamped Newton overshoots from cold guesses (V-03 from
50 K: first step to ~35 000 K, 22 iterations; with the limit: 8; from 1000 K:
9 with the limit). Near the solution the limit is inactive, so quadratic
convergence is kept.

Undamped Picard diverges on V-03 itself: for one radiating node the secant
update is the fixed-point map $T \mapsto T_s + q/(\sigma R (T+T_s)(T^2+T_s^2))$,
whose slope at the solution is about $-3$ (see section 2.3 of the notes).

**Risk.** No convergence proof; the random test set has no negative loads
(which may have no physical steady state) and at most 5 diffusion nodes.
Revisit with larger models in Phase 1.

---

## D-010 Singular networks are rejected before solving — accepted

Date: 2026-11-27.

**Decision.** Before iterating, `solve_steady` checks that every diffusion
node is connected, through conductive or radiative links, to at least one
boundary node, and raises `ValueError` naming the isolated nodes. Starting
temperatures must be finite and above 0 K. If the Jacobian still turns out
singular during the iteration, `solve_steady` raises `RuntimeError`.

**Alternatives.** Rely on `numpy.linalg.solve` errors only; report a singular
Jacobian as `ValueError`.

**Rationale.** A clear message ("nodes X, Y have no path to a boundary") is
far more useful than a linear-algebra error. A singular Jacobian found during
the iteration is a numerical failure rather than invalid input, hence
`RuntimeError`. It is rare: a radiation-only link loses its linearised
conductance 4σRT³ only at 0 K, and the T > 0 check together with D-009 keeps
temperatures away from 0 K.

---

## D-011 Transient solver: backward Euler with a per-step Newton — accepted

Date: 2026-11-27.

**Decision.**

1. *Code sharing.* `solve_transient` has its own short Newton loop. Only the
   step limit is shared (`_limit_step`, the D-009 rule), so that rule lives in
   one place.
2. *Newton inside a step.* Stop when the Newton step is below
   `TRANSIENT_TOL = 1e-6` K and apply it; at most `TRANSIENT_MAX_ITER = 30`
   iterations. Not user-settable in Phase 0 (the signature stays as is).
3. *Initial guess and step limit.* The previous time step is the initial
   guess. Iterates are limited per node as in D-009, except that a node at
   exactly 0 K has no upper limit.
4. *Contract checks.* `dt` and `t_end` must be finite and > 0, and
   `round(t_end / dt) * dt` must equal `t_end` to a relative 1e-9; the time
   grid is `linspace(0, t_end, n + 1)`, so `t[-1] == t_end` exactly. A
   diffusion node may start at 0 K, and a model needs no boundary node.
5. *Non-convergence.* `RuntimeError` naming the time step, `t`, the worst node
   and the residual, and suggesting a smaller `dt`.

**Alternatives.** (1) One `_newton` helper shared with `solve_steady`.
(2) The steady `tol = 1e-9`, or a user-facing `tol` argument. (4) Rejecting a
0 K initial state; requiring a boundary node.

**Rationale.** (1) The two loops differ in what they check and report:
steady needs the boundary-path check, a user `T_guess` and step history;
transient needs neither, because $\mathbf C/\Delta t$ makes every step well
posed ($\mathbf C/\Delta t - \mathbf J$ is strictly column diagonally
dominant), but reports the time step. A shared loop would need options for
every difference. Two users are not enough to know the right abstraction.

(2) Measured on V-06 (20 000 steps): `tol` of 1e-3, 1e-6 and 1e-9 K all take
2 solves per step and give the same end error, 2.4e-3 K, which is backward
Euler's own error. Since the last step is applied, quadratic convergence
leaves an error of order (1e-6)^2. 1e-12 K adds a third solve (rounding
floor). 1e-6 K costs the same as 1e-9 K and keeps a margin from that floor.
A linear problem takes 2 solves per step: one to solve, one to confirm.

(3) The previous step is within $O(\Delta t/\tau)$ of the answer. It is a poor
guess when the solution jumps within one step: a load switching on, or
$\Delta t \gg \tau$ (measured: a cold node with a heater and
$\Delta t = 100$ s took 9 iterations in its first step, then 4–5). A node
doubling its temperature within one step means the step does not resolve
that transient; the limit then only costs iterations, it does not change
the converged result. At exactly 0 K the relative limit would pin the node
($2 \cdot 0 = 0$), hence the exception.

(4) `0.3 / 0.1` is 2.9999999999999996, so an exact test would reject a valid
grid. A 0 K initial state and a closed system (no boundary) are physical:
backward Euler then conserves $\sum_i C_i T_i$ exactly (tested).

(5) A smaller `dt` is the right first fix: it brings the previous state
closer and increases $\mathbf C/\Delta t$, which makes each step more linear.

**Results.** V-04 0.0184 K (predicted 0.018 K), observed order 0.994 and
0.997, V-05 0.0056 K, V-06 0.0027 K, V-07 6.5e-8 K. Full test suite 2.7 s.

**Not done.** Adaptive steps or automatic step halving on non-convergence;
time-varying loads.

**Amendment (2026-12-26): a run may end with its load table.** If the load
table ends before `t_end` by a relative 1e-12 or less, the run ends at the
last time of the table, and `t[-1]` is that time. Longer runs are rejected as
before. The reason is rounding, not physics: with $\Delta t = P/n$ (D-018),
`n * dt` exceeds $P$ by 9e-13 s at 600 and 700 km ($n$ = 180 and 360), but not
at 400 km ($n$ = 360), so a valid run over a table on $[0, P]$ was rejected.
The threshold is the one of the cooling check (D-029). For an orbit it is
about 6e-9 s. The result is identical to that of a run with
$t_\text{end} = P$ (tested).

Alternatives: extending the table slightly, which changes the data; relaxing
the check in `_load_rows`, after which `LoadTable.mean` still rejects the last
step. Both checks stay strict.

---

## D-012 Validation without a physical experiment — accepted

Date: 2026-11-27.

**Decision.** Beyond the analytic cases, Phase 1 and 2 validation uses:

1. analytic cases for time-varying loads (e.g. a single node under a
   sinusoidal load, eclipse duration versus beta angle);
2. published reference data from the open literature, e.g. NASA technical
   reports on orbital heat loads on flat plates (R-01);
3. reference solutions from an open-source finite-element code, candidate
   Elmer FEM (R-02);
4. for model correlation, synthetic test data: R-02 results with a known
   parameter error (e.g. a contact conductance) and added sensor noise,
   always labelled as synthetic (S-01).

**Amendment (2026-12-20, D-033).** Use scikit-fem for R-02. Elmer was a
candidate and was unavailable in the study environment. The separate
script assembles its own finite-element equations and time integration.
It shares the physical specification with the network. The reference
data are synthetic. Cross-discretisation bias may affect parameter
recovery in S-01 even before adding noise.

The planned bench experiment (heated plate with 4–6 sensors) and the
comparison with an earlier undergraduate FORTRAN model are dropped for now.

**Status (2026-12-03).** The bench experiment is on hold, not cancelled: it
will start when a hardware budget is available, and its data would then be
added as a further reference. The FORTRAN comparison remains dropped (no data
left).

**Alternatives.** A physical bench test; a commercial finite-element code;
the earlier FORTRAN model.

**Rationale.** No lab space or budget is available for a bench test, and no
data of the earlier model is left. A commercial code is not installed, its
student licences may restrict publishing results, and readers could not
reproduce the reference. With open literature and open-source tools every
reference can be rerun by anyone. For correlation, synthetic data with a known
error is a stricter test than a measurement: the right answer is known, so we
can check that the method finds it.

**Risk.** Synthetic data contain no real-world effects (variable contact
resistance, sensor placement and self-heating, convection in a lab). If a test
setup becomes available, add a physical experiment (E-01) and compare.

---

## D-013 Time-dependent loads: tables, step averages — accepted

Date: 2026-12-01.

**Decision.**

1. *Input.* Time-dependent loads are a `LoadTable`: times and, per node
   name, loads in W, linear in between; a time written twice is a jump
   (e.g. eclipse entry). Arbitrary functions are not accepted; the user
   samples them into a table.
2. *Use in the solver.* `solve_transient(..., loads=...)` adds, in every
   step, the exact average of the table over that step to the model's
   constant loads. The table must cover [0, t_end] and name only diffusion
   nodes.
3. *Validation.* V-08: one node under a sinusoidal load, against the closed
   form including the initial transient, with an error bound from the
   discrete transfer function; and a tight check against the exact discrete
   backward Euler solution.

**Alternatives.** (1) A Python callable q(t); (2) the load at the end of the
step, $q(t_{n+1})$; replacing instead of adding to the constant loads.

**Rationale.** (2) A jump inside a step (eclipse entry or exit) makes the
point value put in up to $q_s h$ too much or too little energy per jump.
Over one orbit with a random position of the jumps the error is about 1 % of
the sunlit energy at $h$ = 60 s and up to 8 % at 300 s. If the orbit period
is a multiple of $h$ the jumps fall at the same place every orbit and the
error repeats with the same sign, which biases the mean temperature. The
step average puts in exactly the right energy; it does not change the order
of accuracy. (1) A table makes the step average exact and cheap (a
cumulative integral); a callable would need numerical quadrature and hides
jumps. Orbital loads will be computed as tables anyway. Adding to the
constant loads keeps component dissipation and environmental loads separate.

(3) For V-08 the discrete transfer function of backward Euler with the step
average is $H_d = F / (G + C (1 - e^{-i\omega h})/h)$ with
$F = \cos(\omega h/2) e^{-i\omega h/2}$ for a table sampled at the steps.
The error against the continuous solution is at most
$2 q_1 |H_d - H| + (h/\tau)/(2e) |K|$ (periodic part, its effect on the
initial transient, and the transient itself). The amplitude errors of the
two load rules are equal; they differ in phase ($+3.4\cdot10^{-3}$ rad
for the point value, $-2.5\cdot10^{-3}$ rad for the average), about 0.04 K
here. The bound alone does not see that difference; the tight check does
(tested by switching the rule).

**Not done.** Periodic or tiled tables for many orbits; loads that depend on
temperature.

---

## D-014 Orbit geometry: circular orbit, cylindrical shadow — accepted

Date: 2026-12-01.

**Decision.** `CircularOrbit` describes a circular orbit by its altitude and
beta angle. The Earth's shadow is a cylinder of radius $R_E$ along the
anti-Sun direction: no penumbra, no atmosphere. Eclipse entry and exit times
are computed in closed form (`eclipse_intervals`), so load tables (D-013) can
place the jumps exactly. Constants: $R_E$ = 6 378 137 m and
$\mu$ = 3.986004418e14 m³/s² (WGS 84).

**Alternatives.** A conical umbra/penumbra model with a partly visible Sun;
an effective Earth radius that includes the atmosphere.

**Rationale.** The edge of the cylinder is where the line from the
satellite to the Sun's centre grazes the Earth, i.e. where about half of the
solar disk is hidden: the middle of the penumbra. The light curve through
the penumbra is close to symmetric about that point, so a sharp jump puts in
too much energy on one side of it and too little on the other, and the two
nearly cancel. With the exact step averages of D-013, jumps that fall inside
a time step also put in the right energy.

The duration of a penumbra transit grows with β, so "the penumbra is shorter
than a time step" is *not* a valid argument at high β. The table gives the
transit time and the sunlit time per orbit of a penumbra model minus that of
the cylinder (uniform solar disk, exact overlap of the solar and Earth disks;
positive: more sunlight with the penumbra):

| Orbit | β | Penumbra transit | Sunlit-time difference per orbit | % of period |
|---|---|---|---|---|
| 400 km | 0° | 8.2 s | +0.002 s | 0.0000 |
| 400 km | 30° | 9.7 s | +0.003 s | 0.0001 |
| 400 km | 50° | 14.2 s | +0.009 s | 0.0002 |
| 400 km | 60° | 21.0 s | +0.029 s | 0.0005 |
| 400 km | 65° | 30.6 s | +0.088 s | 0.0016 |
| 400 km | 68° | 48.3 s | +0.347 s | 0.0062 |
| 400 km | 70° | 191.0 s (partial only) | +17.750 s | 0.3196 |
| 800 km | 0° | 9.0 s | +0.003 s | 0.0000 |
| 800 km | 30° | 10.8 s | +0.005 s | 0.0001 |
| 800 km | 50° | 17.7 s | +0.021 s | 0.0003 |
| 800 km | 60° | 40.1 s | +0.240 s | 0.0040 |
| 800 km | 62° | 81.5 s | +1.954 s | 0.0323 |

Generated by `experiments/penumbra.py`. While the orbit passes through the
umbra the difference stays below 0.35 s per orbit (below 0.03 s for
β ≤ 50°). Within about a degree of the critical β, where the eclipse is only
partial, the cylinder misplaces seconds to tens of seconds of sunlight per
orbit (17.8 s, 0.3 % of the period, at 400 km and β = 70°); the eclipse
itself is short there.

**Limitations.** (1) Grazing eclipses within about a degree of the
critical β, see above. (2) At high β, thin parts with a time constant of the
order of the penumbra transit (solar cells, outer MLI layers, τ ≈ 30 s) see
a jump instead of a ramp of up to a minute: the energy is right, but their
peak temperatures can differ slightly. (3) Atmospheric absorption and
refraction enlarge the effective shadow and can shift entry and exit by a
few seconds; if needed, add an effective Earth radius as one parameter.

## D-015 External surfaces, local frame, direct solar and Earth IR loads — accepted

Date: 2026-12-01.

**Decision.**

- A `Surface` belongs to one node and has an area $A$, a solar absorptivity
  $\alpha$, an IR emissivity $\varepsilon$ and an outward normal. A node can
  have several surfaces; their loads add up per node.
- `Surface.add_to(model)` creates the surface's radiative link to deep space,
  $R = \varepsilon A$, through the public `Model` API. $\varepsilon$ and $A$
  are therefore defined only in the surface.
- Normals are fixed in a local frame of a nadir-pointing spacecraft
  (right-handed, rotating with the orbit; orbit frame as in D-014):

  | Axis | Name | Direction |
  |---|---|---|
  | $x$ | ram | velocity, $\hat v = \hat z_\text{orbit} \times \hat r$ |
  | $y$ | orbit normal | orbital angular momentum, $\hat z_\text{orbit}$ |
  | $z$ | zenith | away from the Earth, $\hat r$; nadir is $-z$ |

  Check: $\hat x \times \hat y = \hat z$. At β = 0, phase 0, the Sun is at
  the zenith at $t = 0$ (orbit noon).
- Loads, with $S$ the solar flux and $q_\text{IR}$ the Earth IR flux:

```math
Q_\text{sun} = \alpha S A \max(0, \hat n \cdot \hat s)\,[\text{sunlit}], \qquad
Q_\text{IR} = \varepsilon\, q_\text{IR} A\, F_E(\gamma, H)
```

  $F_E$ is the view factor from a small flat surface to a sphere, with
  $\gamma$ the angle between the normal and the direction to the Earth's
  centre and $H = r/R_E$. For $\gamma \le \pi/2 - \arcsin(1/H)$ the whole
  visible cap is in front of the surface and $F_E = \cos\gamma / H^2$; beyond
  that the closed form of Howell's catalog, B-43 (Cunningham 1961), is used.
  It is checked against a direct numerical integral over the visible cap
  (V-10). Nadir pointing keeps $\gamma$ fixed, so $Q_\text{IR}$ is constant.
- `Environment(solar_flux, earth_ir)` has no default values. Environment
  values depend on the season and the hot or cold case and are given
  explicitly, with a source.
- `orbital_loads` returns a `LoadTable` (D-013): rows at most 30 s apart,
  plus the exact eclipse entries and exits as jumps (two rows at the same
  time) and the zeros of $\hat n \cdot \hat s$ as kinks. The shadow state of
  every row comes from `eclipse_intervals` only, with one-sided values at the
  ends of the run: at $t = 0$ the value just after, at $t_\text{end}$ the value
  just before. `in_shadow` is not used here: exactly on an eclipse edge it can
  go either way by rounding, and a run that starts at eclipse entry (a natural
  worst-case choice) then got a sunlit first row and a wrong first interval
  (half the load instead of zero over the first 30 s).

**Alternatives.** Surface properties as extra fields of `Node`
(mixes geometry into the network); $\varepsilon$ and $A$ given twice, in the
surface and in a hand-made link (easy to let them disagree); $F_E$ from a
numerical integral at run time (slower, and the closed form is exact).

**Rationale.** The table is linear between rows. For a cosine sampled every
$\Delta t$ the chord error is at most $(\omega \Delta t)^2/8$ of the peak:
1.4e-4 at 30 s for a 90 min orbit. At a kink of $\max(0, \cos)$ without a row
the error would be of order $\omega \Delta t/4$, about 1 %, so kinks get rows.
A jump between rows would be smeared over one interval; with two rows it is
exact, and the step averages of D-013 put the right energy into a time step
that contains it. V-11 checks the orbit average against closed forms; the
interpolation test checks the pointwise $(\omega \Delta t)^2/8$ bound and
fails if the kink rows are removed.

**Scope.** Not included: self-shadowing between surfaces of the spacecraft,
and radiation between surfaces (that is the job of the user's
`RadiativeLink`s); albedo (added in D-016); attitudes other than nadir pointing;
specular reflection. The Earth is a uniform sphere: no oblateness, no
atmosphere, no latitude dependence of the IR emission.

## D-016 Albedo: exact cap integral by default, simple model as an option — accepted

Date: 2026-12-01.

**Decision.** The albedo load is $Q_\text{alb} = \alpha\, a\, S A\, F_a$
for a Lambertian Earth of uniform albedo $a$ (`Environment.albedo`, no
default). `orbital_loads(..., albedo="exact")` is the default:

```math
F_a = \frac{1}{\pi}\int_\text{visible cap} \max(0, \hat P\cdot\hat s)\,
\frac{\cos\theta_s \cos\theta_e}{d^2}\, dA
```

on a fixed grid of 128 × 256 points (Gauss–Legendre in the polar angle from
the sub-satellite point, midpoint rule in azimuth). For a nadir-pointing
spacecraft the visible cap is fixed in the local frame, so the geometry
part (both cosines, $1/d^2$, quadrature weights) is computed once per
surface; only the sunlit weight $\max(0, \hat P\cdot\hat s)$ changes from
row to row, and a whole table is one matrix product, done in blocks of 256
rows to bound memory (a one-day table in one block would need ~0.75 GB).
`albedo="simple"` keeps the common closed-form approximation
$F_a \approx F_E(\gamma)\max(0, \cos\theta_{ss})$, for hand checks and for
comparison with literature data that use it; only this model gets table rows
at $\theta_{ss} = 90°$, where it has a kink.

**Alternatives.** Simple model by default, exact integral only in tests;
a precomputed table of $F_a$ over $(\theta_{ss}$, tilt, azimuth$)$.

**Rationale.** The simple model ignores which way a tilted surface faces.
Its error near the terminator is small (−2.3 % of the peak at
$\theta_{ss} = 90°$, ~0 at 100°: the sunlit strip beyond the terminator lies
near the horizon, where both the surface and the ground are seen obliquely).
The real error is the azimuth: a sideways surface facing the Sun gets up to
8 % (of its peak) too little, one facing away up to 8 % too much. Whether this
cancels over an orbit depends on β (400 km, `experiments/albedo_models.py`):

| Face | β = 0°: mean error | worst instant | β = 60°: mean error | worst instant |
|---|---|---|---|---|
| nadir | +0.2 % | 2.3 % | −0.4 % | 4.6 % |
| ram / wake | +0.2 % | 8.2 % | −0.5 % | 10.0 % |
| +orbit normal (Sun side) | +0.5 % | 2.6 % | −18.9 % | 12.7 % |
| −orbit normal (shade side) | +0.5 % | 2.6 % | +27.0 % | 17.5 % |

"Worst instant" is in % of the face's own peak albedo. At β = 60° the Sun-side
face gets 1.57 times the orbit-average albedo of the shade side, which the
simple model gives the same value: −19 % and +27 % systematic errors on the
face where a radiator typically goes at high β. The exact integral costs
little: 6 faces × 720 rows take well under a second.

**Accuracy.** V-12 fixes the grid: 7.1e-6 (absolute, on $F_a$) against the
same integral on 1200 × 2400 points, tolerance 2.5e-5. The exact $F_a$ has no
kink at the terminator but is strongly curved there, so between table rows
30 s apart its chord error is ~1e-3 of the peak (8.3e-4 nadir, 1.3e-3 ram at
400 km), not the cosine bound 1.4e-4 of D-015. The simple model is at 1.4e-4
with its terminator rows, 8.4e-3 without.

**Shadow.** The albedo load is not switched off in eclipse; it does not need
to be. From inside the cylindrical shadow (D-014, radius $R_E$) the angle
between $\hat r$ and $\hat s$ exceeds $90° + \arccos(R_E/r)$. The edge of the
visible cap of the source sphere (radius $R_s \ge R_E$, D-017) is at
$90° + \arccos(R_s/r)$, no later, so no sunlit part of it is visible and
$F_a = 0$ by geometry (tested). With $R_s = R_E$ the albedo vanishes exactly
at eclipse entry for β = 0; with $R_s \gt R_E$ it vanishes slightly before.

**Caution for environment data.** A published albedo value may
have been derived together with a specific model, e.g. a correction for the
Sun's zenith angle that assumes the $\cos\theta_{ss}$ form of the simple
model. Check what the source assumes before combining its $a$ with the exact
geometry. For the NASA data used in D-017 this is done there.

## D-017 Design environments: NASA/TM-2001-211221 with a 30 km source sphere — accepted

Date: 2026-12-01.

**Decision.** Hot and cold environments come from NASA/TM-2001-211221
(Anderson, Justus, Batts 2001; public domain), module
`design_environments`:

- **Albedo and OLR.** Tables 4.2.3-1 to -3 (low ≤ 30°, medium ≤ 60°, high
  inclination; retrograde $i$ counts as $180° - i$): "engineering extreme"
  albedo–OLR *pairs* (0.04 / 99.96 percentiles of ERBE data) for seven
  averaging times, three cold cases (minimum albedo, combined minimum,
  minimum OLR) and three hot ones. Albedo and OLR are never combined across
  pairs: high albedo comes with low OLR and vice versa, and maximum albedo
  with maximum OLR would be an environment that does not occur.
- **All six cases are run.** STEM picks one case from the α/ε ratio of a
  spherical satellite; the TM itself (§5.3) says this may not give the
  extremes for complex geometry and that the alternatives should be checked.
  Runs are cheap, so the design extremes are the extremes over all six.
- **Source sphere at $R_E$ + 30 km** for albedo and OLR ("top of
  atmosphere", TM §3.2 and §3.4.1); `Environment.source_altitude`, no default.
  The shadow cylinder stays at $R_E$ (D-014). For a nadir plate the exact
  sphere gives $(R_E/(R_E + 30\,\text{km}))^2 = 0.9906$ less flux with a
  surface source, at any altitude; the TM's own estimate
  $(R_E + A)^2/(R_E + 30\,\text{km} + A)^2$ (0.9911 at 300 km) is an
  approximation and is not used in tests. The STEM user's guide scales the
  fluxes by $(r_{30}/r)^2$, consistent with the sphere. Consequence: albedo
  now vanishes slightly before eclipse entry (D-016).
- **Albedo depends on the solar zenith angle** (TM §4.2.1): the tabulated
  value is for SZA = 0, and at each table row
  $a = a_0 + c(\min(\theta_{ss}, 90°))$ with the TM's fourth-order polynomial
  $c$ (`Environment.sza_correction`). SZA is the angle between the Sun–Earth
  and Earth–satellite vectors (TM §3.4.2), our $\theta_{ss}$. The fit used
  data with SZA ≤ 65°; the polynomial is clipped at 90° because beyond it
  grows quickly (0.47 at 100°, 0.69 at 110°). $c(90°) = 0.314$, so
  `Environment` rejects $a_0 + c(90°) \gt 1$; all tabulated values pass.
- **Direct solar flux** 1360.8 W/m² (Kopp and Lean 2011) scaled by the TM's
  ratios 1414/1367 (hot) and 1322/1367 (cold): 1407.6 and 1316.0 W/m². The
  ratios come from the Earth–Sun distance, ±1.7 %, which changes the flux by
  ±3.4 %. The TM's 1367 W/m² is an older WRC value; albedo is a ratio, so the
  newer flux does not conflict with the tables. The TM's optional ±5 W/m²
  for measurement uncertainty and solar cycle is not included.
- **Averaging time** from a thermal time constant τ: the longest tabulated
  time not longer than τ (`averaging_time`, rule "conservative"). This is a
  deliberate deviation from STEM, which recommends the next *longer* time
  (STEM user's guide, FAQ 1–2 and §3.3.4); shorter averages give more extreme
  values. The STEM rule is available for comparison (rule "stem"). How τ is
  computed for a node is not part of this decision.

**How the SZA correction fits the exact albedo model (D-016).** The TM says
the correction was tuned to the analysis tools TRASYS, Thermal Desktop and
TSS; it does not describe their albedo geometry. Two facts make the
combination with the exact model safe to about half a percent: (1) Table
4.2.1-1 of the TM is the $\max(0, \cos\theta_{ss})$-weighted orbit average
of $c$ (STEM user's guide, eq. 2.21; V-13 reproduces all ten rows to two
decimals, an unweighted average misses by up to 0.04), i.e. the correction is
defined with the simple model's $\cos\theta_{ss}$ weight; (2) it was fitted
to wide-field flat-plate radiometers looking at nadir, using SZA ≤ 65°, and
for a nadir plate the exact and simple models agree within 0.4 % there
(`experiments/albedo_models.py`). This is an inference, not a statement of
the TM. Because the tabulated ⟨c⟩ carries the simple model's weight, an orbit
average computed with the exact model differs slightly from the table; that
is expected, not an error. The per-row correction itself is unaffected.

**Data.** The tables were copied from the page images of the TM and checked
a second time against the PDF. Averaging times are taken from the table row
headers; the STEM user's guide (FAQ 2) writes "15 minutes (1800 sec)", but
1800 s is the 30 minutes of the tables. Two hot OLR values (high inclination,
6 h and 24 h) carry a TM note: they may underestimate the maximum for
always-daylight sun-synchronous orbits by about 15 W/m² (kept in the code
next to the values). The mean albedo and OLR printed below each table are kept
too. Some columns do not change monotonically with the averaging time (e.g.
the albedo of the low-inclination maximum-OLR pair at 30 min, 0.17, is lower
than its neighbours); that is how the TM prints them. They are not
"corrected", and no test assumes smooth columns.

**Alternatives.** STEM's single-case selection; the TM's 1322/1367/1414
W/m²; no SZA correction (Lambertian, as in many older analyses, which the TM
calls less appropriate); a source sphere at $R_E$.

**Amendment (2026-12-03): constant environment, not the TM's pulses.**
`design_environments` holds the extreme pair of the chosen averaging time
over the whole run. The TM (§5.3, Figure 5.3-1; the method of Ungar and
colleagues for the Space Station) instead uses a base environment, the 90 min
(5400 s) pair plus the orbit-average SZA correction, for the initialization
and the rest of the orbit, and applies the shorter extremes (896 s and 128 s)
as nested step pulses for their own duration only, centred on orbit noon in
hot cases and on noon + 180° in cold cases. Holding, say, the 128 s extreme
for a whole orbit (for a part with τ ≈ 200 s) is therefore a harsher envelope
than the TM describes. This is accepted for now and must be kept in mind when
reading margins. A pulse profile needs no new physics: the loads are linear in
albedo and OLR, so it is the base table with the pulse table switched in over
the pulse interval. The TM also notes that specifications usually give the
profiles without the SZA correction, because a system flies at many β.

**Amendment (2026-12-03): where the SZA correction is evaluated.** The
correction is applied once per table row, with the solar zenith angle at the
sub-satellite point, uniformly over the visible cap. Evaluating it at every
ground point inside the integral, $a_0 + c(\theta_P)$, costs the same and is
closer to the physics (each scene has its own solar zenith angle). It is not
done, because the TM defines the correction as a function of the satellite's
SZA and fits it to wide-field radiometers looking at nadir, for use with
tools that take one albedo value per orbit position; evaluating it per ground
point would be a model of our own whose calibration against those data cannot
be checked. The price is a face-dependent error of the same kind as the simple
model's azimuth error, but smaller. Orbit-average albedo load, per row
divided by per ground point ($a_0 = 0.30$, 400 km, 30 km source sphere;
`experiments/albedo_models.py`):

| β | nadir | ram | +orbit normal (Sun side) | −orbit normal (shade side) |
|---|---|---|---|---|
| 0° | 1.000 | 1.002 | 0.999 | 0.999 |
| 60° | 1.006 | 1.008 | 1.056 | 0.952 |

So at high β the orbit-normal faces carry about ±5 % on the albedo load from
this choice alone; this is a limitation of the model.

**Amendment (2026-12-22): a second reading of the tables.** The tests
checked only a few of the 126 albedo–OLR pairs directly. Changing the 1800 s
maximum-OLR pair of the 30–60° band from 282 to 272 W/m² passed all of them,
although this pair sets the battery's hot maximum in the 3U example. The
tables are now also stored in `tests/test_design_environments.py`, read
from the text layer of the PDF instead of the page images, and both
readings must agree. The text layer is damaged in one of the 126 pairs
("10S" for 108 W/m², high band, 16 s, minimum OLR). That one was read again
from an enlarged page image.

## D-018 Orbital runs use a time step of P/n — accepted

Date: 2026-12-01.

**Decision.** For orbital transients the time step is the orbit period
divided by a whole number, $\Delta t = P/n$, and $t_\text{end}$ is a whole
number of periods. `solve_transient` needs $t_\text{end} = k\,\Delta t$
(D-011); with this choice no solver change is needed (checked:
$\Delta t = P/180$, $t_\text{end} = 3P$ ends exactly at $3P$).

**Rationale.** Every orbit is sampled at the same phases, so the periodicity
of a run can be checked directly as $|T(t + P) - T(t)|$ at the time steps.
The step averages of D-013 put the exact energy of each step into the
solution, so a step that does not line up with eclipse entry or exit does not
bias it.

**Alternatives.** A shorter last step in `solve_transient`; a user-supplied
time grid. Both change the solver for no gain in these runs.

## D-019 Attitudes fixed in the local or the inertial frame — accepted

Date: 2026-12-03.

**Decision.** Surface normals are given in body axes. `Attitude` places the
body axes in one of two frames, with a 3 × 3 rotation that maps body to frame
components, $v_\text{frame} = R\,v_\text{body}$ (its columns are the body
axes written in the frame):

- **local** (ram, orbit normal, zenith; D-015): nadir pointing is the
  identity and the default of `orbital_loads`; fixed yaw, pitch or roll
  offsets are other constant rotations;
- **inertial** (the orbit frame of D-014): for a circular orbit and a fixed
  Sun, a sun-pointing spacecraft is fixed here. `Attitude.sun_pointing`
  turns a body primary axis to the Sun and a body secondary axis as close as
  possible to the orbit normal. At β = ±90° the Sun lies on the orbit normal
  and that target is undefined; the limit from |β| < 90° is used instead,
  −sign(β) times the orbit-noon direction, so that the attitude does not flip
  by 180° at β = ±90° (corrected 2026-12-03: the first version used
  +orbit noon on both sides and flipped at β = +90°).

The constructor checks that the matrix is a rotation (orthonormal columns,
determinant +1, tolerance 1e-9). Spinning spacecraft are out of scope.

**Physics.** In the local frame the normal of an inertial face is
$\hat n_L(t) = L(t)^\mathsf{T}\hat n$, with $L(t)$ the local axes. Then:

- direct solar $\max(0, \hat n_L\cdot\hat s_L)$: for an inertial attitude
  $\hat n$ and $\hat s$ are both fixed in the orbit frame, so the product is
  constant (zero in eclipse) and no kink rows arise;
- Earth IR $F_E(\gamma(t))$ with $\cos\gamma = -n_{L,z}$, from the closed form
  per row. Measured at 400 km, the chord error between 30 s rows is largest at
  the peak ($\gamma = 0$, where $F_E$ is a cosine):
  $(\omega\Delta t)^2/8 = 1.43\times10^{-4}$ of the peak; near the edge where $F_E$ goes to zero it is
  $6.5\times10^{-5}$, so no extra rows are needed (tested);
- exact albedo: the visible cap depends only on the position, so it stays
  fixed in the local frame for any attitude. Only the surface factor
  $\max(0, \hat n_L(t)\cdot\hat d_j)$ changes from row to row; the method of
  D-016 is kept, at about twice the cost (6 faces × 720 rows in about 1 s).

**Alternatives.** Attitude as a function of time (more general, but nothing
needs it yet); quaternions (no gain for constant rotations); only nadir and
sun pointing as fixed options (offsets and other inertial attitudes would
need code changes).

**Rationale.** Two frames with a constant rotation cover nadir pointing with
offsets, sun pointing and other inertially fixed attitudes with one small
class. The direction of the matrix is the most common source of errors in
such code, so it is stated in the docstring and a test with a 90° yaw fails
if the transpose is used (checked: 4 tests fail with the transpose).

**Spin (deferred).** When spin is added: average the *loads* over the spin
phase, not the normals, because $\max(0, \cdot)$ is not linear; and use
Cunningham, NASA TN D-1842 (1963), the exact derivation for a flat plate
spinning about an arbitrary axis, as the reference (its results are given as
graphs only).

## D-020 Example 3U CubeSat: modelling choices — accepted

Date: 2026-12-03.

**Decision.** `examples/cubesat_3u.py` is a nine-node model (four long faces
with body-mounted cells, two clear anodized end faces, an electronics stack,
a battery) in a 400 km, 51.6° orbit, nadir pointing, run for the six design
environments of D-017 at β = −75° … 75° in 15° steps plus ±69° (just below
the critical β of 70.2° at 400 km; β_max = i + 23.44° = 75°). Its choices:

- **Inputs** live in one module, `examples/cubesat_3u_data.py`. Every value
  carries a source (Kauder, NASA/TP-2005-212792, Tables 4.4 and 4.7; NIST
  cryogenic database fits for 6061-T6) or the mark *illustrative, to be
  verified*; a test fails if a value has neither. The coating tables give the
  **normal** emittance ε_n, used here as the hemispherical one (for dielectric
  coatings the hemispherical value is usually a few percent lower; converted since
  D-052). k and c_p
  of 6061-T6 are taken at 293.15 K and held constant; from the same fit c_p is
  7 % lower at −40 °C.
- **Original solar cell rule** (superseded on 2026-12-22, see the amendment
  on electricity). Hot cases: efficiency η = 0, all absorbed sunlight becomes
  heat. Cold cases: α_eff = α − η, the electrical power leaves the face. The
  stack dissipation is held fixed, so the power taken from the cells is not
  returned to the stack; both choices push towards the extreme.
- **Original internal radiation** (superseded on 2026-12-19) uses the two-surface grey-body exchange factor,
  `grey_body_R` (V-14), at the same cost as εAF. εAF assumes the second
  surface is black and overestimates the exchange: 20 % for two large
  parallel plates with ε = 0.8. Reflections via third surfaces are still
  neglected (a full radiosity network would include them).
- **Loads.** Four unit tables per β (direct solar, albedo, the SZA part of
  albedo, Earth IR; α = ε = 1, unit fluxes) are combined linearly for each
  case. This is exact because the loads are linear in S, a, q_IR, α and ε;
  a test compares the combination with a direct `orbital_loads` call
  (relative tolerance 1e-12).
- **Averaging times.** Each node gets the averaging time of its local time
  constant τ_i = C_i/|J_ii| (conservative rule, D-017; the STEM rule is
  printed for comparison). One set of runs (6 cases × 13 β) is made per
  averaging time needed, and a node's envelope comes only from the runs of its
  own time. The extreme pair is held for the whole orbit, which is harsher than
  the pulse method of the TM (D-017).
- **Original time step.** The shortest averaging time (hot albedo, β = 0)
  gave a 0.11 K change from P/180 to P/360. The amendments below expand
  the check to all envelope-setting runs and estimate the error at P/180.
- **Periodic state.** Each run starts from the steady state under the
  orbit-average loads and repeats whole orbits until
  max |T(t + P) − T(t)| < 0.01 K (at most 30). The number of orbits is
  estimated beforehand from the slowest mode of C⁻¹J at the steady state of
  the band's mean environment: τ_sys = 6844 s = 1.23 P, so
  (τ_sys/P) ln(10 K / 0.01 K) ≈ 8.5 orbits from a 10 K start error; the runs
  needed 4 to 7.
- **Time constants.** Both are reported: local τ_i (84 s end faces, about
  150 s long faces, 843 s stack, 5000 s battery) and modal (6844, 2624, 466,
  150, 149, 89, 84, 79 s). The local value of the stack misses its coupling
  to the battery, which sets the slowest mode.
- **Energy check.** Over the last orbit, Σ C ΔT equals the energy put in minus
  the energy radiated to space, to 2.4e-15. This is a consistency check of the
  bookkeeping (radiation at end-of-step temperatures and step-average loads, as
  in the solver), not an independent validation; a trapezoid sum would show a
  spurious O(Δt) imbalance.

All numbers above are printed by `python examples/cubesat_3u.py` (390 runs,
about 85 s; one orbit at P/180 takes about 0.04 s).

**Alternatives.** εAF for internal links (simpler to explain, biased);
one run set at the shortest averaging time for all nodes (harsher still for
slow nodes); the TM pulse method (closer to the TM, more code; later);
Crank–Nicolson for a smaller step error (not needed at 0.11 K).

**Rationale.** The example has to show the whole workflow with sources that
can be checked, and every choice that makes the envelope harsher than a
careful design analysis is stated. The limits and many inputs are
illustrative, so the margins it prints are not a design result.

**Amendment (2026-12-03), after the owner's review.**

- *Face-to-face internal radiation is missing.* The inner side of each face
  is linked only to the stack, although the rest of its inner view (55 % for
  a long face with the example's view factor to the stack) goes to the other
  faces. `experiments/cubesat_face_radiation.py` adds
  those links (empty-box view factors from Incropera, Table 13.2, scaled to
  each face's share not seen by the stack, reciprocity restored by averaging,
  grey-body exchange) and reruns the envelope. Linearised at 280 K the added
  links are 0.023–0.029 W/K per long-face pair, against 0.31 W/K of edge
  conduction. The envelope changes by at most 2.9 K: the hot maximum of the
  ±y faces drops by 2.9 K and of +z by 1.5 K (leaving the links out is
  conservative there), while the hot maxima of the end faces, stack and
  battery rise by 0.3–0.6 K (leaving them out is slightly non-conservative
  there), and the cold minima move by at most 0.3 K in either direction.
- *Limits of that estimate (owner's review).* (a) The two-surface formula of
  `grey_body_R` is itself approximate in an enclosure of seven surfaces: in
  the empty box (ε = 0.86) it gives 10–12 % more exchange than the full
  radiosity (Gebhart) solution — opposite long faces 102.6 vs 91.5 cm²,
  adjacent long faces 81.8 vs 74.3 cm², long to end face 23.2 vs 20.6 cm² —
  so the 2.9 K above is roughly 0.3 K too large. The same approximation is
  in the example's existing face–stack links. (b) The example's interior view
  factors are not a closed set: by reciprocity the stack sends only 72 % of
  its view to the faces ($\sum_f A_f F_{f,s} = 0.0672$ m² against
  $A_s = 0.0928$ m²), where a closed box needs nearly 100 % (minus the share
  to the battery). Both are covered by the *illustrative* mark, but stated
  here.
- *Decision (owner, 2026-12-03):* face-to-face links are not added now.
  Adding them would stack two approximations (scaled, inconsistent view
  factors and a two-surface formula outside its range). In Phase 2 a closed,
  consistent set of interior view factors from Monte Carlo will be solved
  with a radiosity network (Incropera §13.3; Gebhart).
- *Specific heat of 6061-T6.* The NIST fit gives 943 J/(kg K) at 293 K;
  pure aluminium in the NIST-JANAF tables (Al-002, crystal) has
  24.209 J/(mol K) at 298.15 K, i.e. 897 J/(kg K) (the alloy may differ
  slightly). The difference, +5 %, is at the edge of the fit's
  stated 5 % error, so capacitances and time constants in the example are
  about 5 % high. Noted in `examples/cubesat_3u_data.py`; values unchanged.

**Amendment (2026-12-17), after an independent review.**

- *The β grid missed the hottest orbit.* The grid of 15° steps plus ±69°
  ("just below the critical β") stepped over the critical β itself,
  β* = 70.218° at 400 km. Near β* the eclipse falls like √(β* − β) and
  vanishes at β*, while the faces stay about as well lit, so the hottest
  orbit of most nodes is at β* itself (battery: 44.5 °C there, against
  42.2 °C at the best point of the old grid). The reasoning for ±69° looked
  only at where the eclipse changes fastest, not at where the hot extreme
  is. *Decision (owner):*
  the starting grid has 15° steps, the exact ends of the reachable range
  (±75.039°), β* rounded up to 0.001° (so that it has no eclipse) and
  β* ± 1°, both signs; then the β steps next to every node's extremes are
  halved down to 0.25°. A tolerance on the change alone (0.1 K, first
  version) stopped too early: when the extreme stays at the same β after a
  halving, the change is zero while the steps next to it are still wide; it
  had stopped at β* + 0.25°, below the peak. The change in the last
  halving is printed instead (0.00 K), with a note if it reaches 0.1 K.
- *The time-step check used one convenient run.* It checked β = 0°,
  hot_albedo, 16 s (0.11 K) and applied P/180 to all runs; another run of the
  same sweep changes by 0.74 K from P/180 to P/360 (+y face minimum of
  `periodic_run` at β = 69°, hot_olr, 128 s), above the 0.5 K criterion.
  The check reruns every case that sets an extreme at P/360 and P/720.
  The largest changes relative to P/180 are 0.06 K and 0.09 K. The
  follow-up below gives the acceptance rule. A run that fails to reach a
  periodic state in 30 orbits or requires a step finer than P/1440 raises
  an error.
- *New envelope* (`python examples/cubesat_3u.py`, 668 runs before the follow-up):
  the cold minima are unchanged (all at β = 0°); the hot maxima rise, all
  but +z now at ±70.218°: battery 42.2 → 44.5 °C (margin −2.2 → −4.5 K),
  stack 40.6 → 43.2 °C, ±y 65.5 → 67.3 °C, −z 45.6 → 48.2 °C, end faces
  36.4/39.2 → 39.0/41.5 °C; +z stays at 52.7 °C (hot_albedo, −27.657°).
  With the approximate face-to-face links of the amendment above the
  envelope still changes by at most 2.9 K (`experiments/cubesat_face_radiation.py`):
  ±y −2.9 K, +z −1.6 K, −z −1.0 K, end faces +0.5 to +0.7 K, stack and
  battery +0.3 K, cold minima at most 0.3 K.
- *Not yet compared:* the cylindrical shadow against a penumbra model right
  at β*, where the peak sits. At 400 km the eclipse is partial only from
  69.95° to 70.49° (`experiments/penumbra.py`), and β* = 70.22° lies in the
  middle of that band: with a penumbra, the orbit at β* still loses part of
  its sunlight, and the first orbit without any shadow is at 70.49°. The
  size of that effect on the hot peak is open (the package has no penumbra
  load model).

**Follow-up to D-020 (2026-12-17).** The 0.25° limit applies to each gap
beside an extreme. Halving only at 0.5° or more left gaps of 0.469° from
the original 15° grid. Split every gap above 0.25° and test the actual
neighbours even when the extreme stays put.

For an extreme Q at step h, let d₂ and d₄ be the absolute differences
between Q(h) and the results at h/2 and h/4. The leading error term of
backward Euler is proportional to h. Estimate the error at h with
max(2 d₂, 4 d₄ / 3) over the selected extremes. Repeat the sweep at h/2
when this reaches 0.5 K. Peak sampling can disturb the first-order trend,
so the estimate is a diagnostic. Using the unrounded changes gives a
maximum estimate of 0.13 K and the reported step remains P/180.
The sweep now has 570 initial runs and 112 added runs. The envelope
is unchanged to 0.1 °C.

**Amendment to D-020 (2026-12-19) — closed 3U interior.**

This replaces the original six links and the deferred face-to-face estimate.
Keep nine thermal nodes including space. Treat the shell as a zero-thickness
0.34 × 0.10 × 0.10 m cavity for ray tracing, with the original thicknesses
retained for conduction and capacitance. Centre an opaque 0.25 × 0.08 × 0.08 m
stack inside it (45 mm axial gaps, 10 mm transverse gaps). Treat the battery
as shielded, coupled only through its existing stack conductor. No separate
battery surface, ports, brackets, harnesses or internal partitions are
modelled. Geometry and contacts are illustrative.

Trace 200,000 cosine-weighted rays per rectangle (seed 2026), with six
inward shell normals and six outward stack normals. Apply the closed fit
(D-028). Average the fitted matrix over the 16 equivalent labellings from
independent axis reflections and y/z interchange. Each permutation
preserves area, row sums and reciprocity. This removes spurious sampling
asymmetry without averaging the exterior loads. A split +y panel permits
only x and z reflections.

The original long and end panel views to the stack were 0.45 and 0.30.
The computed totals are 0.633703 and 0.330820. By reciprocity the sum of
panel area times direct view to the stack changes from 0.0672 to 0.0928 m²,
or 72.4 % to 100 % of its surface. The convex stack cannot see itself.
V-20 checks the two distinct views from a stack face to its facing panel
against closed forms (worst absolute difference 0.000399 or less).
Closure alone would not demonstrate correct shadowing.

Solve all twelve diffuse-grey radiosities (ε = 0.86, D-024). Let B map node
temperatures to their surfaces, with one 1 per surface row. The off-diagonal
entries of Bᵀ R B give 15 panel-to-panel and 6 panel-to-stack links. Exchange
within an isothermal node cancels. No interior link goes to space. Cache
the result by geometry, emittance, subdivision, ray count and seed.
The stack's local time constant falls from 843 to 780 s and the slowest
mode from 6844 to 6697 s. The selected averaging times are unchanged.

**Envelope comparison.** Run `python experiments/cubesat_face_radiation.py`.
Both sweeps use the same external loads and convergence tests (570 initial
runs and 112 added per sweep). Conservative averaging rule, °C, with
differences in K calculated before rounding. Use `--approx` only to
reproduce the old empty-box estimate.

| Node | Min old | Min new | Δ min | Max old | Max new | Δ max |
|---|---:|---:|---:|---:|---:|---:|
| +x | -36.92 | -37.35 | -0.43 | 38.95 | 39.59 | +0.63 |
| -x | -37.68 | -38.11 | -0.43 | 41.46 | 41.91 | +0.45 |
| +y | -45.72 | -45.01 | +0.71 | 67.35 | 65.10 | -2.24 |
| -y | -45.72 | -45.01 | +0.71 | 67.35 | 65.10 | -2.24 |
| +z | -47.78 | -46.98 | +0.81 | 52.74 | 50.34 | -2.40 |
| -z | -43.00 | -42.41 | +0.59 | 48.22 | 47.58 | -0.64 |
| stack | -29.69 | -30.77 | -1.08 | 43.22 | 43.71 | +0.49 |
| battery | -17.42 | -18.07 | -0.66 | 44.53 | 44.81 | +0.29 |

All minima occur at cold_olr, β = 0°. The +z maximum moves from
|β| = 27.657° to 28.593° (hot_albedo). Other maxima remain at
|β| = 70.218° (hot_olr). The battery still exceeds both illustrative
limits (0 and 40 °C). The P/180 time-step estimate for the new extremes
is 0.12 K. The runs reach periodicity in 4–7 orbits. The last-orbit
energy residual checks the discrete equations only.

**Spatial sensitivity.** Run `python experiments/cubesat_node_count.py`.
Split just +y, the hottest panel, into equal cells. Keep the two nominal
extreme cases, 128 s environment and P/360 fixed. Divide its capacitance,
outer emitting area and absorbed power by n². Use centre-to-centre plate
conductances within the panel. Each boundary segment has 1/n of the joint
conductance in series with the half-cell and neighbouring half-plate paths.
Recompute the interior for each mesh. Compare extrema of the instantaneous
area mean with extrema over all cells and times in the last orbit.

| Grid | Cold mean min °C | Cold cell min °C | Hot mean max °C | Hot cell max °C | Largest simultaneous spread, cold / hot K |
|---|---:|---:|---:|---:|---:|
| 1×1 | −45.072 | −45.072 | 65.117 | 65.117 | 0 / 0 |
| 2×2 | −44.767 | −45.102 | 63.725 | 63.793 | 1.741 / 1.776 |
| 4×4 | −44.644 | −45.470 | 63.287 | 65.095 | 3.078 / 5.214 |

At 4×4 the panel mean shifts by +0.428 K cold and −1.830 K hot relative
to 1×1. The local extremes shift by −0.398 K and −0.022 K. Repeating at
P/720 or changing the seed to 2027 at P/360 changes these four **shifts**
by less than 0.01 K. This is a sensitivity check on two cases. It does
not cover input uncertainty or other panels. The hot cell maximum rises
by 1.30 K from 2×2 to 4×4. Its proximity to 1×1 does not establish mesh
convergence. Keep one node per panel for the example's system sweep.
Refine locally before interpreting component temperatures or small margins.
See [temperature maps](docs/images/cubesat_panel.png). No hardware
measurements enter these checks.

**Amendment to D-020 (2026-12-22) — the electricity balance.**

*Fault.* The old solar cell rule did not conserve energy in either kind of
case. In the cold case of the battery (`cold_olr`, β = 0°, 1800 s) the cells
removed 5.42 W from the panels while the stack and the battery dissipated
2.30 W: 3.12 W vanished. In the hot cases all absorbed sunlight became heat in
the panels and the 2.30 W dissipated inside came on top, from nowhere. The
energy check of the last orbit could not see this, because it compares the
heat put into the network with the heat radiated, not with the sunlight.
The cold case was found in an outside review, the hot one while checking it.

*Decision.* The cells deliver what is used inside, in every case. With the
orbit-average load P and the mean sunlight on the cells, direct and
reflected,

```math
f = \frac{P}{\overline{Q}_{\mathrm{cells}}} \le \eta, \qquad
\alpha_{\mathrm{eff}} = \alpha - f
```

Heat into the spacecraft is then the absorbed sunlight plus Earth IR, for
any load: electricity only moves heat from the panels to the units. The
efficiency η = 0.25 is now just the upper limit. A load above it is an error,
since such an orbit cannot repeat.

*Assumptions.* Output that nobody uses stays in the cells as heat. The battery
stores and returns energy without loss. f is constant over the orbit, so the
panels give up heat in proportion to their sunlight. Power radiated by an
antenna is part of the load and leaves the model.

*Alternatives.*

- *Keep both old rules as deliberate margins.* They are not margins on an
  input but an energy error, about 6 K cold and 3 K hot at the battery, and
  would hide the margins that requirements ask for.
- *Always run the cells at η and heat a shunt with the surplus.* Describes
  other power systems. It needs a shunt location, which the example lacks.
- *Let f follow the load and the state of charge in time.* Needs a battery
  model. The panels would shift within an orbit, the average would not.

*New envelope* (`python examples/cubesat_3u.py`, 570 initial and 140 added
runs, conservative averaging rule, °C). "Old" is the envelope of the
2026-12-19 amendment.

| Node | Min old | Min new | Max old | Max new | Margins cold / hot (K) |
|---|---:|---:|---:|---:|---:|
| +x | −37.3 | −32.4 | 39.6 | 37.1 | +7.6 / +47.9 |
| −x | −38.1 | −33.1 | 41.9 | 39.4 | +6.9 / +45.6 |
| ±y | −45.0 | −40.6 | 65.1 | 61.6 | −0.6 / +23.4 |
| +z | −47.0 | −42.6 | 50.3 | 44.8 | −2.6 / +40.2 |
| −z | −42.4 | −38.0 | 47.6 | 44.9 | +2.0 / +40.1 |
| stack | −30.8 | −26.0 | 43.7 | 41.1 | −6.0 / +8.9 |
| battery | −18.1 | −12.0 | 44.8 | 42.2 | −12.0 / −2.2 |

The battery still exceeds both illustrative limits. All minima are at β = 0°.
The +x face and the stack now have theirs in cold_combined instead of
cold_olr. The +z maximum moves to |β| = 30.703°, the other maxima stay at
|β| = 70.218°. The time-step estimate at P/180 is 0.14 K. The slowest mode is
6816 s and the averaging times are unchanged. A separately written
second-order solution with its own loads gives −12.05 and 42.22 °C for the
battery in its two setting cases.

*Repeated studies.* The closed interior against the six historical links
(`experiments/cubesat_face_radiation.py`) changes the envelope by at most
2.18 K (+z maximum), battery −0.60 K cold and +0.24 K hot. For the split +y
panel (`experiments/cubesat_node_count.py`):

| Grid | Cold mean min °C | Cold cell min °C | Hot mean max °C | Hot cell max °C | Largest simultaneous spread, cold / hot K |
|---|---:|---:|---:|---:|---:|
| 1×1 | −40.666 | −40.666 | 61.586 | 61.586 | 0 / 0 |
| 2×2 | −40.337 | −40.676 | 60.233 | 60.317 | 1.853 / 1.744 |
| 4×4 | −40.202 | −41.066 | 59.808 | 61.553 | 3.247 / 5.044 |

*Not covered.* Hot and cold cases still share one load of 2.3 W, and only
nadir pointing is swept.

*Later change.* The battery now also radiates to the stack. D-041 has the
current numbers of this sweep and of the repeated studies.

---

## D-021 Notes site: Zensical with MathJax, published to GitHub Pages — accepted

Date: 2026-12-15.

**Decision.** The theory notes in `docs/notes/` are also published as a
website at https://parlatirsemih-cmd.github.io/thermal-network/: the five
notes and a short home page (`docs/index.md`). Code, `VALIDATION.md` and
`DECISIONS.md` stay on GitHub; the home page links to them. The site is built
by Zensical (pinned, `docs` extra) from `mkdocs.yml` and published by
`.github/workflows/docs.yml`, which builds on every push and pull request in
strict mode (warnings, such as a broken link, fail the build) and deploys from
`main`. Math is typeset by MathJax 3 (pinned version). The notes stay one
source: the same Markdown renders on GitHub and on the site, with GitHub's
math syntax (`$...$` inline, ```` ```math ```` and ```` ```mermaid ````
fences) mapped by `pymdownx.arithmatex` and `pymdownx.superfences`. The theme
uses system fonts, so a visit makes no request to Google Fonts.

**Alternatives.**

- *MkDocs 1.6 with Material for MkDocs 9.* Mature, and the same
  `mkdocs.yml` builds with it (checked: all five notes, no warnings). But
  Material for MkDocs is in maintenance mode (critical fixes only; its team
  now develops Zensical), and MkDocs 1.x would have to be pinned below 2.0,
  whose pre-release drops the plugin system and the YAML configuration.
- *Notes on GitHub only.* No extra tooling, but visitors reach the notes
  only by browsing the repository, and GitHub's math renderer blocks some
  macros (`\operatorname` had to be replaced in note 04).
- *KaTeX instead of MathJax.* Faster, but covers a subset of LaTeX; GitHub
  renders math with MathJax, so MathJax accepts everything that already
  renders there.
- *VALIDATION.md and DECISIONS.md on the site too.* They live at the
  repository root, outside `docs/`; including them needs copies or an extra
  plugin. The home page links to them on GitHub instead.

**Rationale.** Zensical is maintained, MIT-licensed, and reads the existing
`mkdocs.yml`, so the choice is cheap to reverse: the same file builds with
MkDocs 1.6 and Material 9. It is young (0.1.6), hence the exact pin. Checked
locally on the built site with MathJax 3.2.2: 778 formulas typeset across the
five notes, none left as raw text, no MathJax errors; the mermaid diagram of
note 1 is drawn.

---

## D-022 R-01c: ESATAN-TMS albedo from a thesis repository, one fitted coefficient — accepted

Date: 2026-12-15.

**Decision.** R-01c compares our albedo models with the ESATAN-TMS time
series behind Table 4.1 of Meijering's TU Delft MSc thesis (2024), six plate
cases. The data stay in the thesis repository
(github.com/FrankMeijering/ThermalAnalysis, folder `ESATAN/`), which states no
licence: `experiments/r01c_esatan.py` reads them from a local clone and warns
if the clone is not at commit 2658c76, where the numbers were checked; no
file of that repository is copied here, and the case is not part of the
pytest suite or `scripts/update_validation.py`, which must run without it.
ESATAN's inputs are not stated in the thesis. The solar constant
(1414 W/m²) is inferred from the direct-solar peaks and checked by the
script; the albedo coefficient is fitted by least squares, one value for all
six cases, so the case tests the shape of each albedo curve and the ratios
between the cases, not the coefficient. Tolerance: 3 % RMSE of the mean
albedo per case. Time is matched by orbit angle from noon. The plot
(`docs/images/r01c_esatan.png`) shows the ESATAN points with the source named;
the same data are published as figures in the thesis.

**Alternatives.**

- *Copy the CSV files into `tests/`* (as the R-01b readings are). Not without
  a licence; the author has been contacted.
- *Read values off the thesis figures.* Less precise than the files, and the
  same licence question.
- *One coefficient per case, 1 %.* Errors of 0.02–0.20 %, but it would
  test each curve's shape only, not the six cases together.
- *Fixed a = 0.3.* Exact model 2.7–4.7 %: this would test a guess of ESATAN's
  input rather than the model.
- *Wait for the author's reply.* The owner decided to go ahead, since the
  data are public and nothing is redistributed; the case is updated if the
  author gives the actual ESATAN settings.

**Rationale.** The thesis reports albedo errors of 5.8–23.4 % between the
simple model and ESATAN and leaves their cause open. With the ESATAN series
the question can be answered directly: with one coefficient, the exact model
is within 0.4–1.9 % in all six cases, while the simple model, with its own
best coefficient, stays 10–23 % off on faces looking along the flight
direction. A single fitted scalar cannot produce that difference, so it
comes from the shape of the simple model. The residual 1–2 % is of the size
of the unexplained 1 % offset of ESATAN's nadir Earth IR (VALIDATION.md,
R-01c notes), which bounds what a tighter tolerance could show.

**Amendment to D-022 (2026-12-16, author's reply).** The thesis author
agreed by e-mail that the case reads his repository from a clone as set up
here. He no longer has the ESATAN settings of these runs, so the albedo
coefficient stays fitted and the solar constant inferred, as above. The
licence situation of the files is unchanged: they are still not copied into
this repository.

**Amendment to D-022 (2026-12-17, independent review).** The error measure
was described as the thesis's; it is not. Ours is the RMSE over a case's
ESATAN samples divided by that case's mean ESATAN albedo; the thesis code
divides by the mean of its own model on a fine angle grid and drops
outliers. Table 4.1 is therefore shown for its pattern only. The β = 80°
case has 51 samples, not 55. A leave-one-out test of the fitted coefficient
(fitted to five cases, tested on the sixth) gives 0.8–1.9 %, so the single
coefficient is not tuned to each case (`experiments/r01c_esatan.py`).

---

## D-023 View factors between rectangles in closed form — accepted

Date: 2026-12-15.

**Decision.** `thermal_network.view_factors` gives the view factor between
two aligned, directly opposite rectangles, between two rectangles at right
angles that share a full edge (Incropera, Table 13.2; Howell's catalog), and
the 6 × 6 matrix between the inner faces of a closed rectangular box built
from them (`box_view_factors`, face order `BOX_FACES`). These are the exact
references for the radiosity network and the Monte Carlo view factors that
follow, and the interior of the CubeSat example is such a box. V-15 checks
the closed forms against an independent integration (Lambert's contour
formula from each point of the emitting rectangle, Gauss–Legendre over it)
and the box matrices against summation and reciprocity.

The textbook forms are rewritten in one place: each logarithm of a ratio
close to one is computed as `log1p` of (ratio − 1). For distant plates the
whole result sits in that logarithm (F → XY/π for X, Y → 0), and `log()` of
1 + 10⁻¹² keeps only four digits. Before the change F was 9 × 10⁻⁵ too large
(relative) for 1 × 1 plates 1000 apart and exactly 0 at 10 000 apart; after
it the error is below 10⁻⁷ up to 10 000 (`test_parallel_far_apart`). It
grows again to 5 × 10⁻⁵ at a million plate sizes, where the arctangent terms
lose digits; no model needs that range.

**Alternatives.**

- *Keep the formulas in `experiments/cubesat_face_radiation.py`.* They are
  needed by the next steps; that script now imports them from the package
  (its output is unchanged).
- *A general closed form for any two flat polygons* (double contour
  integral). More general, but longer and harder to check; the Monte Carlo
  view factors cover general shapes.
- *Coaxial discs* (in the first plan of this step). Left out until a disc
  shape is needed (owner, 2026-12-15).
- *Numerical integration only.* Slower, and its accuracy falls where two
  rectangles touch along an edge (V-15 needs 64 × 64 points there for 10⁻⁸).

**Rationale.** Closed forms are exact and fast, and they are the yardstick
for everything numerical in this phase. An independent integration, rather
than a table read from a figure, checks the transcription of formulas that
are easy to copy wrongly; it also found the loss of precision above.

---

## D-024 Radiosity network as ordinary radiative links — accepted

Date: 2026-12-15.

**Decision.** `radiosity_R(areas, emissivities, F)` solves the radiosity
equations of an enclosure of grey, diffuse surfaces once, for unit
blackbody powers, and returns the exchange factors R_ij between the surfaces
(Hottel's A_i 𝓕_ij, equal to A_i ε_i B_ij with Gebhart's B) and R_i,space
from each surface to a black space node for the part of its view that
F leaves open (1 − Σ_j F_ij). The net heats are linear in σT⁴ with a
symmetric, zero-row-sum matrix, so these R give exactly the radiosity
solution as `RadiativeLink`s: the solvers do not change. `add_enclosure`
adds them to a model, skipping zero links. Inputs are checked: rows of F
must not exceed one and A_i F_ij = A_j F_ji must hold to 10⁻⁸ (relative),
so that Monte Carlo view factors are corrected before use, not here.
F_ii > 0 (concave surfaces) and ε = 0 (reradiating surfaces) are allowed.

**Alternatives.**

- *Solve for the radiosities inside the solver at every iteration.* Same
  result for grey surfaces, but the Newton solver and the Jacobian would
  need a second kind of unknown; constant R keeps them as they are.
- *Radiosity nodes in the network* (one extra arithmetic node per surface,
  with surface and space resistances, Oppenheim's network). Equivalent, but
  adds n nodes and many links to every model; the matrix inverse is done
  once instead.
- *Require closed enclosures only.* An opening would have to be added by
  hand as a black surface with a made-up area; the owner chose the
  automatic space link (2026-12-15).
- *Keep `grey_body_R`.* Still right for two surfaces; in the empty 3U box it
  is 10–12 % high (D-020).

**Rationale.** One linear solve per enclosure gives the exact grey-diffuse
exchange, and the result is in the form the rest of the code already uses
and checks. V-16 compares it with the two-surface closed form, with
Incropera's three-surface network with a reradiating surface, and with the
radiosity equations solved directly at given temperatures for a box with
one end open to space; all agree to 10⁻¹⁵ (relative). The empty-box values
quoted in D-020 (91.5, 74.3 and 20.6 cm²) are reproduced and tested.

**Amendment to D-024 (2026-12-15, owner's review).** Two faults of
`add_enclosure`, both reproduced and fixed. (1) A closed box whose rows of F
sum to 1 − 10⁻¹⁶ by rounding was treated as open and asked for `space=`
(5 of 7 boxes tried, the cube included); a row now counts as open only when
it is short of one by more than `ROW_SUM_TOL`. (2) Surfaces on the same
node: the docstring allowed it only for surfaces that do not see each other,
but grey surfaces exchange through reflections even then (R > 0), and the
link would join a node to itself. Such pairs are now left out, which is
exact because they share one temperature, and all surfaces on the same two
nodes are summed into one link. Tests: five closed boxes, two plates on one
node against the full radiosity solution. The owner, reading the fix, found that
the open-part link used an unsorted key, so a surface on the space node gave
two links between the same nodes when the names sorted the other way; the
key is now sorted on both paths, with a test for both name orders.

---

## D-025 Monte Carlo view factors on one-sided rectangles — accepted

Date: 2026-12-15.

**Decision.** `monte_carlo_view_factors(surfaces, n_rays, seed)` estimates
F_ij for any set of flat parallelograms (`Rectangle`: origin and two edge
vectors) by ray tracing. From each surface, `n_rays` rays start at uniformly
sampled points and leave in cosine-weighted directions (θ = arcsin √ξ₁,
φ = 2πξ₂, the Lambertian distribution); F_ij is the fraction whose nearest
hit is surface j. Surfaces are one-sided (owner, 2026-12-15): they emit
from and stop rays on the side of the normal u × v only and are transparent
from behind, so a thin plate is two rectangles back to back, each its own
surface. Surfaces in the way shadow each other; rays that hit nothing go to
space. The estimate of each element is binomial, with standard error
√(F(1 − F)/N); the same seed and chunk size give the same result. Pure NumPy, vectorised
over rays and processed in chunks; no new dependency.

Raw estimates generally violate A_i F_ij = A_j F_ji. The strict check in
`radiosity_R` remains in place. Use the optional correction in D-028
before computing radiative exchange factors.

**Alternatives.**

- *Two-sided opaque surfaces.* A hit from either side would count for the
  same surface, so the two faces of a plate could not be told apart.
- *Hemicube or other deterministic projection methods.* Faster for large
  mesh models, but with discretisation errors that are harder to bound than
  a binomial standard error.
- *Compiled ray tracing (C, numba) or a GPU library.* Not needed at the size
  of a CubeSat model: 0.2–0.4 s per million rays on the two machines checked
  (`experiments/mc_view_factors.py`); it would add a dependency.
- *Importance or stratified sampling.* Lower variance for the same N, but
  the plain estimator's error is known in closed form; kept simple.

**Rationale.** Ray tracing handles any arrangement of flat surfaces,
including shadowing by the card stack inside the CubeSat, which the closed
forms of D-023 cannot. V-17 compares it with those closed forms element by
element (within 2.8 standard errors at 200 000 rays per surface), and the
convergence study shows the RMS error at 0.88–1.11 times the binomial
prediction with a slope of −0.508 against N.

---

## D-026 Nodal convergence as a validation case (V-18) — accepted

Date: 2026-12-17.

**Context.** The cases V-01 to V-17 check each physical feature and the
time step (V-04b), but none checks the node breakdown itself: how the result
changes when a part is split into more nodes. In a lumped model this is
usually the largest modelling error; the example CubeSat uses one node per
face, and theory note 1 advises "more nodes" without a number.

**Decision.** V-18 splits a part into N equal cells with one node at the
centre of each (cell-centred nodes, as the CubeSat's nodes sit at the face
centres): capacitance ρcAΔx per node, kA/Δx between neighbours, kA/(Δx/2)
from the end node to a boundary at a fixed temperature. Two analytic cases
(owner, 2026-12-17):

- V-18a, steady: a straight fin with an adiabatic tip and a linear exchange
  hP with T_inf along it, m L = 1 (Incropera 3.6.2);
- V-18b, transient: a slab insulated on one face, the other set to T_w at
  t = 0, compared at Fo = 0.2 (Incropera 5.5, Bi → ∞).

The measure is the largest nodal error against the exact solution at the
node positions, and the criterion the observed order p = log2(e_N / e_2N)
within 2 ± 0.1. V-18b uses N = 4, 8, 16 and dt = 1 ms (L²/α = 100 s), which
keeps the backward-Euler error near 1 % of the spatial error at N = 16
(checked against a run at 2 dt). V-18a uses N = 8, 16, 32 (owner): its worst
node, next to the base, gives p = 1.89 from N = 4 to 8 and approaches 2 from
below, while the base heat rate already gives 1.99 there.

**Alternatives.**

- *Vertex-centred nodes* (nodes on the boundaries, half capacitance at the
  ends): also second order in a quick check, but not how the CubeSat is
  built.
- *N = 4, 8, 16 for the fin with the RMS nodal error or the base heat rate as
  the measure:* these pass from N = 4, but choosing the measure after seeing
  the worst one fail would hide the slow boundary node; the strict measure is
  kept and the range moved instead.
- *A log–log plot of error against N:* not needed for the check; the row
  gives the orders and the one-node errors (owner).
- *Only the finite-element reference R-02 (D-012):* a two- or
  three-dimensional reference is still useful, but a one-dimensional
  analytic case isolates the nodal error with nothing else in it.

**Rationale.** The case shows the error falling as 1/N² and gives its size
where it matters for practice: one node for the whole fin draws 12.5 % less
heat from the base than the exact fin, and two nodes in the slab are 4.3 %
of the temperature step off at Fo = 0.2. It also shows where a nodal model
is least accurate: the node next to a fixed-temperature boundary. The node
count of the CubeSat itself is checked in its own study (face split into
2 × 2 and 4 × 4 nodes) when its interior radiation is added.

**Amendment (2026-12-17, independent review).** The sentence above on the
least accurate node generalises V-18a. In V-18b the worst node is inside the
slab and the node next to the fixed-temperature wall has the smallest error
(`tests/test_analytic_transient.py`). Where the worst node sits depends on the
case; second order was observed in these regular one-dimensional cases only,
and the CubeSat's node count still needs its own study.

---

## D-027 Library fixes after an independent review — accepted

Date: 2026-12-17.

**Context.** An independent review of 9a405ef reproduced every validation
case and found library faults that no test covered. Each one was reproduced
here before fixing, and each now has a test that fails on 9a405ef.

**Decisions.**

- *Perfect reflectors in the radiosity network (D-024).* R_ij = A_i ε_i B_ij,
  so a surface with ε = 0 has no exchange of its own: its row, column and
  R_space are set to exactly zero after the solve. Before, rounding left
  ~1e-16 m², which `add_enclosure` turned into links; a loaded node joined
  to the network only through them solved to an unphysical temperature
  instead of an error. Small positive ε are kept. A group of
  reflectors that see only each other (no view to an absorbing surface or
  to space) makes the radiosity equations singular: it is rejected with an
  error naming the surfaces (owner, 2026-12-17). *Alternative:* the
  reformulation R_ij = A_i ε_i (F B)_ij with B = (I − diag(1 − ε) F)⁻¹ diag(ε),
  which avoids the subtraction; more change for the same result here.
- *`add_enclosure` is atomic:* all node names, including `space`, are checked
  before the first link is added, so a failed call leaves the model as it was.
- *Monte Carlo view factors (D-025) in the scene's own frame:* the origins are
  shifted by their mean before tracing. The hit threshold t_min = 1e-9 × size
  took its size from the absolute coordinates, so a scene 6.8e6 m from the
  origin (an Earth-centred frame) lost every hit closer than 6.8 mm. Scenes
  near the origin give the same numbers as before (V-17 unchanged).
- *`LoadTable` (D-013)* copies its times and loads and makes its arrays
  read-only: its integrals are computed once, so a later change made through
  the caller's array or the table's own one gave a wrong mean silently.
- *`grey_body_R` (D-020)* rejects A_a F_ab > A_b (F_ba > 1, an impossible
  geometry); *`Surface.add_to`* adds no link for ε = 0 and returns None.
- *Solar incidence kinks (D-015).* For a normal fixed in the local frame,
  n·s = A cos ωt + B sin ωt + C exactly, so the crossings are found in
  closed form (they agree with the former bisection to rounding). A sign test
  on the grid missed two crossings inside one step: a surface that only just
  sees the Sun lost its short lit part (0 J instead of 0.234 J per orbit at
  30 s steps). The first fix added seven samples only when both roots lay
  inside one grid step. The follow-up below covers other phases.
- *Solvers.* `solve_steady` returns the fixed temperatures of a model of
  boundary nodes only, as `solve_transient` does. Both solvers raise an
  error when the converged, unlimited Newton step leaves a diffusion node
  below 0 K (e.g. a node at 0 K that loses heat): there is no physical state,
  and setting it to 0 K would break the energy balance. The `tol` docstring
  of `solve_steady` no longer claims quadratic convergence at a multiple
  root (a node radiating to a 0 K sink with no load converges linearly).

**Rationale.** All of these were silent: a wrong number without an error.
The fixes either make the number right or turn it into a clear error, and
none changes a validated result (VALIDATION.md is unchanged byte for byte).

**Follow-up to D-027 (2026-12-17).**

- For each interval of positive incidence, form both roots before clipping
  to the requested time window. If the interval spans fewer than 32 regular
  steps, divide it into 32 equal parts and merge these samples with the
  grid. A grazing pulse is nearly parabolic, so its relative trapezoid error
  is about 1/32². The analytic regression checks multiple phases, including
  a pulse split across the orbit boundary and a root near a grid point.
- `LoadTable` exposes times, values and names as read-only properties.
  The arrays use immutable backing buffers. Create a new table to replace
  samples so that the cached integral always matches the data.
- Check closed reflector groups before the all-reflector shortcut. An open
  all-reflector system still returns zero exchange when every group can
  reach space.

---

## D-028 Closure and reciprocity of Monte Carlo view factors

Date: 2026-12-19.

**Interface.** Keep the D-025 raw trace as the default. Pass the keyword
`enforce="closed"` to require a sealed cavity, or `enforce="open"` to
allow escape. Both modes return the same square array used by
`radiosity_R` and `add_enclosure`. The latter needs a space node when
a row has a deficit. No new dependency is required.

**Geometry first.** A thin opaque baffle needs both sides. For each
ray with a front hit, compare its distance with the closest back hit.
A strictly closer back hit would block the reverse segment. Reject the
scene before fitting, with the indices of the source and destination.
Coincident opposite faces agree within the tracing distance tolerance
and are allowed. A sealed enclosure rejects even one escaping ray. The
checks cover sampled paths only. Missing a small opening or obstruction
remains possible, particularly with few rays.

**Projection.** The starting point is B. Frangi, [Novel Numerical Methods
for Accurate Space Thermal Analysis](https://arxiv.org/abs/2511.04277)
(2025), §3.5.5 and Appendix A. Work with exchange areas in m². For
each unordered pair use one shared variable xᵢⱼ = xⱼᵢ. Let Hᵢⱼ be
Aᵢ times the raw fraction and hᵢ be Aᵢ times the measured escape
fraction. Introduce a corrected escape area sᵢ per observed opening.
Minimise the squared displacement from the full directed trace.

```math
\min_{x,s\ge0}\quad
\sum_{i<j} [(x_{ij}-H_{ij})^2 + (x_{ij}-H_{ji})^2]
  + \sum_i (s_i-h_i)^2,
\qquad \sum_{j\ne i} x_{ij}+s_i=A_i.
```

Return Fᵢⱼ = xᵢⱼ / Aᵢ with Fᵢᵢ = 0 for flat surfaces. This makes
Aᵢ Fᵢⱼ = Aⱼ Fⱼᵢ by construction. The implicit space column is
sᵢ / Aᵢ = 1 − Σⱼ Fᵢⱼ up to rounding. In particular, scaling each
row of a symmetrised matrix independently could break reciprocity.

- A hit in either direction keeps the pair in the fit. Two zero counts
  freeze the pair at zero. An escape count of zero freezes sᵢ at zero.
  This adapts the zero-preserving idea in Appendix A to unordered pairs.
  Treat the observed pattern as an approximation. Increase the ray count
  to resolve weak links before using them in a thermal model.
- Rescale all areas by the same maximum. In the least-squares coordinates
  √2 xᵢⱼ and sᵢ, each pair has target (Hᵢⱼ + Hⱼᵢ)/√2. Solve the balance
  equations for the minimum-norm correction with `numpy.linalg.lstsq`.
  This works with redundant balances, for example two equal closed plates.
- If a bound is violated, solve the full non-negative quadratic problem
  with SciPy SLSQP, an analytic gradient and independent equality rows.
  This allows a previously negative coefficient to re-enter the fit.
  Reject infeasible or failed fits and verify all original balances to
  1e-11 relative to each surface area, including any redundant rows.
  The dense formulation targets small spacecraft networks. Large meshes
  would benefit from sparse storage and a dedicated quadratic solver.

**Evidence.** V-19 checks two open pairs, a sealed 3U box and the same box
without its +z end against the V-15 closed forms. With 200,000 rays per
face and seed 2026 the worst absolute error, including the space column,
was 0.002081 raw and 0.001969 corrected. Independent small tests check
active non-negativity bounds, one-direction sampling zeros, scale
invariance, an infeasible pattern, a baffle and both radiosity paths.

Run `python experiments/enforce_view_factors.py` for the table below.
Each cell gives raw → fitted RMS error over 20 seeds (0 through 19) and
20,000 rays per face. Direct views exclude the diagonal. Each pair of
runs uses identical rays.

| Geometry | Direct views | Escape | Seeds with smaller direct RMS |
|---|---:|---:|---:|
| Parallel squares | 0.003507 → 0.002671 | 0.003507 → 0.002671 | 20/20 |
| Perpendicular rectangles | 0.003545 → 0.002388 | 0.003545 → 0.002388 | 20/20 |
| Closed 3U box | 0.002996 → 0.002457 | sealed | 18/20 |
| Open 3U box | 0.003210 → 0.002115 | 0.001675 → 0.002281 | 20/20 |

The fitting objective measures the change in exchange area. It gives no
guarantee that each individual view or the escape fraction becomes more
accurate. For a small aperture, compare the effective black escape area
Σᵢ Aᵢ Fᵢ,space with the known opening area and repeat with more rays.
The raw binomial standard error applies before the fit. Use repeated
seeds to measure scatter after the constraints couple the estimates.

---

## D-029 Input units, cooling limits and distant geometries

**Orbit input.** Require a finite altitude of at least 100 000 m. This
deliberate domain restriction catches common kilometre inputs. Temperature
inputs are absolute kelvin. A positive Celsius value is indistinguishable
from a valid kelvin value.

**Newton diagnostics.** A positive root can require many limited steps.
After a failure, test whether the same node followed the lower limit for
the last four iterations. Set those nodes to zero in a trial state and
evaluate the power balance, including storage and table loads in a
transient step. A deficit suggests checking the loads. In coupled models
the other temperatures can change, so this is a diagnostic. Accept a trial
at zero only if every free-node residual vanishes exactly. The same check
applies to a negative final correction. Ordinary failures keep their
iteration and time-step guidance.

**Cooling bound.** For a node connected only to fixed boundaries, let P
be its constant load plus its largest table entry (zero without a table)
and all incoming conductive and radiative terms evaluated at 0 K. Let G
be its total conductance. Omitting outgoing radiation gives the upper
bound C dT/dt ≤ P − G T. If P < 0, even this warmer solution reaches 0 K at
(C/G) log1p(G T₀ / |P|), or C T₀ / |P| when G = 0. Reject longer runs
with a relative roundoff allowance of 1e-12. For constant loading and
conduction alone the bound is exact. A varying load can cause an earlier
crossing and recovery. No general event detection is implied.

**Geometry.** Prefer local body coordinates. In closed mode, if the
largest absolute input origin component exceeds 16 times the local
scene scale, align faces only where both endpoints of an edge match
within four floating-point spacings per axis (using at least the local
scale), capped at 1e-7 of the narrowest face width. Preserve the edge
vectors. Real gaps at this tolerance are ambiguous. Open and raw traces
keep their original geometry. A sampled escape still fails a closed trace.

---

## D-030 Sun-synchronous snapshots and a two-sided panel

Date: 2026-12-20.

**Inputs.** Keep `CircularOrbit(altitude, beta_deg, phase_deg)` unchanged.
Use `CircularOrbit.from_ltan` when the mean ascending-node time and the
season are known. Require both as keywords to avoid mixing hours and
angles. The season is the Sun's ecliptic longitude from the March equinox.
LTAN alone cannot determine eclipse duration.

**Approximation.** Use the mean Sun for node tracking. The direction used
for heating includes obliquity. The circular J2 node rate uses the package
Earth radius and gravitational parameter, J2 = 1.08262668e-3 and a tropical
year of 365.2422 days. Reject rates requiring an equatorial or impossible
plane. This refines the rounded J2 used in `experiments/orbit_notes.py`
and preserves its printed tables. See
[ISSFD 2015, equations 4 and 5](https://issfd.org/2015/files/downloads/papers/054_Joffre.pdf#page=10)
and [note 04](docs/notes/04-orbit-and-attitude.md).

**Verification.** The API rotates the Sun into the orbit plane and uses
atan2 for a well-conditioned angle near ±90°. V-21 uses the inertial dot
product and the J2 advance per revolution. V-22 checks both faces of one
isothermal panel. Their separate optical properties and normals determine
absorbed heat. Their emitted powers add at the common node temperature.
Use separate thermal nodes if there is appreciable through-thickness
temperature variation. The example uses fixed environmental parameters
to isolate geometry and restarts each season at the same temperature.

---

## D-031 Versioned YAML input for thermal networks

Date: 2026-12-20.

**Scope.** Read one explicit network into the existing Model. Version 1
supports diffusion nodes, prescribed boundaries, constant power, linear
conductors and radiative exchange areas. Node order is significant.
Each link entry represents one physical path. Surfaces, orbital cases,
time tables and solver options remain in Python. The file format and
package release have independent versions.

**Parsing.** PyYAML is optional (D-005). Compose a single document with
BaseLoader and inspect its nodes before building the network. Keep names
such as `on` and `off` literal. Parse numeric fields as finite decimals
with optional exponents. Reject ambiguous leading zeros, unknown and
duplicate keys, aliases, anchors and explicit tags. Include the group and
zero-based row index in model errors. Use the existing Model methods for
physical checks and node references. See [the field list](README.md#model-input-from-yaml)
and [the V-03 file](examples/three_node_mixed.yaml).

**Checks.** Compare all nodes and links with the Python model, the steady
state with the analytic solution and a transient with the Python result.
Test the missing dependency in a fresh interpreter. The dev extra includes
PyYAML and its type stubs, so the existing CI matrix exercises this path.

---

## D-032 Uncertainty and sensitivity

Date: 2026-12-20.

**Question.** How much do specified variations in the inputs move a
model output? Keep this separate from discretisation error, incomplete
physics and agreement with hardware.

**Inputs.** Start with independent symmetric continuous uniforms. Specify
a centre, absolute half-width a, unit and source. The standard uncertainty
is a/√3. Labels document units without converting them. Check the full
support against physical constraints. One input can drive multiple model
terms, e.g. a coating shared across faces. Use separate inputs only where
independence is defensible. An arbitrary covariance matrix and correlated
sampling are outside this API.

**Local propagation.** Apply the uncorrelated case of
[NIST TN 1297, Appendix A, Eq. A-3](https://www.nist.gov/pml/nist-technical-note-1297/nist-tn-1297-appendix-law-propagation-uncertainty).
Estimate c_i = ∂y/∂x_i by symmetric differences. The signed shift
e_i = c_i a_i/√3 uses output units. Rank by absolute shift and combine
as u = √Σ e_i². A derivative alone depends on the units. Rankings depend
on the selected widths. Check the effect of halving the difference step.
A switch between peaks or modes can make the local slope misleading,
even when both step sizes agree. These coefficients describe a local
linearisation and cannot identify interactions or global importance.

**Sampling.** Draw in sorted name order with NumPy PCG64 and a required
seed. A deterministic callback returns named scalars. A failed draw retains
its inputs and diagnostic. Review failures before interpreting the study.
The summary refuses any selection containing a failed draw. A nominal
or perturbation failure stops linear propagation. Use the sample standard
deviation (N−1) and empirical 5th, 50th and 95th percentiles with linear
interpolation. Prefixes use the same draws and are dependent. Inspect
shifts, extend N and repeat across seeds to meet a specified decision
tolerance. No fixed N certifies convergence. V-23 checks the two methods
against separate closed-form references.

**3U demonstration.** Use the two fixed orbital cases below at 400 km,
51.6° inclination and 1800 s environmental averaging. Hold the selected
environment fixed while changing thermal inputs. Use constant internal
dissipation, the example attitude, 360 time steps per orbit and the
existing 0.01 K periodic stopping criterion. Reject absolute last-orbit
relative energy residuals at or above 1e-8. Each case uses the same
sampled spacecraft at a given draw index.

| Input | Centre | Half-width | Application |
|---|---:|---:|---|
| Solar α | 0.86 | 0.02 | Four long panels, direct and reflected sunlight. Subtract 0.25 in the cold case only. |
| IR ε | 0.82 | 0.02 | Same panels, both Earth IR absorption and emission to space |
| G | 0.05 W/K | 0.01 W/K | Battery-to-stack joint |
| C | 250 J/K | 25 J/K | Battery heat capacity |

Centres come from examples/cubesat_3u_data.py. All widths are illustrative
choices to explore a small absolute change in coatings, a 20% contact
variation and a 10% capacity variation. The coating source supplies nominal
data only. Real coating properties may co-vary and the assumed independence
needs review before use on hardware.

**Reproduction.** Run the README command (seed 817, 256 paired draws,
zero failures). Temperatures in CSV and JSON are in K. The percentiles
below are across runs of the last orbit's battery extremum.

| Case and output | Nominal (K) | Linear u (K) | Sample std (K) | P05 / P50 / P95 (K) |
|---|---:|---:|---:|---|
| cold_olr, β = 0°, minimum | 255.062 | 1.125 | 1.154 | 253.194 / 255.044 / 256.824 |
| hot_olr, β = −70.218°, maximum | 317.964 | 1.256 | 1.274 | 315.745 / 317.869 / 319.912 |

From 128 to 256 samples the hot P95 moved by +0.203 K. Treat tails as
exploratory. With the nominal model, 360 → 720 steps changed these two
extrema by −0.0072 and +0.0014 K. Changing the fixed interior ray seed
from 2026 to 2027 at 200,000 rays per surface changed both by less than
0.001 K. These are individual checks, not bounds on numerical error.
Reducing the central difference step from 10% to 5% of each half-width
changed the signed shifts for these two outputs by under 0.0004 K.
The study covers two cases only. The mission envelope, other operating
modes, component limits and model discrepancy require separate evidence.

**Amendment (2026-12-22): electricity balance.** The cells now deliver the
2.3 W used inside in both cases (D-020), so the solar α loses 0.106 in the
cold and 0.039 in the hot case instead of 0.25 and 0. Same command, seed 817,
256 paired draws, zero failures:

| Case and output | Nominal (K) | Linear u (K) | Sample std (K) | P05 / P50 / P95 (K) |
|---|---:|---:|---:|---|
| cold_olr, β = 0°, minimum | 261.116 | 1.152 | 1.181 | 259.214 / 261.109 / 262.924 |
| hot_olr, β = −70.218°, maximum | 315.364 | 1.260 | 1.279 | 313.151 / 315.265 / 317.319 |

From 128 to 256 samples the P95 values moved by +0.200 K (cold) and +0.207 K
(hot). 360 → 720 steps changed the two nominal extrema by −0.0091 and
+0.0013 K, the other ray seed by less than 0.001 K. The spread hardly
changes; the centres move by +6.1 and −2.6 K, more than twice the standard
uncertainty. The study could not show this, because the balance was not one
of its inputs.

**Later change.** The demonstration now runs three other orbits with 13 inputs
and published ranges (D-042). The method above is unchanged.

---

## D-033 Transient plate reference

Date: 2026-12-20.

**Purpose.** Check the public nodal model, load table and transient solver
against a separately implemented finite-element solution. Use a two-dimensional
temperature field with local heat input, a nonuniform edge flux and nonlinear
radiation. D-012 permits an open-source FEM tool. We chose the Python package
[scikit-fem](https://scikit-fem.readthedocs.io/en/latest/gettingstarted.html)
for reproducible assembly on the project's supported platforms. The
[heat equation example](https://scikit-fem.readthedocs.io/en/latest/listofexamples.html#example-19-heat-equation)
illustrates the time integration pattern. The nonlinear radiation and contact
treatment here are specific to this benchmark.

**Shared physical specification.** All parameters are illustrative. A
120 × 80 × 2 mm plate has constant k = 120 W/(m K), density 2700 kg/m³,
specific heat 900 J/(kg K) and total heat capacity 46.656 J/K. Initially
the entire plate is at 280 K. One broad face radiates to a large black
enclosure at 280 K with ε = 0.8 and view factor 1. Treat the heat source
as a distributed input that leaves this radiating area unchanged. The back
and three edges are insulated. No convection or through-thickness gradient.
The x = 0 edge has a uniform contact to a 280 K mount with total G = 0.25 W/K.
For thickness d, edge length W and bath temperature B the area equation is

    ρ c_p d ∂T/∂t = k d ∇²T + q″ − ε σ (T⁴ − B⁴)
    −k d ∂T/∂n = (G/W)(T − B)    at x = 0, outward normal n.

With origin at lower left, the rectangle x = 60–100 mm, y = 20–40 mm
receives 7500 W/m² from t = 0 until 60 s (360 J), then zero until 180 s.
Report area means in K at 1 Hz including the initial and final states.
The rectangles coincide with element and cell edges on every grid.

| CSV column | x range (mm) | y range (mm) |
|---|---:|---:|
| mount_K | 0–20 | 20–40 |
| heater_K | 60–80 | 20–40 |
| upper_K | 60–80 | 60–80 |
| far_K | 100–120 | 0–20 |

**Separate implementations.** Both scripts read `experiments/r02_case.py`
for parameters, rectangles and result checks. No computed loads, matrices
or stepping code pass between them. The FEM path imports no thermal-network
modules. Both use Python, NumPy and SciPy. This is cross-verification by
the same project, with shared assumptions and potential common errors.

- FEM uses linear triangles, a consistent mass matrix and a boundary mass
  integral scaled by G/W. Integrate the nonlinear emission term against
  the test functions with degree-five quadrature. Solve in temperature
  rise over B, using absolute K inside the fourth power. Use the trapezoidal
  rule for losses and conduction, with a constant heat source inside each
  step. Iterate radiation to a change below 1e-10 W in the vector 1-norm.
  Integrate the linear temperature field over each patch and divide by area.
- The network has square cells of side h and capacity ρ c_p d h². A link
  to the next centre has conductance k d. Use the series resistance
  W/(G h) + 1/(2 k d) from the first cell centre to the mount. Radiation
  uses exchange area ε h² per cell. Backward Euler takes step-averaged
  loads including the switch. Average all equal-area cells in each patch.

**Criteria and results.** Use 0.15 K maximum absolute difference across
the 724 patch-time pairs as a regression budget for this model. Require
each final FEM refinement change below or equal to 0.03 K (one fifth of
the budget) and diminishing changes. These are engineering choices for
this benchmark. They do not give a rigorous error bound or flight margin.
The initial 48 × 32 FEM grid failed the mesh-change check (0.04886 K).
Double both counts to 96 × 64 rectangles, 12,288 triangles, 6,305 vertices.

| Study | Successive grids or time steps | First change (K) | Last change (K) |
|---|---|---:|---:|
| FEM mesh, 0.25 s | 24 × 16, 48 × 32, 96 × 64 rectangles | 0.04886 | 0.01250 |
| FEM time, finest mesh | 1, 0.5, 0.25 s | 0.03653 | 0.00183 |
| Nodal mesh, 0.25 s | 6 × 4, 12 × 8, 24 × 16 cells | 1.17465 | 0.31303 |
| Nodal time, 24 × 16 | 1, 0.5, 0.25 s | 0.06420 | 0.03539 |

The change is the largest absolute difference at identical times and patches.
The 384-cell comparison gives 0.10767 K maximum and 0.03073 K RMS. Because
the nodal mesh change remained large, also check 36 × 24 cells at 0.25 s.
The 384-to-864 cell change is 0.05952 K and the 864-cell maximum difference
from FEM is 0.06265 K. Keep 384 cells for the routine check.

For each solver check the cumulative energy imbalance at every integration
step against 1e-7 of the pulse energy. Use each method's own time quadrature.
At 180 s the rise in stored energy, heat to the mount and heat to the
enclosure are respectively 206.592, 117.352 and 36.057 J (FEM), versus
206.586, 117.348 and 36.067 J (network), rounded independently.
Both also have an isolated uniformly heated test with an exact solution.

**Reproduction and scope.** The stored CSV uses scikit-fem 12.0.2,
Python 3.12, NumPy 2.3.5 and SciPy 1.17.0, rounded to nine decimal places.
Run the README commands to compare or regenerate in memory. Regeneration
must match within 1e-7 K. To inspect an independent file, run
`python experiments/r02_fem.py --out new.csv`. The table updater never
regenerates the reference. For S-01 retain the noiseless baseline, distinguish
discretisation bias from sensor noise and reserve a separate excitation
for prediction. A patch average does not model a specific sensor, and this
plate comparison does not establish accuracy on an orbiting spacecraft.

**Amendment (2026-12-26): closer regression limits.** With twice the resistance
of the half-cell at the mount the largest difference is 0.1110 K instead of
0.1077 K, so the 0.15 K budget did not notice it. The budget stays, and the test
now also limits each patch and both losses:

| Quantity | Value | Limit |
|---|---:|---:|
| mount, largest difference | 0.0130 K | 0.02 K |
| heater, largest difference | 0.1077 K | 0.12 K |
| upper, largest difference | 0.0185 K | 0.03 K |
| far, largest difference | 0.0325 K | 0.05 K |
| heat to the mount | 117.348 J | ± 0.5 J |
| heat to the enclosure | 36.067 J | ± 0.3 J |

These are regression limits. They sit close to the present values to reveal a
change of the model and claim nothing about its accuracy.

---

## D-034 Synthetic plate observations

Date: 2026-12-20.

**Purpose.** Start S-01 with an ingestion and simulation benchmark. Keep
the D-033 FEM calibration history unchanged. Use the same input properties
and geometry for a separate prediction profile. Neither is hardware data.
Generate observations in one script and audit the calibration residual
in another. Parameter estimation and the prediction test are separate (D-035).

**Excitation.** The plate begins at 280 K in both runs. Mount and shroud
remain at 280 K. Intervals are left closed and right open. Both solvers
use the full pulse up to each transition, then the new value. The nodal
load table duplicates switch times. The FEM code selects the power inside
each step. The energy check normalises by the actual scheduled input.

| File | Heater history, zero elsewhere | Input |
|---|---|---:|
| calibration.csv | 6 W on [0, 60) s | 360 J |
| holdout.csv | 8 W on [15, 45) s, 4 W on [90, 135) s | 420 J |

Each run covers 0 to 180 s at 1 Hz with four rectangular area averages per
time. Use the D-033 sensor bounds without point interpolation. The new
noiseless CSV is the output of `r02_fem.fem(power_W=s01_data.power("holdout"))`,
using the same 96 × 64 mesh of split rectangles and 0.25 s steps.
`s01_data.py --verify-fem` recomputes both histories within 1e-7 K of the
frozen files. It also checks the held-out FEM profile at 48 × 32 with
unchanged dt and at 0.5 s with the fine mesh, each against a 0.03 K budget.

**Sensor model.** Assume independent additive Gaussian noise with standard
deviation 0.05 K. Use NumPy PCG64 seeded by SeedSequence([seed, stream]),
stream 0 for calibration and 1 for prediction. Draw the full array in
time-major order, channels mount, heater, upper, far. Add fixed offsets of
+0.08, −0.06, +0.04 and −0.03 K respectively. These illustrative choices
are independent of any instrument specification. Preserve raw readings to
nine decimals. Remove the known offset exactly once for analysis.

Artificial quality events occur after drawing noise. Blank the upper
sensor at 72–74 s (calibration) or 49–51 s (prediction). Add 1.5 K to
the far reading at 40 or 112 s respectively and flag it suspect. No
interpolation, inferred quality, sensor lag or correlated drift is assumed.

**Version 1 CSV contract.** UTF-8, optional BOM, comma separator, exact header.

```text
source,run_id,role,time_s,sensor,x0_m,x1_m,y0_m,y1_m,temperature_K,quality,heater_W,mount_K,shroud_K
```

- Require a single run ID, source (synthetic or measured) and role
  (calibration or holdout). The caller must specify the expected source
  and role. A label cannot establish provenance on its own.
- Group rows by increasing elapsed seconds. Each timestamp contains
  each sensor once. Channel order may vary. Every channel keeps the
  same rectangular bounds in metres. Only missing rows have a blank
  temperature. Good and suspect rows retain positive absolute kelvin.
- Require the same nonnegative heater watts and positive boundary
  temperatures for every row in a frame. Hold power until the next
  timestamp. The final row contributes no energy. The generic reader
  permits irregular sampling and cannot detect a missing complete frame
  without an expected schedule. The S-01 loader also checks all 181
  timestamps, patches, powers, run identity and boundary values.
- The raw record is immutable. Selecting good records keeps original
  timestamps. A suspect flag excludes a value even if physically plausible.

**Audit and separation.** The synthetic truth is G = 0.25 W/K and ε = 0.80.
Start the nodal model at 0.20 W/K and 0.70. These deliberate discrepancies
are distinct from the known sensor offsets. The baseline uses 384 cells
and 0.25 s steps on the calibration case. For each usable reading define
y as the corrected observation, F as clean FEM, N* as nodal at truth and
N0 as nodal at the initial guess. Verify the signed identity

    y − N0 = (y − F) + (F − N*) + (N* − N0).

The component RMS values describe this dataset. They are not independent
uncertainty bounds. Use the audit folder only to evaluate synthetic
recovery. Select parameters, bounds, weights and stopping rules without
the withheld temperatures or the audit results. Freeze the fit before
predicting the withheld profile. Do not equate agreement with sampled
FEM temperatures to experimental validation.

## D-035 Bounded thermal correlation

2026-12-20 · S-01, following D-033 and D-034

**Question.** Can a nodal model recover two deliberately perturbed inputs
from noisy synthetic FEM histories and predict a different heating schedule?
Keep the R-02 geometry, boundary conditions, initial temperature, sensor
areas and other properties fixed. Estimate the total contact conductance
G in W/K and dimensionless emissivity ε. The synthetic generator is known
by design. Keep its audit files outside the optimisation.

**Procedure.** Follow the [README](README.md#fit-a-thermal-model-and-predict-a-second-run)
at seed 901. Select only good rows and match the original times and patch
names exactly. Subtract each known offset once. For each calibration row
use r = (corrected temperature − predicted temperature) / 0.05 K.
Minimise half the sum of squared r using the trust-region reflective
method in [SciPy least_squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html).
Use two-point differences with relative step 1e-4, parameter scales equal
to the bound widths, and max_nfev = 60. Count forward calls separately,
including differences and a repeat of the final prediction. Fail on
invalid model output or unsuccessful termination.

| Parameter | Lower | Start | Upper |
|---|---:|---:|---:|
| G (W/K) | 0.05 | 0.20 | 0.60 |
| ε | 0.10 | 0.70 | 1.00 |

These are study choices. Set bounds for the actual interface and surface
when applying this API elsewhere. Use the same 384 cells and 0.25 s
time step for both profiles. Calibrate at 6 W for the first 60 s,
then coast to 180 s. Save the estimates and input file hashes. For the
second run compute both predictions before reading the observations.
Apply 8 W on [15, 45) s, 4 W on [90, 135) s and zero elsewhere.
Check that the fit refers to the same calibration and settings. Open
the audit inputs after scoring. Never retune on this second run.

**Checks selected before scoring.** Require the pooled RMS for each
profile to decrease and fall below 0.10 K. Require each parameter within
10% of its synthetic input. Separately test the inverse implementation
on noiseless predictions of the same 24-cell model with a relative
limit of 1e-5. These are engineering checks for S-01 only.

**Local diagnostics.** Multiply each column of the normalised residual
Jacobian by the corresponding parameter range. Count singular values
above 1e-8 times the largest. Flag rank loss, condition above 30, weakest
singular value below 1 or absolute pairwise parameter correlation at
least 0.95 when available. Withhold local standard deviations and
correlations at rank loss or an active bound (including distances
within 1e-6 of the span). Otherwise form the covariance factor
diag(spans) V diag(1/s) from the scaled SVD. Its row norms give linearised
standard deviations for independent noise of known variance. Normalised
row dot products give parameter correlations.

At the solution both directions are resolved locally (singular values
931.76 and 130.66, condition 7.13), with no active bounds. Correlation
−0.796 shows partial compensation. Starting again at 0.45 W/K and 0.40
on calibration alone gave the same estimates to eight decimal places.
These checks do not prove global uniqueness. To reproduce the second
start, copy the calibration CSV and settings into another folder, edit
only the two starting_model entries and run fit with a fresh output path.

**Limits.** The noise-only scales (0.000994 W/K and 0.00676) omit model
discrepancy. Heater residuals have a negative mean near −0.032 K and
one-second correlations of 0.50 and 0.58. Pair only successive readings
exactly one second apart within each region. After scoring, refine just
the calibration grid to 864 cells without further fitting to diagnose
spatial error. See [S-01](VALIDATION.md#s-01-fit-and-prediction) for
results. A new prediction test is needed if these findings influence
future tuning. No flight or TVAC measurements were used.

Recreate the figure with the plot extra after prediction.

```bash
python experiments/s01_plot.py experiments/s01/raw/fit01 --out docs/images/s01_fit.png
```

**Amendment, 2026-12-22. Mesh error moves into the parameters.** Fit the
frozen FEM calibration history itself, without noise, offsets or missing
rows. The inputs are known, so what remains is the bias of the nodal mesh.
σ is the noise-only standard deviation of the same fit at 0.05 K.

| Cells | RMS at the FEM inputs (K) | RMS after the fit (K) | G error | ε error |
|---:|---:|---:|---:|---:|
| 384 | 0.0307 | 0.0305 | −0.72% (−1.8 σ) | +1.51% (+1.8 σ) |
| 864 | 0.0144 | 0.0143 | −0.40% (−1.0 σ) | +0.63% (+0.7 σ) |

The fit hardly lowers the residual, yet it moves both parameters. A low
RMS therefore does not show that the parameters are right. Most of the
+1.95% emissivity error at seed 901 is this bias, not noise. The finer
mesh roughly halves it. The noise-only standard deviations above are not
a total uncertainty. Before quoting fitted values, repeat the fit on a
finer mesh and report the shift. Reproduce with
`python experiments/s01_bias.py --refine`.

## D-036 Enclosure example and release checks

2026-12-20 · v0.2.0

**Purpose.** Link notes 06 and 07 with a small problem whose equilibrium
and local sensitivities can be checked independently. The 3U example
has many coupled inputs. In a concentric enclosure it is possible to
trace each term in the heat balance by hand.

**Example.** Use two isothermal diffuse-grey spheres of area 0.02 and
0.08 m² with emissivities 0.80 and 0.60. Hold the outer shell at 280 K.
An idealised support conducts 0.10 W/K without blocking radiation. Apply
4 W at the heater. Its nominal 50 J/K capacitance has no effect on the
steady balance. Independent uniform half-widths are 0.20 W in power,
0.010 W/K in conductance and 0.04 in heater emissivity. All inputs are
teaching assumptions. Run `python examples/enclosure_uncertainty.py`.

**V-24.** Compare two calculations with the same Stefan–Boltzmann constant.

- Build the nodal model with `add_enclosure` and solve for equilibrium.
  Use central differences at 1% of each input half-width to estimate the
  signed effects and combined standard uncertainty.
- In `tests/enclosure_reference.py`, use the two-surface resistance formula
  and a bracketed scalar root between the shell temperature and the
  conduction-only limit. Differentiate this heat balance implicitly as
  in note 07. Calculate all three effects including their signs.

Apply a relative tolerance of 1e-6 to the temperature rise, signed
effects and combined standard uncertainty. This regression threshold
allows central-difference truncation error at the stated spacing.
Repeat at half the spacing in tests. Check exchange area and nominal
temperature separately. The seeded Monte Carlo distribution is an
illustration. V-23 has its own analytic variance and sampling test.

**Release checks.** Keep the four Python versions in the development
matrix. Add a separate installed-wheel job on Python 3.13 for the
optional finite-element reference, inverse problem and computed matrix.
A tolerance failure writes the offending row and returns a failing exit
status. The external ESATAN-TMS comparison and the full synthetic fit
remain separate studies. Neither requires bundling third-party data
with the wheel.

The historical 3U comparison uses deterministic view factors. Its two
replacement functions accept the same ray-seed keyword as the current
builder. A regression test constructs the actual networks through both
historical branches and checks that the current model is restored.

## D-037 Mission timeline and event handling

2026-12-21

**Shared data for profiles, heaters and requirements.** A run consists of
a model with initial temperatures and default powers, a MissionCase,
optional external loads covering one period and a maximum time step. A
case supplies the period, mode starts, eclipse intervals and repeat
count. Each span in MissionResult
identifies a zero-based cycle, mode, shadow flag and endpoint indices into
the time and temperature arrays. Store time in seconds and temperature
in kelvin. The end of one span and the start of the next share a sample.

For thermostatic heaters, keep heater command, sensor, electrical draw
and deposited heat separate. For requirements, associate a limit with an ID,
source, node, applicable modes and operating condition, plus lower and/or
upper bounds in kelvin. Assess margins, crossings and durations within the
applicable spans. Equality is allowed at an inclusive limit. Unresolved
crossings, missing evidence and unconverged runs cannot establish a pass.
These are interface requirements for later work. A mission run reports no
compliance status and assumes no thermostat.

**Power.** Each mode defines absolute internal dissipations on the named
nodes. The other nodes retain their model defaults. Returning to a mode
without an override restores the original value. The external LoadTable
remains additive. Eclipse intervals mark events and context only. Supply
shadow-dependent loads in the table or schedule a mode at the event.
An eclipse label alone cannot determine albedo, IR or equipment states.
Keep all-cycle internal energy by node in J. Electrical draw is optional
for the whole equipment set, in W. If any interval lacks it, total Wh
is unknown. There is no assumed conversion efficiency. Negative constant
sources supported by Model remain signed in the internal total.

**Time integration.** Split each cycle at mode starts, eclipse endpoints
and repeated timestamps in the external table. Within each span use the
smallest integer step count giving a uniform spacing at most dt, subject
to floating-point rounding. Use the existing backward Euler kernel with
cycle-local table times and exact interval averages (D-013). Carry the
diffusion state across every split. Reapply prescribed boundary values
on the new span before solving. The returned boundary history is
right-continuous at switches and uses the last active value at run end.
Use the active mode and defaults to recover the boundary on the preceding
span. If a cycle offset would collapse distinct samples, reject the run.

This preserves the existing fixed-grid API. Exact pulse energy alone
cannot recover a peak between output points. Explicit switch samples
resolve that timing, while temperatures still need step refinement.
Repeated cycles start from the previous end state. Repetition alone
does not establish periodicity.

**Checks.** In V-25 a 2 J/K board initially at its 280 K sink receives
8 W for 0.25 s through a scheduled load, with a 1 W/K support. Check both
switches, 2 J, the peak at switch-off and the entire history against the
piecewise exponential solution. A 1 s maximum step is deliberately longer
than the pulse. Halve the pulse step down to 1/32 s. The first-order
estimate of the peak bias at this spacing is about 0.0069 K from expanding
the backward Euler decay factor. Use 0.008 K as the regression tolerance.

The 3U example uses two startup orbits, beta zero, the mean environment
and illustrative power levels. Downlink exports 2 W for 120 s per orbit.
The 480 J difference between electrical input and internal heat across
both cycles is intentional. The constant-power example, material inputs
and negative battery margins of D-036's release baseline remain unchanged.

## D-038 Heat accounting and periodic state

Date: 2026-12-22.

**Question.** Where does the heat go in a mission run, and does the last
cycle represent repeated operation? Both answers come before heaters and
requirements: a duty cycle needs a closed energy balance, and an
unconverged run cannot establish a pass (D-037).

**Heat flows.** `heat_flows` evaluates every link at the end of each time
step and multiplies by the step length. This is the integral that backward
Euler itself uses. For node i over a cycle

```math
C_i\,(T_i^{\mathrm{end}} - T_i^{\mathrm{start}}) = E_{\mathrm{int}} + E_{\mathrm{ext}} + E_{\mathrm{cond}} + E_{\mathrm{rad}}
```

therefore holds to rounding at any step size. The energies still carry the
first-order time error of the temperatures, so a closed balance is a
consistency check and says nothing about the time step. Positive values
warm the node. Link values are positive from a to b. Boundaries report the
heat they absorb. At a boundary switch the sample shared by two spans
holds the new value, so the flows of the earlier span use its own mode.

The function recomputes the flows from the stored temperatures. An
imbalance above 1e-6 of the local energy scale plus a rounding allowance
raises an error. The scale sums the magnitudes of incident link transfers
per step, internal energy inputs per span, net external input and storage
change at that node. This keeps opposing heat paths from cancelling in the
tolerance and keeps a high-power node from masking a missing sensor load.
Cycle balances alone cannot verify the shape or identity of a load table.

**Periodic state.** `periodic_error` linearises the time steps of the last
cycle, forms their product M and solves (I − M) e = T(end) − T(start). The
result e is the distance of the cycle's start from the periodic state for
every node. The derivation is in
[note 03](docs/notes/03-transient.md). It is exact without radiation and
first order in e with it, so confirm a large value by running more cycles.
A group of nodes without a path to a boundary has no unique periodic state
and is rejected.

Reject a periodic temperature below 0 K at any sample. For purely
conductive networks the correction propagates exactly on the discrete
grid, so no physical periodic state exists. With radiation the same check
applies to the estimate, which cannot be used below 0 K: run more cycles
or check the loads. One radiative link anywhere must not switch the check
off, since every spacecraft model has one. The allowance is 1e-6 K, the
Newton tolerance, plus the rounding of the temperatures divided by the
smallest singular value of I − M.

Nodes resting at 0 K and uncoupled from all others get zero correction.
If that singular value is below 1e-10, some nodes change too little over a
cycle and the function raises an error. Otherwise rounding decides the
result: a node that loses 1e-14 of its error per cycle would report 0 K
instead of 20 K. A valid nonlinear estimate and the behaviour between
samples still need separate feasibility checks.

**Alternatives.**

- *Stop when the change per cycle is small.* This is the rule of the
  constant-power sweep (0.01 K). It understates the distance by the factor
  1 − r, where r is the fraction of an error kept over a cycle. In the 3U
  mission the battery changes by 0.043 K over the eighth orbit and is
  0.077 K from periodic. The 0.01 K rule therefore leaves about 0.02 K
  there, negligible next to the margins, and the sweep stays unchanged.
  With τ = 10 P it would leave 0.1 K (V-27).
- *Estimate r from successive changes.* Cheaper, but the ratio approaches
  the slowest mode from below and gives one number for all nodes.
- *Jump to T(start) + e and continue.* Fewer cycles for slow nodes. Not
  needed yet: the example converges in 16 orbits within seconds.

**Checks.** V-26 compares three link energies in a conductive loop with
the steady equations of the cycle means, which hold at any step. V-27
compares the distance of a slow node with the exact exponential. Unit
tests cover a boundary switch computed by hand, a radiating chain, missing
loads and the second-order error of the estimate with radiation.

**3U result.** `python examples/cubesat_mission.py` starts at 280 K. After
the two startup orbits the battery is still 9.6 K from its periodic state,
so the temperatures of those orbits describe startup only. Illustrative
inputs, no requirements assessment.

**Amendment (2026-12-22).** The cells of the mission example deliver its
average electrical draw, including the power sent to the ground (D-020). The
battery is then 11.9 K from its periodic state after the two startup orbits.
Over the eighth orbit it changes by 0.057 K and is 0.103 K away. The
conclusions stay.

## D-039 Thermostatic heaters

Date: 2026-12-22.

**Decision.** A `Heater` warms one node and follows one sensor node. Every
t_s seconds the controller reads the sensor. It switches on at or below
the lower limit, off at or above the upper limit and otherwise keeps its
command until the next reading:

```math
u_k = \begin{cases} 1 & T_s \le T_{\mathrm{on}} \\ 0 & T_s \ge T_{\mathrm{off}} \\ u_{k-1} & \text{otherwise} \end{cases}
```

The node receives the power P u_k. The heater is resistive, so its
electrical energy equals the heat in the node. Harness and regulator
losses are left out.

**Alternatives.**

- *Find the crossing inside a step and split it.* This describes a
  mechanical thermostat. It needs a root search in every step. A sampled
  controller is closer to flight software, and its switches lie on known
  times, so the time grid lands on them without a search. A mechanical
  thermostat is approached with a short sampling time.
- *Decide at the end of every time step.* Simplest, but the result would
  depend on the numerical step instead of a hardware property.
- *Spread the heat over several nodes, or an efficiency below one.* Not
  needed yet. Lost heat must go to another node, never disappear.

**Consequences.**

- Temperatures leave the band by up to the change over one sample. Choose
  the band wider than that change.
- Readings restart at the beginning of each cycle, so the last interval of
  a cycle can be shorter. A free-running clock would never fit the orbit.
- `internal_j` and `electrical_wh` keep their meaning and exclude heaters.
  Heater energy is reported separately, per run and per cycle.
- `fault="on"` and `fault="off"` model a stuck heater.

**A thermostat need not be periodic.** Its on-off rhythm depends on the
band and the power and does not have to fit the orbit. The switching times
then differ from orbit to orbit for ever. `periodic_error` therefore needs
two cycles with the same pattern and raises an error otherwise. Report the
average over many orbits: the band limits the change in stored heat, so
the error of the average falls as one over the number of orbits.

**Checks.** V-28 follows one node against exact exponentials with its own
switching decisions. V-28b compares the duty cycle with the limit of
continuous sensing. Unit tests cover a separate sensor, both faults, two
heaters on one node and readings that coincide with a mode switch.

**3U study.** `python examples/cubesat_heater.py`, constant internal power,
the two selected cases of D-032, 16 startup orbits and 32 averaged ones.
The heater is 1.5 W on the battery, 2 to 5 °C, read every 60 s. All inputs
are illustrative.

| Case | Heater | Battery (°C) | Coldest stack (°C) | Wh per orbit |
|---|---|---:|---:|---:|
| Cold, β = 0° | none | −18.09 to −15.00 | −31.01 | 0 |
| Cold, β = 0° | thermostat | 1.84 to 5.16 | −27.79 | 1.289 |
| Cold, β = 0° | stuck on | 17.70 to 20.77 | −25.18 | 2.314 |
| Hot, β = −70.218° | none or thermostat | 44.22 to 44.82 | 36.56 | 0 |
| Hot, β = −70.218° | stuck on | 77.65 to 78.25 | 40.00 | 2.314 |

- The heater brings the battery inside its 0 to 40 °C limits in the cold
  case. It does nothing for the hot case, which still fails by 4.8 K.
- The coldest stack temperature stays below its −20 °C limit in the cold case.
- 0.5 W is too little: always on, the battery still reaches −6.1 °C.
- From 1.0 to 3.0 W the average energy is 1.23 to 1.30 Wh per orbit. The
  temperature to hold sets the energy, not the size of the heater. With
  3 W a single orbit ranges from 1.18 to 1.40 Wh.
- A stuck heater is the most severe result. In the hot case it takes the
  battery to 78 °C, so a single thermostat is not enough protection.

Only two selected cases were run. The other β angles and environments
still need the full sweep before any claim about the envelope.

**Amendment (2026-12-22): the heater's electricity.** The cells deliver the
heater's power as well (D-020). Its average draw depends on the temperatures
and these on the draw, so the study repeats each run until the average
changes by 0.02 W or less. Same settings as above:

| Case | Heater | Battery (°C) | Coldest stack (°C) | Wh per orbit |
|---|---|---:|---:|---:|
| Cold, β = 0° | none | −12.04 to −8.33 | −26.41 | 0 |
| Cold, β = 0° | thermostat | 1.82 to 5.30 | −25.06 | 0.972 |
| Cold, β = 0° | stuck on | 20.74 to 24.13 | −22.90 | 2.314 |
| Hot, β = −70.218° | none or thermostat | 41.64 to 42.22 | 34.06 | 0 |
| Hot, β = −70.218° | stuck on | 73.48 to 74.03 | 35.96 | 2.314 |

- The heater needs 0.97 instead of 1.29 Wh per orbit, with a duty cycle of
  0.42. The battery passes in the cold case, the hot case fails by 2.2 K.
- 0.5 W is still too little (−1.1 °C). From 1.0 to 3.0 W the average is 0.94
  to 0.98 Wh.
- With 1.5 W single orbits range from 0.89 to 1.03 Wh. With 3.0 W the
  pattern now repeats every orbit: whether it does depends on the case.
- Stuck on in the hot case, the battery reaches 74 °C.

**Later change.** With battery radiation 1.5 W are too little and the example
uses 3.0 W. D-041 has the current numbers.

## D-040 Case list: attitude and power mode

Date: 2026-12-23.

**Question.** Which combinations of environment, β, attitude and power have to
be run before a margin of the 3U example means anything? The sweep of D-020
varies environment and β only. An outside review showed that attitude and
power move the battery by more than any input studied so far.

**Decision.** `examples/cubesat_cases.py` runs three power modes in four
attitudes. The network, the averaging rule, the β refinement and the
time-step check are those of D-020.

| Mode | Environments | Stack (W) | Battery (W) | Kept |
|---|---|---:|---:|---|
| hot operating | three hot | 4.12 | 0.13 | hottest value |
| cold operating | three cold | 2.12 | 0.13 | coldest value |
| survival | three cold | 0.58 | 0.01 | coldest value |

The powers are the heat loads of a 3U CubeSat in I. Foster, *Small Satellite
Thermal Modeling Guide*, Air Force Research Laboratory, July 2022 (DTIC
AD1170386), Table 4.5. The report lists the batteries inside its electrical
power system, so the battery node gets that row and the stack all others.

The attitudes are nadir pointing and three Sun-pointing ones: a long face, a
long edge or an end face to the Sun. The roll angle about the Sun line is
fixed, with +x (long face, long edge) or +y (end face) as close to the orbit
normal as possible.

**Enough power.** Each orbit is run with the cells delivering the load of the
mode (D-020). If they cannot,

```math
P > \eta\,\overline{Q}_{\mathrm{cells}},
```

the orbit cannot repeat: the battery drains, and the temperatures depend on
how long that lasts and on what is switched off. Such orbits are counted and
left out of the envelope. That is a missing result, not a pass.

**Alternatives.**

- *Keep the temperatures of orbits without enough power.* They would describe
  a state that cannot last and creates energy, the fault corrected in D-020.
- *Follow the battery charge in time.* The right way to assess a short
  excursion. It needs a battery model and a duration, neither of which the
  example has.
- *Tumbling after a loss of control.* Averages the loads over many directions.
  Spin is deferred (D-019). Fixed attitudes bound a slow tumble only roughly.
- *Both signs of β.* The network is symmetric, so −β swaps opposite faces and
  leaves stack and battery unchanged (tested). Only β ≥ 0 is run.

**Results.** `python examples/cubesat_cases.py`, 1434 orbits, estimated
time-step error 0.29 K. Most extreme battery temperature per attitude (°C):

| Attitude | hot operating | cold operating | survival |
|---|---:|---:|---:|
| nadir | 41.2 | −15.5 | −21.0 |
| long face to the Sun | 29.7 | −3.1 | −8.4 |
| long edge to the Sun | 49.1 | 11.6 | 6.6 |
| end face to the Sun | no usable orbit | no usable orbit | −53.2 |

Envelope over all usable orbits, with margins to the illustrative limits:

| Node | Hottest (°C) | Margin (K) | Set by | Coldest operating (°C) | Margin (K) | Coldest survival (°C) |
|---|---:|---:|---|---:|---:|---:|
| end faces | 46.1 | +38.9 | long edge | −33.2 | +6.8 | −61.0 |
| long faces | 62.3 | +22.7 | long edge | −42.7 | −2.7 | −66.4 |
| stack | 49.9 | +0.1 | long edge | −26.1 | −6.1 | −56.1 |
| battery | 49.1 | −9.1 | long edge | −15.5 | −15.5 | −53.2 |

- Nadir pointing sets the cold operating envelope, but not the hot one. The
  long edge to the Sun lights two long faces at once and makes the battery
  8 K hotter than nadir pointing.
- The worst survival case is the end face to the Sun. All long faces then turn
  away from the Sun and see only light reflected by the Earth. Here the
  battery is 32 K colder than with nadir pointing.
- In that attitude the cells deliver at most 2.56 W in the hot and 2.03 W in
  the cold environments. Neither operating load can be sustained. The cold
  one, 2.25 W, is missed by 10 % only in the 16 s environment of the end
  faces. In the 1800 s one of the battery the cells reach 1.44 W.
- 37 of 146 survival orbits in that attitude lack power as well, with 0.35 to
  0.57 W against 0.59 W. The coldest battery is on a usable orbit at
  |β| = 57°.
- The nadir values differ from D-020 mainly through the battery's own heat:
  0.13 instead of 0.30 W lowers it by 0.17 W / 0.05 W/K = 3.4 K.
- The stack's +0.1 K margin holds under time-step refinement (49.87 °C at
  P/1440) but is far smaller than the uncertainty of the inputs (D-032).

A separately written second-order solution of nine of these cases agrees
within 0.1 K at the battery.

**Later change.** The battery now also radiates to the stack (D-041). D-044
splits the stack into four units and adds the hot transmit mode, which was
missing here, and −β. D-046 brings published limits, two operating attitudes and
an orbit average for the power. It has the current tables.

**Limits.** No survival limits are given, so that mode has no margins. Only
one roll angle per Sun-pointing attitude, no tumbling, no heater and no
battery charge over time. The cells cover the long faces completely, which
overstates the power available.

## D-041 The battery also radiates to the stack

Date: 2026-12-23.

**Question.** The battery of the 3U example had one path to the rest of the
spacecraft, a 0.05 W/K mount. A pack between boards also exchanges heat by
radiation. Does leaving that out matter?

**Decision.** Add one radiative link between the battery and the stack. Two
parallel grey surfaces of area A with a small gap exchange

```math
q = \varepsilon_{\mathrm{eff}} A \, \sigma (T_b^4 - T_s^4), \qquad
\varepsilon_{\mathrm{eff}} = \frac{1}{1/\varepsilon_1 + 1/\varepsilon_2 - 1}
```

| Input | Value | Status |
|---|---:|---|
| Pack | 90 × 90 × 20 mm | illustrative |
| A, whole surface | 0.0234 m² | from the pack |
| ε_eff | 0.75 | illustrative, two surfaces of ε = 0.86 give 0.754 |

Near a temperature T the link acts like 4 σ ε_eff A T³ = 0.081 W/K at 0 °C,
more than the mount. The two together are 2.6 times the old connection.

**Assumptions.**

- The whole surface sees the stack. The four narrow sides, 31 % of the area,
  would partly see the panels instead.
- The pack is wider than the 80 mm block that stands for the stack in the
  interior geometry. It is only a surface here and does not enter the ray
  tracing.
- Pack and stack each have one temperature. The boards next to a warm
  battery would be warmer than the rest.

**Alternatives.**

- *Raise the mount conductance.* Gives the same number at one temperature, but
  would hide which part is contact and which is radiation.
- *Trace rays between the pack and separate boards.* Needs a board layout that
  the example does not have.
- *Leave it out as a margin.* It is a margin in one direction only, see below.

**Results.** All 3U studies are repeated. The averaging time of the battery
stays 1800 s, although its own time constant drops from 5000 s to 2013 s. The
slowest mode of the network drops from 6816 s to 4993 s.

*Sweep of D-020* (`python examples/cubesat_3u.py`, 710 runs, estimated
time-step error 0.15 K, °C). "Old" is the envelope of the 2026-12-22 amendment.

| Node | Min old | Min new | Max old | Max new | Margins cold / hot (K) |
|---|---:|---:|---:|---:|---:|
| +x | −32.4 | −32.4 | 37.1 | 37.0 | +7.6 / +48.0 |
| −x | −33.1 | −32.9 | 39.4 | 39.3 | +7.1 / +45.7 |
| ±y | −40.6 | −40.6 | 61.6 | 61.6 | −0.6 / +23.4 |
| +z | −42.6 | −42.6 | 44.8 | 45.0 | −2.6 / +40.0 |
| −z | −38.0 | −38.1 | 44.9 | 44.9 | +1.9 / +40.1 |
| stack | −26.0 | −25.6 | 41.1 | 40.9 | −5.6 / +9.1 |
| battery | −12.0 | −17.4 | 42.2 | 38.6 | −17.4 / +1.4 |

*Case list of D-040* (`python examples/cubesat_cases.py`, 1441 orbits,
estimated time-step error 0.30 K). Most extreme battery temperature (°C):

| Attitude | hot operating | cold operating | survival |
|---|---:|---:|---:|
| nadir | 39.9 | −18.9 | −23.2 |
| long face to the Sun | 28.2 | −6.9 | −10.8 |
| long edge to the Sun | 47.6 | 6.5 | 3.0 |
| end face to the Sun | no usable orbit | no usable orbit | −53.7 |

| Node | Hottest (°C) | Margin (K) | Coldest operating (°C) | Margin (K) | Coldest survival (°C) |
|---|---:|---:|---:|---:|---:|
| end faces | 46.1 | +38.9 | −32.9 | +7.1 | −60.9 |
| long faces | 62.3 | +22.7 | −42.7 | −2.7 | −66.4 |
| stack | 49.8 | +0.2 | −25.7 | −5.7 | −56.0 |
| battery | 47.6 | −7.6 | −18.9 | −18.9 | −53.7 |

- The battery follows the stack more closely. It loses 5.4 K in the cold case
  and 3.6 K in the hot case of the nadir sweep. Leaving the link out
  was therefore pessimistic when hot and optimistic when cold.
- The setting attitudes and environments of D-040 stay. The coldest survival
  battery is now at |β| = 56.0°.
- With nadir pointing and 2.3 W the battery now stays below its upper limit.
  With the long edge to the Sun it still fails by 7.6 K.
- A separately written second-order solution of ten battery cases agrees
  within 0.07 K at the battery.

*Heater of D-039* (`python examples/cubesat_heater.py`). The old 1.5 W are no
longer enough: always on, the battery still reaches −2.7 °C, because the heat
now leaves to the stack 2.6 times as easily. The example uses 3.0 W.

| Case | Heater | Battery (°C) | Coldest stack (°C) | Wh per orbit |
|---|---|---:|---:|---:|
| Cold, β = 0° | none | −17.41 to −9.56 | −25.93 | 0 |
| Cold, β = 0° | thermostat | 1.65 to 5.33 | −21.93 | 2.792 |
| Cold, β = 0° | stuck on | 10.76 to 17.26 | −19.02 | 4.628 |
| Hot, β = −70.218° | none or thermostat | 36.91 to 38.57 | 34.17 | 0 |
| Hot, β = −70.218° | stuck on | 56.89 to 58.43 | 37.93 | 4.628 |

- Holding the battery takes 2.79 Wh per orbit instead of 0.97.
- 2.0 W is on for 82 % of the time and still lets the battery fall to −0.1 °C.
  2.5 W holds it with a duty cycle of 0.69, 3.0 W with 0.60. The larger
  size keeps the duty cycle clearly below 70 %, a limit that NASA Goddard's
  design rules set for heater-controlled elements (GSFC-STD-1000, as quoted
  in [NTRS 20180004564](https://ntrs.nasa.gov/citations/20180004564)).
- Stuck on in the hot case, the battery reaches 58 °C. That is 16 K less than
  before with twice the power, for the same reason.

*Mission example of D-037 and D-038.* After two startup orbits the battery is
8.6 K from its periodic state instead of 11.9 K. Over the eighth orbit it
changes by 0.008 K and is 0.012 K away.

*Split +y panel* (`experiments/cubesat_node_count.py`). The largest change
against D-020 is 0.05 K.

| Grid | Cold mean min °C | Cold cell min °C | Hot mean max °C | Hot cell max °C | Largest simultaneous spread, cold / hot K |
|---|---:|---:|---:|---:|---:|
| 1×1 | −40.715 | −40.715 | 61.600 | 61.600 | 0 / 0 |
| 2×2 | −40.381 | −40.707 | 60.247 | 60.329 | 1.852 / 1.744 |
| 4×4 | −40.243 | −41.099 | 59.821 | 61.566 | 3.233 / 5.044 |

*Historical six links against the closed interior*
(`experiments/cubesat_face_radiation.py`), both with the battery link: at most
2.18 K as before (+z maximum), battery −0.69 K cold and +0.29 K hot.

**Later change.** The case list now has a split stack. D-044 has its current
tables. The nadir sweep, heater, mission and panel results stay. Since D-052 all of
them use hemispherical emissivities.

**Limits.** None of the three battery inputs comes from a data sheet or a
measurement. A real pack should replace them first.

## D-042 Uncertainty of the cases that set the envelope

Date: 2026-12-23.

**Question.** The 3U demonstration of D-032 varied four inputs in two nadir
orbits, with ranges chosen for the exercise. Neither the orbits nor the ranges say
how far the battery's extremes of D-041 can be trusted. Which cases and which
ranges do?

**Decision.** `examples/cubesat_uncertainty.py` runs the three orbits that set
the battery's envelope and takes the ranges from the ECSS thermal analysis
handbook ([ECSS-E-HB-31-03A](https://ecss.nl/home/ecss-e-hb-31-03a-15november2016/),
Table 6-2).

| Case | Attitude | Environment (1800 s) | β |
|---|---|---|---:|
| hot operating, 4.25 W | long edge to the Sun | hot_olr | 70.218° |
| cold operating, 2.25 W | nadir | cold_olr | 0° |
| survival, 0.59 W | end face to the Sun | cold_olr | 56.016° |

| Inputs | Range | Row of the table |
|---|---:|---|
| α of the cells, α of the end faces | ±0.1 | absorptivity |
| ε of the cells, the end faces and the interior | ±0.03 | emissivity |
| Contact resistance of the panel edges, the stack mounts, the battery mount | ±50 % | contact resistance by similarity |
| Radiative exchange area of the battery | ±50 % | shape factors, complex geometry |
| Heat capacity of the stack, of the battery | ±25 % | equipment |
| Power of the stack, of the battery | ±10 % | dissipation below 10 W |

All panel edges share one factor, as do both stack mounts. The cells deliver
the changed power, so the balance of D-020 holds in every draw.

**Two ways to combine them.**

- *Range shifts.* Move one input at a time to both ends of its range and
  combine the larger shift of each as a root sum of squares. This is the
  handbook's method for independent contributions (section 6.3).
- *Sampling.* Draw all 13 together, uniform over the same ranges, 256 draws,
  the same draws in all three cases.

The handbook calls its values roughly a two-sigma interval without a rigorous
basis and a starting point that a project should challenge (section 6.5). A
uniform distribution over the range has a standard deviation of 0.58 times the
half-width instead of 0.5, so the samples spread slightly wider.

**Alternatives.**

- *Local derivatives as in D-032.* Exact for small changes. Half a contact
  resistance and 1.5 times that resistance shift the cold battery by −1.49 and
  +0.66 K, which one slope cannot describe.
- *Add up all worst cases.* Assumes that every input is wrong in the same
  direction at once.
- *Vary the environment too.* The design environments are already chosen
  extremes (D-017). Adding the handbook's environment ranges would count that
  part twice.

**Results.** `--samples 256 --seed 817`, zero failures, battery in °C:

| Case | Nominal | Range shifts combined (K) | Sample std (K) | P05 / P50 / P95 |
|---|---:|---:|---:|---|
| hot operating, maximum | 47.6 | 8.1 | 4.67 | 40.1 / 47.4 / 54.7 |
| cold operating, minimum | −18.9 | 5.1 | 2.89 | −23.8 / −19.3 / −14.8 |
| survival, minimum | −53.7 | 4.5 | 2.54 | −58.1 / −54.1 / −50.0 |

Largest shifts of the battery at the low and high end of each range (K):

| Input | Hot operating | Cold operating | Survival |
|---|---:|---:|---:|
| α of the cells | −7.61 / +7.10 | −3.82 / +3.57 | −1.31 / +1.28 |
| α of the end faces | −0.08 / +0.08 | −1.68 / +1.65 | −4.14 / +3.93 |
| ε of the cells | +2.13 / −2.04 | +1.37 / −1.31 | +0.84 / −0.79 |
| Contact resistance, stack mounts | −1.34 / +0.93 | −0.81 / +0.64 | +0.04 / −0.04 |
| Contact resistance, battery mount | −0.06 / +0.04 | −1.49 / +0.66 | −0.46 / +0.19 |
| Radiative area of the battery | +0.24 / −0.07 | +1.35 / −1.01 | +0.23 / −0.21 |
| Heat capacity of the battery | +0.13 / −0.09 | −1.01 / +0.69 | −0.29 / +0.19 |

- One input dominates each case. The absorptivity of the cells explains 91 %
  of the sample variance of the hot battery. In survival mode it is the
  absorptivity of the end face that looks at the Sun. Measuring these two is
  worth more than refining any contact.
- The verdicts of D-041 survive. The battery is too hot in 95 % of the draws
  and too cold in all of them. No draw meets both limits.
- The stack's +0.2 K hot margin does not. In the battery's hot orbit the stack
  reaches 47.5 °C, 2.5 K below its limit, and still exceeds it in 31 % of the
  draws. That margin is unresolved, not passed.
- Hot and cold errors go together (correlation 0.85). A spacecraft that turns
  out hotter does so in both cases.
- The battery radiation of D-041 matters most in the cold case. ±50 % on it
  shift the battery by 1.4 K at most, against 3.4 K for the link as a whole.
- The handbook's indicative total is ±15 K in phase A and ±8 K before a
  thermal balance test (section 6.1). The 8.1 K found here cover the listed
  inputs only.

**Checks.** From 128 to 256 draws the 5th and 95th percentiles move by at most
0.4 K and the medians by at most 0.9 K. A second seed (818) gives values up to
0.7 K and 1.3 K away, so read them to about 1 K. Half the time step
changes the nominal values by at most 0.019 K, another ray seed by 0.001 K.
The separately written second-order solution gives the shifts of both
absorptivities and of the radiative area within 0.02 K in all three cases.
A test compares each nominal run with the case list and checks that its orbit
is still an extreme in β.

**Later change.** D-044 repeats the study with a split stack, the hot transmit
orbit and the conductance between boards as a 14th input. In D-046 the hot
orbit is the one in nadir pointing.

**Limits.** Three fixed orbits: another draw could have its extreme at another
β or attitude. Not varied: effective radiating area (±5 % in the same table,
which would act much like ε), plate conductivity, heat capacity of the panels,
interior view factors, cell efficiency. Missing physics is not covered: in the
cold sweep of D-020 the electricity balance and the battery radiation moved
the battery by 6.1 and 5.4 K, more than all inputs together here.

## D-043 Requirements, margins and verdicts

Date: 2026-12-23.

**Question.** When may a run be said to meet a temperature requirement? A
computed extreme inside the limits is not enough: inputs are uncertain (D-042),
runs can be unconverged (D-038), and orbits can be missing (D-040).

**Decision.** A `Requirement` has an id, a source, a node, inclusive limits and
the mission modes in which they hold, throughout or only at switch-on.
`assess` checks it on the computed samples of those modes:

```math
m = \min(T_{\max,\mathrm{limit}} - \max T,\; \min T - T_{\min,\mathrm{limit}}), \qquad
m_\delta = m - \delta
```

δ is the uncertainty allowance. The first line that applies gives the verdict:

| Condition | Verdict |
|---|---|
| no limit given | not assessed |
| m < 0 | fail |
| no allowance given | not assessed |
| m_δ < 0 | fail with allowance |
| no estimate of the numerical error, or m_δ smaller than it | unresolved |
| otherwise | pass |

- *The user supplies δ* per requirement, with its source. There is no default,
  because a default would soon be quoted as evidence. Zero is allowed but needs
  a source as well.
- *A failure needs no evidence, a pass needs all of it.* The two kinds of
  failure stay apart: one exists in the nominal model, the other only once the
  uncertainty is counted.
- *A requirement without a known limit* can be registered. It then shows up as
  not assessed instead of being forgotten.

**Numerical error.** It is the sum of two parts.

1. *Time step.* The user passes a second run of the same case in which every
   step is divided. With the largest step ratio ρ and the largest change d of a
   node's temperature at equal times, the first-order error of the coarser run
   is d / (1 − ρ). Two runs cannot show that the order is reached, so the
   estimate is multiplied by 3. This is the factor of Roache's grid convergence
   index for two grids
   ([NPARC tutorial](https://www.grc.nasa.gov/www/wind/valid/tutorial/spatconv.html)).
   Comparing whole histories leaves no room for errors that cancel in the
   extremes. A step that is not divided is rejected: a pulse shorter than both
   steps would change nothing and hide its error.
2. *Repeated operation.* Unless the run is judged as it is, for example a
   start-up, add the largest distance of any node from the periodic state
   (`periodic_error`, D-038). A thermostat may never repeat its pattern. Then
   compare the extremes of two successive halves of the assessed cycles. If a
   fraction q of an error survives one half, q / (1 − q) times that change is
   still to come. Count it if it exceeds the change itself.

No separate tolerance is needed: the error has to fit into the margin that is
left. A small margin therefore asks for a finer run.

**Breaches.** Start and end of every excursion beyond the limit come from
linear interpolation between samples. They touch across modes and cycles. The
verdict uses the samples only. A breach that starts and ends between two samples is
missed. It can be about h² |T''| / 8 high, of second order in the step.

**Several cases.** `governing_case` takes every case in which the requirement
has to hold. The worst verdict decides, among equal ones the smallest margin left
after δ. A case without a result, or a mode that was never run, prevents a pass.
This is how an orbit without enough power (D-040) stays visible.

**Alternatives.**

- *One number, m_δ, and its sign.* Hides which of the failures is certain and
  whether anything was checked.
- *A fixed tolerance for convergence, such as 0.1 K.* Too strict for a margin
  of 20 K and too loose for one of 0.05 K.
- *Allowance per node.* A node has a hot and a cold limit, and their
  uncertainties differ, 8.1 and 5.1 K for the 3U battery.
- *Charge and discharge limits tied to eclipse.* The battery also discharges
  in sunlight. Define a mode for it instead.

**Choosing δ.** Listed inputs give a computed value (D-042). It does not see
what was never listed. The handbook's indicative values by project phase cover
that better. Use the larger of the two. For a node held by a thermostat δ from
an uncontrolled run does not apply. Its reserve is heater power, so check the
duty cycle with the worst inputs.

**Checks.** V-29 and V-29b compare margins and breach times with the exact
periodic solution of one node. The reported numerical error covers the actual
one at three step sizes and is three times as large, as intended. Unit tests
cover equality at a limit, several breaches, joins across cycles, modes,
switch-on, an unsettled slow node, a thermostat that never repeats, a slow
node next to such a thermostat, undivided steps and missing cases.
A separately written second-order solution of the 3U gives the same times
below the limit: 38.0 minutes for the stack, 13.2 for +z and 5.8 for +y.

**3U result.** `python examples/cubesat_requirements.py` checks the operating
limits in the two orbits that set the envelope of each part, P/360, twelfth
orbit, δ from the ranges of D-042 in the same orbit. All limits are
illustrative (°C, K).

| Limit | Reached | Margin | δ | Left | Numerical error | Orbits run | Verdict |
|---|---:|---:|---:|---:|---:|---|---|
| battery ≤ 40 | 47.6 | −7.6 | 8.1 | −15.7 | 0.02 | fail | fail |
| battery ≥ 0 | −18.9 | −18.9 | 5.1 | −24.0 | 0.16 | fail | fail |
| stack ≤ 50 | 49.8 | +0.2 | 8.0 | −7.7 | 0.02 | fail with allowance | fail with allowance |
| stack ≥ −20 | −25.8 | −5.8 | 4.1 | −9.9 | 0.20 | fail | fail |
| long faces ≤ 85 (+y) | 62.3 | +22.7 | 9.8 | +12.9 | 0.11 | pass | not assessed |
| long faces ≥ −40 (+z) | −42.8 | −2.8 | 3.8 | −6.6 | 0.76 | fail | fail |
| end faces ≤ 85 (+x) | 46.1 | +38.9 | 7.5 | +31.4 | 0.07 | pass | not assessed |
| end faces ≥ −40 (−x) | −33.0 | +7.0 | 4.7 | +2.4 | 0.83 | pass | not assessed |
| battery, stack in survival | | | | | | not assessed | not assessed |

- The battery is above its limit for the whole hot orbit and below it for the
  whole cold orbit. The stack is too cold for 38 minutes per orbit.
- The stack's +0.2 K looked like a pass in D-040. Its allowance is 8.0 K.
- Nothing passes. With an end face to the Sun the cells cannot carry the
  operating load, so no repeatable orbit exists there. Either the limits
  exclude that attitude or the battery charge has to be followed in time.

**Later change.** D-044 repeats this table with four electronics units and the
hot transmit mode. D-046 repeats it with published limits.

**Limits.** Only temperature limits: no rates of change, no gradients within a
unit. δ is one number per requirement and case and does not vary in time.

**Amendment (2027-01-02): the numerical error and the start of a mode.** The
temperatures were right, but `assess` could pass a limit it should have left
unresolved, and fail one that is met. Three rules change. The table of verdicts, the
factor 3 and the rule that the largest distance in the network counts for every node
stay.

1. *The distance from the periodic state is exact.* `periodic_error` is linear in the
   distance. A box that cools by radiation alone is 44.06 K away where it says 35.25 K
   (V-27b). The last cycle T and the periodic cycle T + d see the same loads, so these
   drop out of the difference. In a backward Euler step

   ```math
   \frac{C\,(d_k - d_{k-1})}{h} = Q(T_k + d_k) - Q(T_k), \qquad
   (T + d)^4 - T^4 = 4 S^3 d, \quad S^3 = \frac{(2T + d)\,(T^2 + (T + d)^2)}{4}
   ```

   This is the linearised step with the Jacobian at S instead of T. Start with d = 0,
   solve (I − M) d₀ = T(end) − T(start), renew S and repeat until d changes by less than
   a relative 1e-6. The largest |d| over all nodes and all times of the cycle counts. If
   50 iterations are not enough, the error is infinite and the verdict unresolved.
   `periodic_error` and `solve_periodic` do not change.
2. *The time-step error comes from the times at which the limit holds.* If both runs
   switch at the same times, the whole histories are compared as before. Otherwise the
   extremes are taken only from the samples where this limit holds. At a switch-on, half
   the step can move the thermostat and change the temperature by 1.4 K, while the
   extremes of the whole run change by 0.01 K. The two halves of a thermostat that never
   repeats are compared in the same way. If the limit holds only in some modes or at
   switch-on, at least 32 cycles have to be assessed (`MIN_CYCLES`). With fewer the error
   is infinite. A node without a path to a boundary is rejected, as it is without a
   thermostat. Judged as it is (`periodic=False`), a run needs none of this.
3. *A mode that goes on has not started again.* In repeated operation the mode before
   the first sample is the one at the last sample. A radio that transmits over the end of
   the cycle was judged at 315.5 K in the middle of its pass instead of 290.8 K at
   switch-on. With `periodic=False` the first sample is a switch-on.

**How far the estimates can be trusted.** `python experiments/verdict_errors.py`:

```text
## Distance from the periodic state, 1000 random networks

Linear estimate too small in 372, by up to 90 K.
Estimate inside assess: within 4.6e-04 K of the true distance.
No estimate in 18, all at least 141 K away.

## Thermostats, 200 random missions, 200 cycles as the truth

Missions in which the two halves miss more than 0.05 K, and the most they miss.

| Cycles | at switch-on | in one mode | all the time |
|---:|---:|---:|---:|
| 2 | 105, 3.83 K | 48, 2.14 K | 28, 0.38 K |
| 4 | 37, 3.01 K | 22, 2.08 K | 8, 0.33 K |
| 8 | 27, 2.21 K | 6, 1.66 K | 3, 0.16 K |
| 12 | 14, 1.75 K | 6, 1.80 K | 1, 0.16 K |
| 16 | 7, 0.79 K | 3, 1.31 K | 1, 0.09 K |
| 24 | 3, 0.68 K | 1, 1.07 K | 0, 0.01 K |
| 32 | 0, 0.00 K | 0, 0.03 K | 0, 0.00 K |
```

- *32 is a choice from this sample, not a guarantee.* A thermostat can meet a mode at any
  moment of its own cycle, and a few cycles show only a few of these moments. Another
  mission can need more.
- *A limit that holds all the time needs no number of cycles.* With two cycles the halves
  sometimes make the error too small: they missed more than 0.05 K in 28 of the 200
  missions, by up to 0.38 K. Assess more cycles if the margin is that small.

**Alternatives.**

- *32 cycles for every limit.* Would make the runs of the 3U with heaters, which assess
  8 orbits, longer for no reason. Their limits hold all the time.
- *A safety factor on the linear distance.* How much it falls short depends on the
  network, so no factor is right.
- *16 cycles.* Leaves 7 missions at switch-on and 3 in one mode with a miss of more than
  0.05 K, by up to 0.79 K and 1.31 K.


## D-044 The electronics stack as four units

Date: 2026-12-23.

**Later change.** The numbers below are from normal emissivities and without a power board.
D-053 has the current tables, with five units and the losses between cells and loads.

**Question.** One node stood for all electronics of the 3U example. It gives an
average. Which board is the hottest, and by how much?

**Decision.** `examples/cubesat_boards.py` splits the stack into the units of the
AFRL model (D-040), from −x to +x: payload, battery, on-board computer,
transceiver, magnetorquer board. The case list (D-040), the uncertainty study
(D-042) and the requirements (D-043) use this network. The sweep of D-020 and
the panel, heater and mission examples keep the single node.

The heat capacity of the stack, its two mounts and its outline stay, so only
the split makes the difference. Two neighbouring units i and j exchange

```math
q_{ij} = G\,(T_i - T_j) + \frac{\sigma A}{2/\varepsilon - 1}\,(T_i^4 - T_j^4)
```

| Input | Value | Source |
|---|---:|---|
| Power per unit and mode | 20 values | AFRL Table 4.5 (p. 55), antenna with the transceiver |
| Share of the heat capacity | masses 1.000 / 0.096 / 0.078 / 0.196 kg | AFRL Table 3.21 (p. 44) |
| G per gap | 0.04 W/K | D. Patadia, *Reduced Thermal Modeling and Material Property Database for CubeSat Thermal Analysis*, MSc thesis, TU Delft, April 2026, section 5.4 |
| Facing sides | 90 × 90 mm, ε = 0.90 | AFRL p. 33 and Table 3.23 |
| Lengths along x | 130, 40, 40, 40 mm | illustrative |
| Order of the units | see above | illustrative, AFRL only puts the transceiver on the computer |

- *Battery.* Half of its mount and half of its surface go to the payload and to
  the computer (D-041). It blocks the view between them. The spacers pass by.
- *Panels.* Rays are traced again with the sides of the stack cut into four. A
  unit at the end sees more of the end wall than one in the middle.

**Which conductance between boards?** Two published sources seem to
disagree. ESA measured mostly 0.037 to 0.062 W/K for one stack of spacers (Hager
et al., ICES-2019-335, quoted here from a later paper), which gives 0.15 to
0.25 W/K for four corners. The thesis finds 0.04 W/K for the whole gap with four
spacers and a connector, with a range of 0.01 to 0.1 W/K. The
first covers the metal only. The second runs from board to board, so it can
include the way through the thin board to its corners. That is the quantity a
network with one node per board needs. Take 0.04 and vary it.

**Alternatives.**

- *Ten equal boards with most of the power on one.* Tried in the review. The
  distribution would be invented, and it alone sets the result.
- *Every unit bolted to the structure* (AFRL: 1.04 W/K each). That is a
  design choice. It belongs in a design study, not in the baseline.
- *Transmitting only during a pass.* More realistic, but the length of a pass is
  another assumption. The steady state is an upper bound.

**A power mode was missing.** Table 4.5 also has a hot transmit case: 4.0 W in
the transceiver, none in the payload, 5.77 W in total. D-040 left it out. It is
now the fourth mode of the case list, as a steady state like in the source.

**The stack is no longer symmetric.** Which end points at the Sun now matters,
and with a long side to the Sun also the sign of β. The case list runs both.

**Split against single node.** `python examples/cubesat_boards.py`, 1800 s
environments, °C:

| Mode | Single node | Payload | Computer | Transceiver | Magnetorquer | Battery, before / after |
|---|---:|---:|---:|---:|---:|---:|
| hot operating | 47.5 | 47.2 | 49.6 | 50.1 | 47.9 | 47.6 / 48.6 |
| hot transmit | 49.2 | 44.3 | 54.2 | 65.6 | 51.9 | 49.3 / 49.6 |
| cold operating | −26.0 | −28.1 | −22.3 | −24.0 | −29.5 | −18.9 / −18.5 |
| survival | −56.0 | −59.4 | −54.8 | −56.5 | −58.4 | −53.7 / −55.1 |

- In normal operation the average hides 2.6 K. While transmitting it hides
  16 K.
- With G from 0.01 to 0.2 W/K the transceiver goes from 68.8 to 58.1 °C while
  transmitting. The other units move by at most 3.2 K in the hot modes.

**Case list.** `python examples/cubesat_cases.py`, 4011 orbits, estimated
time-step error 0.43 K. Most extreme battery temperature per attitude (°C):

| Attitude | hot operating | hot transmit | cold operating | survival |
|---|---:|---:|---:|---:|
| nadir | 40.8 | 41.8 | −18.5 | −21.7 |
| long face to the Sun | 29.5 | 30.7 | −5.8 | −8.6 |
| long edge to the Sun | 48.9 | 49.8 | 8.1 | 5.6 |
| +x end to the Sun | no usable orbit | no usable orbit | no usable orbit | −55.2 |
| −x end to the Sun | no usable orbit | no usable orbit | no usable orbit | −50.7 |

Envelope with margins to the illustrative limits:

| Node | Hottest (°C) | Margin (K) | Mode | Coldest operating (°C) | Margin (K) | Coldest survival (°C) |
|---|---:|---:|---|---:|---:|---:|
| end faces | 48.5 | +36.5 | transmit | −35.6 | +4.4 | −64.0 |
| long faces | 62.5 | +22.5 | operating | −43.6 | −3.6 | −67.3 |
| payload | 48.8 | +1.2 | operating | −27.4 | −7.4 | −59.5 |
| computer | 56.4 | −6.4 | transmit | −22.3 | −2.3 | −54.8 |
| transceiver | 67.6 | −17.6 | transmit | −23.6 | −3.6 | −58.0 |
| magnetorquer board | 54.3 | −4.3 | transmit | −28.9 | −8.9 | −62.2 |
| battery | 49.8 | −9.8 | transmit | −18.5 | −18.5 | −55.2 |

- The single node was 0.2 K inside its upper limit (D-041). Three of the four
  units are beyond it, also without the transmit mode: by 1.8, 2.4 and 0.3 K.
- The light boards follow faster than the whole stack. Computer, transceiver and
  magnetorquer board take the more extreme 128 s environments, the payload those
  of 896 s. This makes the transceiver 2 K hotter than in the table above.
- The long edge to the Sun still sets all hot values and nadir pointing all cold
  operating values. The sign of β changes the hottest magnetorquer board by 2.6 K.
- In survival mode the end that looks away from the Sun is the cold one. The
  payload and the battery are coldest with +x to the Sun, the magnetorquer board
  with −x to the Sun.
- While transmitting, four nadir orbits lack power as well, with 5.46 to 5.52 W
  against 5.77 W.

**Uncertainty.** The study of D-042 now runs the hot transmit orbit at
β = −70.218° instead of hot operation, and survival at 60.288°. New input: G
between boards, 0.04 ± 0.03 W/K, the range of the thesis cut to a symmetric one.
The power range applies to all four units together.
`--samples 256 --seed 817`, zero failures, °C:

| Case | Node | Nominal | Range shifts combined (K) | Sample std (K) | P05 / P50 / P95 |
|---|---|---:|---:|---:|---|
| hot transmit, maximum | battery | 49.8 | 7.9 | 4.31 | 43.4 / 50.8 / 56.8 |
| | transceiver | 64.7 | 8.3 | 4.44 | 57.8 / 65.6 / 71.9 |
| cold operating, minimum | battery | −18.5 | 5.0 | 2.59 | −22.5 / −18.4 / −14.0 |
| | magnetorquer board | −29.6 | 4.3 | 2.18 | −32.9 / −29.5 / −26.1 |
| survival, minimum | battery | −55.2 | 4.0 | 2.27 | −58.9 / −55.2 / −51.4 |
| | payload | −59.4 | 3.8 | 2.12 | −63.0 / −59.5 / −56.1 |

- G between boards shifts the transceiver by +3.4 / −2.3 K while transmitting and
  the battery by at most 0.6 K in any case. In the hot orbit the absorptivity of
  the cells stays the largest input for both.
- In every draw the battery is too hot and too cold, and the transceiver too hot
  while transmitting. The payload, not dissipating then, still exceeds 50 °C in
  21 % of the draws.
- These are the battery's orbits. The other nodes can be more extreme elsewhere.
- A second seed (818) moves the percentiles by at most 1.5 K. Half the time step
  changes the nominal values by at most 0.051 K.

**Requirements.** `python examples/cubesat_requirements.py` as in D-043, with both
hot modes and both ends to the Sun (°C, K):

| Limit | Reached | Margin | δ | Left | Numerical error | Orbits run | Verdict |
|---|---:|---:|---:|---:|---:|---|---|
| battery ≤ 40 | 49.8 | −9.8 | 7.9 | −17.8 | 0.02 | fail | fail |
| battery ≥ 0 | −18.5 | −18.5 | 5.0 | −23.6 | 0.14 | fail | fail |
| payload ≤ 50 | 48.8 | +1.2 | 8.0 | −6.8 | 0.02 | fail with allowance | fail with allowance |
| payload ≥ −20 | −27.4 | −7.4 | 5.0 | −12.4 | 0.23 | fail | fail |
| computer ≤ 50 | 56.4 | −6.4 | 7.8 | −14.2 | 0.02 | fail | fail |
| computer ≥ −20 | −22.3 | −2.3 | 4.2 | −6.5 | 0.11 | fail | fail |
| transceiver ≤ 50 | 67.6 | −17.6 | 8.0 | −25.7 | 0.04 | fail | fail |
| transceiver ≥ −20 | −23.6 | −3.6 | 3.8 | −7.4 | 0.20 | fail | fail |
| magnetorquer board ≤ 50 | 54.3 | −4.3 | 7.8 | −12.1 | 0.07 | fail | fail |
| magnetorquer board ≥ −20 | −29.0 | −9.0 | 4.5 | −13.5 | 0.35 | fail | fail |
| long faces ≤ 85 (+y) | 62.5 | +22.5 | 9.8 | +12.7 | 0.12 | pass | not assessed |
| long faces ≥ −40 (+z) | −43.7 | −3.7 | 3.7 | −7.4 | 0.76 | fail | fail |
| end faces ≤ 85 (+x) | 48.5 | +36.5 | 7.4 | +29.1 | 0.09 | pass | not assessed |
| end faces ≥ −40 (+x) | −35.7 | +4.3 | 4.0 | +0.4 | 0.49 | unresolved | not assessed |

- Every operating limit of the electronics fails, seven of eight already without
  allowance.
- The end faces keep 0.4 K after the allowance when cold. The numerical error is
  0.49 K, so this needs a smaller time step before anything can be said.
- Every limit is checked in the most extreme orbit of its part. A single face can
  have its own extreme elsewhere: the −x end is hotter at the other sign of β.

**Checks.**

- *Same network.* With all gaps at 10⁴ W/K the units and the battery
  reproduce the single node within 0.05 K (tested). The view factors of the
  coplanar strips add up to those of the whole side within 0.003.
- *Separate solution.* A separately written network with its own rays and a
  second-order time integration agrees within 0.05 K at every node in all 22
  orbits used above. It takes the external loads from this package.
- *Old results.* The interior of the single node is unchanged to the last bit.
- Tests compare the orbits of both studies with their neighbours in β, with −β
  and with the other environments.

**Later change.** D-046 replaces the limits by published ones and no longer requires
operation with a long edge or an end at the Sun. It has the current tables of the case
list, the uncertainty study and the requirements.

**Limits.** Order and lengths of the units are illustrative. A unit is one
temperature: a component on a board is hotter than the board. Transmission is
continuous. The limits of −20 and 50 °C are the same illustrative ones for all
units. The power values and masses belong to the AFRL model, the outline and the
panels to this example, so this is no model of a real spacecraft.

## D-045 Over-temperature cutoff of a heater

Date: 2026-12-23.

**Question.** A heater that is stuck on is the most severe result of D-039. What
stops it, and how does the model describe that?

**Decision.** A `Heater` can carry a `Cutoff`: a second switch in series, with its
own sensor node and two temperatures. With u the command of the thermostat and c
the state of the cutoff, the node receives P u c, and at every reading k

```math
c_k = \begin{cases} 0 & T_c \ge T_{\mathrm{open}} \\ 1 & T_c \le T_{\mathrm{close}} \\ c_{k-1} & \text{otherwise} \end{cases}
```

The rule does not use u or the thermostat's sensor, so no fault of the
thermostat can keep the heater powered above the opening temperature.

**It closes again after cooling**, like a bimetal thermostat. The heating goes on
after the fault, now between the two temperatures of the cutoff.

**Alternatives.**

- *A fuse that opens once.* It ends the overheating for good. The next cold case
  then has no heater at all, which one fault should not cause.
- *Only a small heater.* The temperature with the heater stuck on is then the only
  protection, and a small heater may not hold the cold case.
- *Find the exact switching time.* A bimetal switch reacts at once, the model only
  at the readings of its heater. The temperature passes the opening value by the
  change over one sample, which a short sample keeps small. This keeps the time
  grid of D-039.

**Consequences.**

- On the same sensor node the cutoff has to open above the band of the
  thermostat, otherwise it would act as the thermostat.
- `heaters_on` of a span lists the heaters that receive power. Energy counts only
  then.
- A heater that is stuck on behind a cutoff has a rhythm of its own. As with a
  thermostat, there may be no periodic state.
- The cutoff can fail too. Stuck open is `fault="off"`. Both switches stuck closed
  are two faults and need a third measure.

**Checks.** V-30 follows a stuck heater against exact exponentials with their own
switching decisions. Tests cover a sensor of its own, inclusive limits, a cutoff
that never opens and the energy account.

## D-046 Published limits and required attitudes of the 3U example

Date: 2026-12-23.

**Later change.** The numbers below are from normal emissivities and without losses between
cells and loads. D-053 has the current tables. It also replaces two points: the battery keeps
its charging limits in survival mode, and an end at the Sun does not have to last.

**Question.** All limits of the example were illustrative, and it had to operate in
every attitude. No orbit with an end at the Sun carries an operating load, so no
limit could ever pass (D-043, D-044). What does the spacecraft have to do?

**Decision.**

1. *Limits* from publications (°C):

| Part | Operating | Survival | Source |
|---|---:|---:|---|
| battery | 0 to 45 | −20 to 60 | GomSpace NanoPower Battery 3500 mAh, DS 1076871, Table 2.1: charging, discharging |
| payload | −10 to 50 | −10 to 75 | AFRL Table 4.6 (p. 55), called arbitrary there |
| computer | −25 to 65 | not known | ISISPACE product page, same in AFRL Table 4.6 |
| transceiver | −20 to 60 | not known | same |
| magnetorquer board | −40 to 70 | not known | same |
| long faces | −40 to 80 | not known | ISISPACE product page of the solar panels |
| end faces | −40 to 80 | not known | AFRL Table 4.6, structure |

2. *Attitudes.* It has to operate in nadir pointing and with a long face to the Sun.
   With a long edge or an end to the Sun it only has to survive. This is a rule for
   the operator: do not hold a long edge at the Sun. It would make the battery 8 K
   hotter than nadir pointing (D-044).
3. *Cells* of 30 % (ISISPACE, AFRL p. 27) instead of an assumed 25 %. This changes no
   temperature, because only the load leaves the panels as electricity (D-020). It
   changes which orbits can be sustained.
4. *Survival mode also runs hot*, since a long edge at the Sun is allowed there.
5. *Transmission is short.* Where the cells cannot carry 5.77 W for a whole orbit,
   they give what they can and the battery the rest. The orbit is not a missing
   result then. Run as a steady state it is an upper bound.
6. *Power is judged over an orbit* and no longer with the environment that sets the
   temperature (D-040). That one lasts 16 to 1800 s, the battery covers it. The cells
   have to carry the load with the 90-minute average of the same environment, the
   longest one tabulated within an orbit.

The single electronics node of the older examples has no counterpart in these
sources and keeps its illustrative −20 to 50 °C.

**Amendment: first sources.** The AFRL model is built from ISISPACE products. Their
product pages give the same limits as AFRL Table 4.6 and the same powers as Table
4.5 (0.4 W for the computer, 0.48 and 4 W for the transceiver). One value differs:
the present page of the solar panels allows +80 °C, while the AFRL table has
+125 °C. The lower and newer one applies here. No verdict changes. The company has no
part in this project, and the results say nothing about its products: outline,
mounts, coatings and the continuous transmission are assumptions of this example.

**Alternatives.**

- *Keep the illustrative limits.* The verdicts would say nothing about any hardware.
- *−20 °C for the payload*, because −10 °C is arbitrary. So is −20 °C. Taking the
  milder one to come closer to a pass is not a reason.
- *Charging and discharging limits by the state of the battery.* More exact. The
  battery is coldest 27 minutes after the end of the eclipse, while it charges, so
  the charging limit governs there anyway.
- *Require operation with a long edge to the Sun as well.* It costs 8 K of the hot
  margin and gives nothing that a long face to the Sun does not give.

**Case list.** `python examples/cubesat_cases.py`, 3451 orbits, estimated time-step
error 0.43 K. The values of the operating modes in the two attitudes are those of
D-044. The new envelope (°C, margin in K):

| Part | Hottest operating | Margin | Coldest operating | Margin | Hottest survival | Coldest survival |
|---|---:|---:|---:|---:|---:|---:|
| end faces | 40.3 | +39.7 | −35.6 | +4.4 | 44.9 | −64.0 |
| long faces | 60.7 | +19.3 | −43.6 | −3.6 | 63.5 | −67.3 |
| payload | 41.4 | +8.6 | −27.4 | −17.4 | 44.4 | −59.5 |
| computer | 49.5 | +15.5 | −22.3 | +2.7 | 48.6 | −54.8 |
| transceiver | 61.2 | −1.2 | −23.6 | −3.6 | 48.0 | −58.0 |
| magnetorquer board | 46.6 | +23.4 | −28.9 | +11.1 | 46.5 | −62.2 |
| battery | 41.8 | +3.2 | −18.5 | −18.5 | 44.3 | −55.2 |

Nadir pointing sets every operating value: hot at β = 70.218°, the first orbit
without eclipse, cold at β = 0°.

**Requirements.** `python examples/cubesat_requirements.py` (°C, K). Each limit in
the orbits of the envelope, with the ranges of D-042:

| Limit | Reached | Margin | δ | Left | Numerical error | Verdict |
|---|---:|---:|---:|---:|---:|---|
| battery ≤ 45 | 41.8 | +3.2 | 7.2 | −4.0 | 0.03 | fail with allowance |
| battery ≥ 0 | −18.5 | −18.5 | 5.0 | −23.6 | 0.14 | fail |
| payload ≤ 50 | 41.4 | +8.6 | 7.3 | +1.2 | 0.07 | pass |
| payload ≥ −10 | −27.4 | −17.4 | 5.0 | −22.4 | 0.23 | fail |
| computer ≤ 65 | 49.5 | +15.5 | 7.2 | +8.3 | 0.03 | pass |
| computer ≥ −25 | −22.3 | +2.7 | 4.2 | −1.5 | 0.11 | fail with allowance |
| transceiver ≤ 60 | 61.2 | −1.2 | 7.7 | −8.9 | 0.07 | fail |
| transceiver ≥ −20 | −23.6 | −3.6 | 3.8 | −7.4 | 0.20 | fail |
| magnetorquer board ≤ 70 | 46.6 | +23.4 | 7.4 | +16.0 | 0.10 | pass |
| magnetorquer board ≥ −40 | −29.0 | +11.0 | 4.5 | +6.5 | 0.35 | pass |
| long faces ≤ 80 (+y) | 60.7 | +19.3 | 10.4 | +8.9 | 0.15 | pass |
| long faces ≥ −40 (+z) | −43.7 | −3.7 | 3.7 | −7.4 | 0.76 | fail |
| end faces ≤ 80 (−x) | 40.3 | +39.7 | 7.0 | +32.7 | 0.11 | pass |
| end faces ≥ −40 (+x) | −35.7 | +4.3 | 4.0 | +0.4 | 0.49 | unresolved |
| survival, battery ≤ 60 | 44.3 | +15.7 | 8.2 | +7.4 | 0.02 | pass |
| survival, battery ≥ −20 | −55.2 | −35.2 | 4.0 | −39.2 | 0.03 | fail |
| survival, payload ≤ 75 | 44.5 | +30.5 | 8.2 | +22.3 | 0.02 | pass |
| survival, payload ≥ −10 | −59.5 | −49.5 | 4.0 | −53.5 | 0.05 | fail |

- The baseline is mainly too cold. When hot only the transceiver exceeds its limit,
  and the battery does with the allowance.
- The uncertainty study (`--samples 256 --seed 817`) now runs the hot transmit orbit
  in nadir pointing: battery 41.8 °C, ranges combined 7.2 K, P05 to P95 36.1 to
  48.2 °C. The two cold cases are those of D-044.

**Limits.** The sources describe other hardware than this example. The battery limits
are those of one cell. In survival mode the battery has to charge as well, so
−20 °C is optimistic there. A margin to a data sheet value is not a qualification.

## D-047 Design study of the 3U example

Date: 2026-12-23.

**Later change.** The numbers below are from normal emissivities and without losses between
cells and loads. D-053 changes the selected design: whole solar cells, cells on the ends,
another silver Teflon, titanium rods under the payload and a rule for the payload.

**Question.** The baseline misses seven operating limits, most of them on the cold
side (D-046). Which coatings, mounts, panels and heaters bring every part inside,
with the allowance of D-043, and does the electricity suffice?

**Physics.**

- *A heater does not warm the spacecraft.* Its electricity comes from the cells, so
  the panels receive as much less. The orbit average of ΣεAσT⁴ stays equal to the
  absorbed heat. A heater moves heat from the panels to a unit, and from sunlight
  into the eclipse.
- *Insulate first.* The demand of a heater is about K (T_set − T_surroundings), with
  K the conductance from the unit to the panels. Halving K halves the power.
- *A coating shifts hot and cold together.* A lower α/ε helps the hot side and
  costs the cold side. The end faces are the exception. In the hot orbit (β = 70°)
  they get less sunlight than in the cold one (β = 0°), where they look at the Sun
  near the start and the end of the eclipse. A black end warms the cold orbit only.
- *The coldest orbit is not the one with least power.* `cold_albedo` has more Earth
  infrared than `cold_olr` and is warmer, but its cells see less reflected sunlight.
  Power is checked in all three cold environments.

**One change at a time.** `python examples/cubesat_design.py`. Hottest and coldest
operating value in °C with the heaters off. The heat is the constant power that
keeps battery, payload and transceiver at 2, −8 and −18 °C. "Power left" is the
output of the cells minus the load of 2.25 W and this heat, in W:

| Design | Battery | Payload | Transceiver | Long faces, cold | End faces, cold | Heat: battery + payload + transceiver (W) | Power left (W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 41.8 / −18.5 | 41.4 / −27.4 | 61.2 / −23.2 | −43.6 | −35.6 | 0.69 + 4.83 + 0.00 | −1.34 |
| 55 % cells, rest white paint | 20.9 / −30.8 | 20.0 / −38.9 | 42.2 / −33.5 | −52.8 | −45.2 | 0.86 + 5.78 + 0.00 | −5.21 |
| 75 % cells, rest silver Teflon | 28.3 / −26.3 | 27.5 / −34.5 | 48.8 / −29.6 | −49.0 | −41.4 | 0.82 + 5.47 + 0.00 | −3.53 |
| hard anodized ends | 41.8 / −13.6 | 41.8 / −23.3 | 60.9 / −19.6 | −40.9 | −33.6 | 0.53 + 4.22 + 0.00 | −0.58 |
| bright interior | 50.0 / −14.1 | 44.3 / −23.0 | 75.4 / −13.5 | −47.7 | −35.7 | 0.37 + 2.51 + 0.00 | +1.06 |
| battery in foil | 43.4 / −15.5 | 41.4 / −27.9 | 61.8 / −23.6 | −43.6 | −35.5 | 0.17 + 5.31 + 0.00 | −1.30 |
| payload in foil, mount 0.1 W/K | 47.7 / −16.2 | 49.6 / −21.0 | 62.1 / −25.1 | −48.1 | −39.4 | 0.93 + 0.76 + 0.29 | +2.00 |
| transceiver strap 0.3 W/K | 40.2 / −20.1 | 41.2 / −27.7 | 50.2 / −35.2 | −42.7 | −36.6 | 0.66 + 3.82 + 2.61 | −2.65 |
| edge contacts × 4 | 42.1 / −18.7 | 41.7 / −27.8 | 61.3 / −23.6 | −42.0 | −36.6 | 0.67 + 5.12 + 0.00 | −1.58 |
| 4 mm panels | 41.8 / −17.0 | 41.0 / −23.6 | 60.3 / −17.6 | −34.0 | −28.2 | 0.78 + 4.37 + 0.00 | −1.01 |

- Fewer cells cool everything and cost power as well. The baseline has 3 K to spare
  at the hot battery limit, so there is little room to warm the design by coating.
- A bright interior insulates the electronics from the panels. This helps when cold
  but takes the transceiver to 75 °C.
- A strap from the transceiver to the panels works in both directions. It then
  needs 2.6 W of heat in the cold orbit.
- The payload is the largest consumer: it sits at the end face and is held at
  −8 °C. A weak mount and foil cut its demand from 4.8 to 0.8 W.
- Insulating the interior costs the panels their share of its heat. They get 4 to
  5 K colder and miss their −40 °C by more. Thicker panels give 10 K, because they
  store more heat for the eclipse. A better contact between them gives less than 2 K.

**Decision.** The selected design adds up what works:

| Change | Baseline | Selected | Purpose | Source |
|---|---|---|---|---|
| End faces | clear anodized, 0.43 / 0.67 | hard anodized, 0.90 / 0.86 | warms the cold orbit only | Kauder, NASA/TP-2005-212792, Table 4.4 (p. 43) |
| Long faces | cells everywhere | 75 % cells, 25 % silver-backed Teflon (5 mil), 0.08 / 0.81 | hot limits | same, Table 4.9 (p. 49) |
| Payload | mount 0.3 W/K, black | mount 0.1 W/K, aluminium foil tape, ε = 0.03 | heater demand | same, Table 4.9 (p. 49); mount: design value |
| Long faces, thickness | 1.6 mm | 4 mm (+0.88 kg) | −40 °C of the panels | design value |
| Contacts of all edges | 0.5 W/K per long edge | 2 W/K, about eight screws of 0.26 W/K | −40 °C of the panels | AFRL Table 3.22 |
| Battery heater | none | 2.5 W, on at 2 °C, off at 5 °C | 0 °C while charging | size of AFRL (p. 42) |
| Payload heater | none | 2.5 W, on at −8 °C, off at −5 °C | −10 °C | AFRL has 2 W |
| Transceiver heater | none | 0.5 W, on at −18 °C, off at −15 °C | −20 °C with the ranges | design value |
| Cutoff of each heater | none | opens 3 K and closes 1 K above the band (D-045) | heater stuck on | design value |

Pairs are α / ε. All heaters are read every 60 s.

| Design | Battery | Payload | Transceiver | Long faces, cold | End faces, cold | Heat: battery + payload + transceiver (W) | Power left (W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 41.8 / −18.5 | 41.4 / −27.4 | 61.2 / −23.2 | −43.6 | −35.6 | 0.69 + 4.83 + 0.00 | −1.34 |
| + hard anodized ends | 41.8 / −13.6 | 41.8 / −23.3 | 60.9 / −19.6 | −40.9 | −33.6 | 0.53 + 4.22 + 0.00 | −0.58 |
| + 75 % cells, rest silver Teflon | 28.8 / −20.5 | 28.5 / −29.6 | 49.0 / −25.3 | −45.6 | −38.6 | 0.66 + 4.82 + 0.00 | −2.74 |
| + payload in foil, mount 0.1 W/K | 35.1 / −17.7 | 37.6 / −22.5 | 49.8 / −26.7 | −49.9 | −41.9 | 0.96 + 0.90 + 0.43 | +0.28 |
| + 4 mm panels, edge contacts × 4 | 35.1 / −17.7 | 37.3 / −21.8 | 48.9 / −21.1 | −36.7 | −34.8 | 1.06 + 1.01 + 0.00 | +0.32 |

The Teflon buys the hot margin, and the insulated payload gives back a part of it,
because the payload then no longer cools the stack. Without heaters the battery is
hardly warmer than in the baseline when cold. What changed is that the heaters
became small enough for the cells.

**Heaters.**

| Heater | Demand (W) | Range (W) | Installed (W) | Duty | Duty with the range |
|---|---:|---:|---:|---:|---:|
| battery | 1.06 | 0.54 | 2.5 | 0.42 | 0.64 |
| payload | 1.01 | 1.36 | 2.5 | 0.40 | 0.95 |
| transceiver | 0.00 | 0.12 | 0.5 | 0.00 | 0.25 |

**One fault at a time** in the hottest and the coldest operating orbit, °C and W:

| Orbit | Fault | Battery | Payload | Transceiver | Average heater power |
|---|---|---:|---:|---:|---:|
| hot operating | no fault | 34.7 to 35.1 | 36.1 to 37.3 | 28.0 to 29.8 | 0.00 + 0.00 + 0.00 |
| hot operating | battery stuck on, without cutoff | 59.1 to 59.6 | 47.7 to 48.9 | 32.3 to 33.9 | 2.50 + 0.00 + 0.00 |
| hot operating | battery stuck on, with cutoff | 34.7 to 35.1 | 36.1 to 37.3 | 28.0 to 29.8 | 0.00 + 0.00 + 0.00 |
| hot operating | payload stuck on, without cutoff | 46.5 to 46.9 | 52.7 to 53.9 | 30.7 to 32.3 | 0.00 + 2.50 + 0.00 |
| cold operating | no fault | 1.8 to 5.1 | −8.2 to −3.7 | −17.6 to −5.9 | 1.11 + 0.96 + 0.00 |
| cold operating | battery stuck off | −8.5 to −6.4 | −8.3 to −4.8 | −18.1 to −7.4 | 0.00 + 1.61 + 0.08 |
| cold operating | battery stuck on, without cutoff | 14.6 to 16.6 | −7.7 to −3.0 | −15.1 to −4.6 | 2.50 + 0.00 + 0.00 |
| cold operating | battery stuck on, with cutoff | 5.7 to 8.2 | −8.1 to −3.2 | −16.9 to −5.5 | 1.48 + 0.73 + 0.00 |
| cold operating | payload stuck off | 1.6 to 5.3 | −13.3 to −8.2 | −18.0 to −6.2 | 1.50 + 0.00 + 0.00 |
| cold operating | payload stuck on, without cutoff | the cells cannot deliver this |  |  |  |
| cold operating | payload stuck on, with cutoff | 1.8 to 5.4 | −4.2 to −1.6 | −17.1 to −5.8 | 0.91 + 1.48 + 0.00 |

- Without the cutoff a battery heater stuck on takes the battery to 59.6 °C, and one
  stuck on the payload exceeds what the cells deliver in the cold orbit. With the
  cutoff the first changes nothing in the hot orbit, because the switch stays open
  there. The second leaves both units in their limits.
- A battery heater stuck off leaves the battery at −8.5 °C. It must not be charged
  then. A second heater circuit or a charger that refuses to charge below 0 °C has
  to cover this fault. The model has neither.

**Requirements.** The table of D-043 for the selected design with its heaters
(°C, K). The lower limit of a unit with a heater has no allowance in kelvin,
because a thermostat answers a colder unit with more power. The range of the demand
above takes its place:

| Limit | Reached | Margin | δ | Left | Numerical error | Verdict |
|---|---:|---:|---:|---:|---:|---|
| battery ≤ 45 | 35.1 | +9.9 | 7.3 | +2.6 | 0.01 | pass |
| battery ≥ 0 | 1.8 | +1.8 | heater | +1.8 | 0.07 | pass |
| payload ≤ 50 | 37.3 | +12.7 | 8.2 | +4.5 | 0.01 | pass |
| payload ≥ −10 | −8.2 | +1.8 | heater | +1.8 | 0.05 | pass |
| computer ≤ 65 | 37.7 | +27.3 | 6.0 | +21.3 | 0.02 | pass |
| computer ≥ −25 | −9.7 | +15.3 | 4.6 | +10.7 | 0.18 | pass |
| transceiver ≤ 60 | 49.0 | +11.0 | 7.2 | +3.9 | 0.04 | pass |
| transceiver ≥ −20 | −17.0 | +3.0 | heater | +3.0 | 0.26 | pass |
| magnetorquer board ≤ 70 | 32.6 | +37.4 | 6.2 | +31.2 | 0.07 | pass |
| magnetorquer board ≥ −40 | −25.6 | +14.4 | 4.1 | +10.3 | 0.22 | pass |
| long faces (+y) ≤ 80 | 32.9 | +47.1 | 7.4 | +39.7 | 0.04 | pass |
| long faces (+z) ≥ −40 | −35.5 | +4.5 | 3.2 | +1.3 | 0.22 | pass |
| end faces (−x) ≤ 80 | 29.4 | +50.6 | 6.1 | +44.5 | 0.17 | pass |
| end faces (+x) ≥ −40 | −32.5 | +7.5 | 3.3 | +4.1 | 0.14 | pass |
| survival, battery ≤ 60 | 27.6 | +32.4 | 7.1 | +25.3 | 0.01 | not assessed |
| survival, battery ≥ −20 | 1.7 | +21.7 | heater | +21.7 | 0.63 | not assessed |
| survival, payload ≤ 75 | 26.5 | +48.5 | 7.1 | +41.5 | 0.00 | not assessed |
| survival, payload ≥ −10 | −8.2 | +1.8 | heater | +1.8 | 0.71 | not assessed |

**All operating limits hold.** Those without a heater hold with their allowance.
Two things remain open:

1. *Power over the full range.* With nominal inputs the cells have 0.32 W left. Over
   the ranges of all inputs the demand can be 1.31 W higher, and then 0.99 W are
   missing. The three lower limits that a heater holds are therefore met with
   nominal inputs only. The payload heater would also run at a duty of 0.95 instead
   of at most 0.70. The largest input is the resistance of the stack mounts, now
   mainly the 0.1 W/K of the payload: half of it costs 1.15 W. That joint is the
   first thing to design and measure.
2. *Survival with an end at the Sun.* The long faces then look away from the Sun and
   the cells live on reflected light: 1.20 W in the orbit that sets the coldest
   battery, 0.59 W of it for the load. The heaters need more than that already in the
   milder nadir orbit. Without heaters the battery falls to −43 °C and the payload to
   −46 °C. None of the changes above closes this gap. Safe mode must not hold an end
   at the Sun. The survival limits are "not assessed", because this attitude is part
   of them.

**Case list of the selected design.** `python examples/cubesat_design.py --cases`,
heaters off, 2594 orbits, estimated time-step error 0.24 K:

| Part | Hottest operating | Coldest operating | Hottest survival | Coldest survival |
|---|---:|---:|---:|---:|
| end faces | 29.4 | −34.8 | 30.1 | −53.3 |
| long faces | 32.9 | −36.7 | 36.7 | −54.0 |
| payload | 37.3 | −21.8 | 26.4 | −45.8 |
| computer | 37.7 | −20.1 | 31.9 | −43.6 |
| transceiver | 48.9 | −21.7 | 31.3 | −47.0 |
| magnetorquer board | 32.6 | −27.2 | 30.7 | −51.4 |
| battery | 35.1 | −17.7 | 27.6 | −43.4 |

Nadir pointing sets every operating value of this design too, at the same β. The
orbits of the requirement table are taken from here.

**Alternatives.**

- *White paint instead of silver Teflon.* The same principle with α = 0.26. It needs
  33 % instead of 25 % without cells for the same mean α.
- *More cells and no Teflon.* More power, but with the insulated payload the
  battery then reaches 47.7 °C and the transceiver 62.1 °C, both above their limits.
- *Louvres, heat switches, phase change material.* They break the link between hot and
  cold that a coating has. They are out of proportion for this size and need
  models of their own.
- *An optimiser.* It would use the freedom of the assumed values, such as a mount of
  0.1 W/K, more than the physics. The combination was found by hand, and another one
  may be better. The steps above can be followed one by one.
- *Lower the payload limit to −20 °C.* It would make the payload heater unnecessary:
  with that heater off the payload stays above −13.3 °C. The limit is arbitrary at
  its source (D-046), so this is a question to the owner of a real payload.

**Checks.** A separately written network with its own rays, its own matrices and a
second-order time integration agrees within 0.03 K at every node in the 12 nadir and
long-edge orbits used above, with the heaters as constant heat. It takes the
external loads from this package. Tests check that each design differs from the
baseline only where it should, that the demand holds the units at their temperature
and that the orbits are still extremes.

**Limits.**

- Coating values are those of new material. Coatings darken in orbit, which costs
  hot margin. Kauder lists A276 paint on a composite with α = 0.53 after 1500
  equivalent sun hours. For the Teflon the table has no aged value. The
  allowance covers α up to 0.16.
- Foil tape with ε = 0.03 on a whole unit is ideal. Cables, connectors and seams
  raise it.
- The payload has 0.1 W/K including its cables. This has to be designed and measured.
- A payload camera or antenna needs an opening. The model has none.
- 4 mm panels add 0.88 kg of aluminium for thermal reasons alone. The panels of
  ISISPACE are typically 1.2 to 2.0 mm thick, so these would be a custom part.
- The network is that of D-044 with all its assumptions.

## D-048 Warnings for inputs in a likely wrong unit

Date: 2026-12-23.

**Question.** Some mistakes give a result without any complaint: 25 for 25 °C, an
area in cm², an inclination in radians, a surface that is added twice or not at
all. What should the package do?

**Decision.** It warns with an `InputWarning` and goes on. The message names the
input, shows what the number would mean in the other unit and points at the line of
the user.

| Mistake | Warns if | Usual values that stay silent |
|---|---|---|
| Celsius for kelvin | below 70 K: T0, boundaries, limits, switching temperatures | 77 K of a shroud with liquid nitrogen |
| same, at a boundary | above 5 K and below 70 K | deep space 2.7 K, liquid helium 4.2 K |
| cm² for m² | above 10 m² | the faces and panels of small satellites |
| radians for degrees | inclination above 0 and up to π degrees | 0° itself |
| surface added twice | an equal surface was already added to this model | the same surface in another model |
| surface never added | a node takes orbital loads and has no radiative link to a boundary | a surface with ε = 0 |

The results of such mistakes can look right. A plate with 340 m² instead of 340 cm²
absorbs and emits 10⁴ times too much, so its equilibrium temperature stays the
same. A lower limit of 0 K instead of 0 °C can never fail.

**Alternatives.**

- *An error.* A detector at 40 K, a deployable array of 20 m² and an orbit at 2°
  inclination are legitimate. An error would lock them out.
- *Units in the input* (a library such as Pint). It would prevent the whole class
  of mistakes, but every number of every model would have to carry a unit.
- *A switch per model.* The standard library has one already:
  `warnings.filterwarnings("ignore", category=InputWarning)`.
- *Warn if only a part of a node's surfaces was added.* A surface that sees another
  part of the spacecraft gets a smaller link by hand. That is no mistake.

**Limits.** 85 °C entered as 85 K, 8 cm² entered as 8 m² and a beta angle in
radians pass without a warning. The test suite turns every `InputWarning` into an
error, and only its tests near 0 K have to silence it.

## D-049 Periodic state by Newton's method

Date: 2026-12-23.

**Question.** Hot and cold cases describe an orbit that repeats itself. Repeating it
in the simulation until nothing changes takes many orbits for a slow node, and it
stops too early (D-038). How do we get the repeating orbit directly?

**Physics.** Let Φ be the solver over one cycle, from the temperatures at its start to
those at its end. The periodic state is the start with Φ(T₀) = T₀. Close to it, an
error e of the start leaves M e after one cycle, where M is the product of the
linearised time steps. Hence

```math
(I - M)\,e = \Phi(T_0) - T_0, \qquad T_0 \leftarrow T_0 + e
```

which is Newton's method. D-038 already computes this e as `periodic_error`. For a
network without radiation one correction is exact. With radiation the error falls
quadratically.

**Decision.** `solve_periodic(model, case, dt, loads, tol=1e-4)` runs one cycle,
corrects its start and repeats until the estimated distance is below `tol` at every
node. It returns that cycle as a `MissionResult`.

- *First guess.* The steady state for loads and boundaries averaged over the cycle.
  The initial temperatures of the model do not influence the result.
- *Stop rule.* The estimated distance from the periodic state, not the change over
  a cycle.
- *Thermostats are left out.* Their switching jumps and may never repeat (D-039).
  Start `solve_mission` from the periodic state and average over cycles.
- *Requirements.* `assess` accepts two such runs with different steps, although each
  starts in its own periodic state. One cycle each is then enough.

**Result.** V-31 has two plates that only radiate, with time constants of about half
an orbit and ten orbits. Newton needs four cycles. Repetition from 290 K until the change per orbit
is below 0.01 K takes 48 cycles and is then still 0.09 K away.

**Alternatives.**

- *Repeat and extrapolate* (Aitken). Handles one slow mode, not several.
- *Average the loads over the orbit.* That is the first guess here. It has no swing.
- *Fewer cycles by a smaller heat capacity.* A trick for the steady state. It
  changes the swing.
- *Use it in the 3U sweeps too.* They start from the averaged loads as well and need
  only five or six orbits, so little time would be saved. The mission solver places
  its steps on the eclipse edges, which changes the second decimal of the extremes.
  All published tables would have to be computed again. They keep their own loop.

**Limits.** Each cycle needs one more matrix solution per time step. The method finds
one periodic state. A network with positive conductances and radiation has only one,
since every step damps differences. The result still has the first-order error of the
time step.

## D-050 Review report of the 3U example

Date: 2026-12-23.

**Question.** The results of the 3U example are spread over several scripts and
decisions. What does a reviewer with ten minutes get, and how can a doubtful number be
checked?

**Decision.** `examples/cubesat_report.py` writes one folder,
[`examples/reports/cubesat_3u`](examples/reports/cubesat_3u/report.md), which is part
of the repository.

- *Two pages.* `report.md` has one section per question of a review: What
  temperatures will the equipment reach? How uncertain is that? What should change?
  Are the requirements met? Can the result be defended? The open points come first.
  `assumptions.md` gives what every assumption is worth in kelvin and watts, with its
  sign, and lists those without a number.
- *The numbers.* Requirements, temperatures, assumptions, random draws and inputs as
  CSV, settings and versions as JSON.
- *Pages come from the files.* The script first saves the numbers, then reads them
  back to write the pages. No number on a page is typed in, and a test compares the
  stored pages with the files next to them.
- *Another run has to agree.* `--check` computes everything again. Verdicts, names
  and the number of rows have to be the same and every number within 0.001 K or W.
  The CI does this on another machine.

**Result.** Besides the 17 input ranges the report puts a number on three choices of
the model, which were only described so far:

| Choice | Alternative | Effect on the selected design |
|---|---|---|
| Tabulated normal emittance for the whole hemisphere (D-020) | 5 % lower on the outer coatings | battery, transceiver and long faces 2.4 to 2.8 K warmer, 0.30 W less heat |
| Environment averaged over the time just below the time constant (D-017) | next longer averaging time | transceiver 1.8 K cooler, 0.44 W less heat |
| Transmits all the time (D-044) | ten minutes per orbit | transceiver 1.3 K cooler |

The first one matters. For non-conductors the hemispherical emittance is 0.95 to 0.97
of the normal one ([Electronics Cooling, November 2008](https://www.electronics-cooling.com/2008/11/emissivity-in-practical-numerical-modeling/)),
so the model radiates a little too well. That is on the safe side in the cold case. In
the hot case the battery would be 2.8 K hotter, and only 2.6 K are left after the
allowance. The range of ±0.03 on every emittance (D-042) covers part of the same
error, so the two do not simply add up. The verdict stays "pass" and the report lists
this as an open point.

**Alternatives.**

- *HTML or PDF.* Looks better when printed. Markdown opens on GitHub, shows every
  change line by line and needs no further package.
- *A report function in the package.* The questions are general, the tables are not:
  parts, orbits and heaters differ in every project. One example is too little to know
  what they have in common.
- *Only the script, no stored report.* Then nobody can read the result without a six
  minute run, and there is nothing to compare a second run with.
- *Equal files instead of a tolerance.* The last digits depend on the processor and
  the version of NumPy.

**Limits.** A second run shows that the numbers can be reproduced, not that they are
right. That rests on [VALIDATION.md](VALIDATION.md), and no hardware is among the
cases. If the design, its data or a deciding number of the power balance changes, a
test asks for a new report. Smaller changes of the code show only in `--check`.
Every part is judged in the environment averaged over its own time constant. In the
environment of the battery other parts get up to 0.6 K colder than that. The report
says so, and no verdict depends on it.

**Amendment (2026-12-23).** The report was checked against the evidence that a review
asks for under each of its five questions. Added:

| Question | Added |
|---|---|
| Temperatures | minutes after orbit noon of every extreme, environment and β of the orbits that set them, which orbits are left out as start-up |
| Uncertainty | a 95 % interval of the 95th percentile from the ranks of the draws: 40.3 to 42.0 °C for the hot battery with 256 draws |
| What to change | the average heat into every node by path (`heat.csv`) |
| Can it be defended | units of all inputs, the largest imbalance of a node |

The heat paths show where the heater power goes. In the cold case the battery heater
delivers 1.11 W on average, and 0.76 W of what leaves the battery does so by radiation to
its two neighbours, 0.48 W through its mounts.

The 3U example keeps the normal emittances of the tables for now. Hemispherical ones would
change every published table of the example. The open point stays in the report.

**Later change.** D-052 converts them. The numbers above are those of the first report.

## D-051 Run times and the size of a model

Date: 2026-12-23.

**Question.** Is one orbit solved in seconds, as the README promises, and up to how many
nodes?

**Decision.** `experiments/benchmark.py` times two cases with 360 steps per orbit: the 3U
example, and a plate of n × n nodes that radiates to space on both sides. The solver keeps
its dense matrices.

**Result.** Intel Xeon at 2.3 GHz with two cores, Python 3.13, NumPy 2.5. Two runs of the
script differed by up to 1.6 times for the short cases, hence one digit.

| Case | Nodes | Time |
|---|---:|---:|
| 3U, steady state | 12 | 0.4 ms |
| 3U, one orbit | 12 | 0.04 s |
| 3U, repeating orbit (`solve_periodic`) | 12 | 0.13 s |
| 3U, orbital loads of its six faces | – | 0.2 s |
| Plate, one orbit | 100 | 0.2 s |
| Plate, one orbit | 225 | 0.9 s |
| Plate, one orbit | 400 | 3 s |
| Plate, one orbit | 900 | 25 s |

Every Newton step solves a full linear system. From 400 to 900 nodes the time grows with
the power 2.6 of the number of nodes, close to the cube of a dense solution.

**Alternatives.**

- *Sparse matrices.* The plate has fewer than three links per node, so they would pay off
  from a few hundred nodes on. Small satellites and electronics boxes with one node per
  part stay far below that, and an enclosure links every surface with every other.
- *Time limits in the tests.* They would depend on the machine and fail at random.

**Later change.** Since D-053 the 3U example has 13 nodes. The times stay within the scatter.

**Limits.** The times belong to one machine. They say nothing about how long it takes to
build a model, which depends on the user and has not been measured.

## D-052 Hemispherical emissivity

Date: 2026-12-23.

**Later change.** The conversion stays. The tables of the 3U example below have no losses
between cells and loads and an older selected design. D-053 has the current ones and closes
the hot battery, which is left open here.

**Question.** The coating tables of the 3U example list the emissivity normal to the
surface. The network needs the average over all directions. How large is the difference,
and where does the conversion come from?

**Physics.** With θ the angle to the normal,

```math
\varepsilon = 2\int_0^{\pi/2}\varepsilon(\theta)\cos\theta\,\sin\theta\,d\theta.
```

At grazing angles a non-metal reflects more, so ε is below the normal value ε_n (above
about ε_n = 0.6). A bare metal emits more there, and ε is above ε_n. For a smooth, opaque
surface ε(θ) follows from Fresnel's equations and the refractive index m, and m from ε_n.
Non-metals have a real m. For metals m = n + in, the infrared limit of a good conductor.

**Decision.**

1. `hemispherical_emissivity(normal, metal=False)` in the package. Whoever reads a
   coating table needs it. It accepts ε_n ≥ 0.4 for non-metals and ≤ 0.4 for metals, the
   ranges of the published curves, and asks for the other setting outside of them.
2. The 3U example converts every coating taken from Kauder: outside, interior and foil.

| Coating | ε_n | ε |
|---|---:|---:|
| solar cells | 0.82 | 0.781 |
| clear anodize | 0.67 | 0.658 |
| black and hard anodize | 0.86 | 0.815 |
| white paint A276 | 0.88 | 0.832 |
| silver coated Teflon, 5 mil | 0.81 | 0.773 |
| Alodyne, metal | 0.14 | 0.165 |
| aluminium foil tape, metal | 0.03 | 0.038 |

3. The boards keep 0.90. The AFRL guide does not say which value it lists. If it is the
   normal one, the transceiver gets 0.5 K hotter. The report lists this.
4. The ranges stay at ±0.03 around the new values (D-042).

**Evidence for the conversion.**

- It follows Kauder's own curves (NASA/TP-2005-212792, figures 1.1-5 and 1.1-6) within
  0.001 for non-metals and 0.002 for metals. The curves were digitized from the figures.
- The integral agrees with a closed form to 1e-12 (V-32).
- J. B. Heaney (NASA GSFC, January 1974, [NTRS 19740009173](https://ntrs.nasa.gov/citations/19740009173))
  gives 0.805 ± 0.010 near the normal and 0.76 from calorimetry for 5 mil silver coated
  Teflon. The conversion gives 0.769 (V-32b). For evaporated Inconel with 0.030 the report
  uses a factor of 1.28 from Jakob's textbook, the same as here.

**Result.** The outside emits less, so everything gets warmer. In °C and W, before and
after:

| | Selected before | Selected after | Baseline before | Baseline after |
|---|---:|---:|---:|---:|
| battery, hottest | 35.1 | 37.8 | 41.8 | 44.8 |
| transceiver, hottest | 49.0 | 51.9 | 61.2 | 64.1 |
| payload, hottest | 37.3 | 39.9 | 41.4 | 44.2 |
| long faces, coldest | −35.5 | −33.3 | −43.7 | −41.7 |
| battery, coldest | 1.8, heater | 1.9, heater | −18.5 | −16.4 |
| heat for the cold units | 2.07 | 1.77 | 5.52 | 4.96 |
| power left | +0.32 | +0.58 | −1.34 | −0.82 |

An estimate with one node and the mean absorbed heat of the hot operating orbit gives
+2.8 K for both designs. The network gives +2.7 K and +2.9 K there
(`tests/test_cubesat_design.py`).

*Selected design.* 21 of 22 operating limits still pass. The hot battery does not: it has
7.2 K to its limit, and the ranges of the inputs are worth 7.4 K. The verdict is "fail
with allowance". Over the full ranges the heaters now need 0.67 W more than the cells
deliver instead of 0.99 W. The transceiver no longer needs its heater, not even over
the ranges. The battery is left open here, because the work on the power balance will
change the outer surface again.

*Baseline.* `python examples/cubesat_requirements.py`:

| Limit | Reached | Margin | δ | Left | Numerical error | Verdict | Before (D-046) |
|---|---:|---:|---:|---:|---:|---|---|
| battery ≤ 45 | 44.8 | +0.2 | 7.3 | −7.1 | 0.03 | fail with allowance | same |
| battery ≥ 0 | −16.4 | −16.4 | 5.1 | −21.5 | 0.14 | fail | same |
| payload ≤ 50 | 44.2 | +5.8 | 7.5 | −1.7 | 0.07 | fail with allowance | pass |
| payload ≥ −10 | −25.1 | −15.1 | 5.1 | −20.2 | 0.23 | fail | same |
| computer ≤ 65 | 52.4 | +12.6 | 7.3 | +5.3 | 0.03 | pass | same |
| computer ≥ −25 | −20.2 | +4.8 | 4.4 | +0.5 | 0.11 | pass | fail with allowance |
| transceiver ≤ 60 | 64.1 | −4.1 | 7.9 | −12.0 | 0.07 | fail | same |
| transceiver ≥ −20 | −21.5 | −1.5 | 4.0 | −5.4 | 0.21 | fail | same |
| magnetorquer board ≤ 70 | 49.5 | +20.5 | 7.5 | +13.0 | 0.10 | pass | same |
| magnetorquer board ≥ −40 | −27.0 | +13.0 | 4.0 | +9.0 | 0.31 | pass | same |
| long faces ≤ 80 (+y) | 63.8 | +16.2 | 10.6 | +5.6 | 0.15 | pass | same |
| long faces ≥ −40 (+z) | −41.7 | −1.7 | 3.8 | −5.5 | 0.76 | fail | same |
| end faces ≤ 80 (−x) | 42.9 | +37.1 | 7.1 | +29.9 | 0.11 | pass | same |
| end faces ≥ −40 (+x) | −33.6 | +6.4 | 4.1 | +2.4 | 0.49 | pass | unresolved |
| survival, battery ≤ 60 | 47.2 | +12.8 | 8.4 | +4.4 | 0.02 | pass | same |
| survival, battery ≥ −20 | −53.9 | −33.9 | 4.2 | −38.0 | 0.03 | fail | same |
| survival, payload ≤ 75 | 47.3 | +27.7 | 8.4 | +19.3 | 0.02 | pass | same |
| survival, payload ≥ −10 | −58.1 | −48.1 | 4.1 | −52.2 | 0.05 | fail | same |

The faces ±y now fail with the allowance only. They were beyond −40 °C before.

*Orbits that set the envelope.* Both case lists were run again (3510 and 2555 orbits). In
the baseline the coldest magnetorquer board now comes from `cold_combined` instead of
`cold_olr`, and two survival orbits moved by 0.1° in β. Without this the requirement
would have been checked 0.2 K too warm. A test that varies the environment of every
deciding orbit found it.

**Tables of D-044, D-046 and D-047 again.** Same scripts, new emissivities. °C, hottest /
coldest where two values stand together.

*One node against four units* (D-044), `python examples/cubesat_boards.py`, 0.04 W/K:

| Mode | Single node | Payload | Computer | Transceiver | Magnetorquer | Battery, before / after |
|---|---:|---:|---:|---:|---:|---:|
| hot operating | 50.5 | 50.2 | 52.6 | 53.1 | 50.8 | 50.6 / 51.6 |
| hot transmit | 52.2 | 47.3 | 57.4 | 68.7 | 55.0 | 52.4 / 52.7 |
| cold operating | −23.8 | −25.9 | −19.9 | −21.6 | −27.4 | −16.8 / −16.3 |
| cold survival | −54.7 | −58.1 | −53.4 | −55.1 | −57.1 | −52.4 / −53.8 |

While transmitting the average hides 16.5 K, before 16.4 K. With 0.01 to 0.2 W/K between
the boards the transceiver goes from 72.0 to 61.2 °C.

*Case lists* (D-046, D-047), heaters off:

| Part | Baseline: operating | survival | Selected: operating | survival |
|---|---:|---:|---:|---:|
| end faces | 42.9 / −33.5 | 47.6 / −62.6 | 32.1 / −32.4 | 32.9 / −51.5 |
| long faces | 63.7 / −41.6 | 66.6 / −65.9 | 35.6 / −34.3 | 39.6 / −52.4 |
| payload | 44.2 / −25.1 | 47.3 / −58.1 | 39.9 / −19.6 | 29.4 / −44.0 |
| computer | 52.4 / −20.1 | 51.4 / −53.3 | 40.7 / −17.9 | 34.8 / −41.9 |
| transceiver | 64.1 / −21.4 | 50.8 / −56.4 | 51.9 / −19.4 | 34.1 / −45.4 |
| magnetorquer board | 49.4 / −26.9 | 49.3 / −60.8 | 35.5 / −25.1 | 33.5 / −49.6 |
| battery | 44.8 / −16.3 | 47.2 / −53.9 | 37.8 / −15.4 | 30.6 / −41.6 |

*Nadir sweep and heater with one node for the electronics* (D-041), `cubesat_3u.py` and
`cubesat_heater.py`: battery 41.3 / −15.3, electronics 43.6 / −23.6. The 3.0 W heater needs
2.4 Wh per orbit in the cold case. Stuck on, it takes the hot battery to 61 °C.

*Uncertainty of the baseline* (D-042, D-044), `--samples 256 --seed 817`, nadir pointing when
operating, zero failures:

| Case | Node | Nominal | Range shifts combined (K) | Sample std (K) | P05 / P50 / P95 |
|---|---|---:|---:|---:|---|
| hot transmit, maximum | battery | 44.8 | 7.3 | 3.96 | 38.9 / 45.6 / 51.3 |
| hot transmit, maximum | transceiver | 61.8 | 8.1 | 4.30 | 55.0 / 62.7 / 68.9 |
| cold operating, minimum | battery | −16.4 | 5.2 | 2.65 | −20.5 / −16.2 / −11.8 |
| cold operating, minimum | magnetorquer board | −27.5 | 4.4 | 2.25 | −30.9 / −27.4 / −23.8 |
| cold survival, minimum | battery | −53.9 | 4.2 | 2.35 | −57.7 / −53.9 / −49.9 |
| cold survival, minimum | payload | −58.1 | 3.9 | 2.20 | −61.8 / −58.2 / −54.7 |

*One change at a time* (D-047), `python examples/cubesat_design.py`:

| Design | Battery | Payload | Transceiver | Long faces, cold | End faces, cold | Heat: battery + payload + transceiver (W) | Power left (W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 44.8 / −16.3 | 44.2 / −25.1 | 64.1 / −20.7 | −41.6 | −33.5 | 0.64 + 4.32 + 0.00 | −0.82 |
| 55 % cells, rest white paint | 23.7 / −28.8 | 22.6 / −36.8 | 44.9 / −31.2 | −50.9 | −43.2 | 0.81 + 5.26 + 0.00 | −4.64 |
| 75 % cells, rest silver Teflon | 31.0 / −24.4 | 30.1 / −32.5 | 51.5 / −27.3 | −47.2 | −39.4 | 0.77 + 4.97 + 0.00 | −3.03 |
| hard anodized ends | 45.1 / −11.1 | 44.9 / −20.6 | 64.1 / −16.7 | −38.6 | −31.1 | 0.46 + 3.57 + 0.00 | +0.03 |
| bright interior | 52.0 / −12.4 | 46.7 / −21.1 | 76.8 / −11.9 | −45.4 | −33.6 | 0.35 + 2.27 + 0.00 | +1.28 |
| battery in foil | 46.4 / −13.3 | 44.2 / −25.6 | 64.7 / −21.1 | −41.5 | −33.4 | 0.15 + 4.79 + 0.00 | −0.79 |
| payload in foil, mount 0.1 W/K | 51.2 / −12.8 | 52.0 / −18.9 | 65.0 / −22.6 | −46.0 | −37.4 | 0.88 + 0.61 + 0.06 | +2.21 |
| transceiver strap 0.3 W/K | 43.0 / −18.1 | 44.0 / −25.5 | 53.0 / −33.0 | −40.7 | −34.5 | 0.64 + 3.42 + 2.33 | −1.99 |
| edge contacts × 4 | 45.1 / −16.6 | 44.5 / −25.5 | 64.2 / −21.1 | −40.0 | −34.5 | 0.62 + 4.60 + 0.00 | −1.06 |
| 4 mm panels | 44.8 / −14.9 | 43.9 / −21.3 | 63.2 / −15.1 | −31.8 | −26.0 | 0.74 + 3.86 + 0.00 | −0.49 |

In the row with the payload in foil the battery's time constant falls from 1818 to 1793 s,
and the environment averaged over 896 instead of 1800 s takes over. In the same
environment the battery would be at 50.3 °C, 2.6 K more than before.

*Added up to the selected design:*

| Design | Battery | Payload | Transceiver | Long faces, cold | End faces, cold | Heat: battery + payload + transceiver (W) | Power left (W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 44.8 / −16.3 | 44.2 / −25.1 | 64.1 / −20.7 | −41.6 | −33.5 | 0.64 + 4.32 + 0.00 | −0.82 |
| + hard anodized ends | 45.1 / −11.1 | 44.9 / −20.6 | 64.1 / −16.7 | −38.6 | −31.1 | 0.46 + 3.57 + 0.00 | +0.03 |
| + 75 % cells, rest silver Teflon | 31.8 / −18.2 | 31.4 / −27.1 | 51.9 / −22.6 | −43.5 | −36.3 | 0.60 + 4.24 + 0.00 | −2.16 |
| + payload in foil, mount 0.1 W/K | 37.8 / −15.4 | 40.2 / −20.2 | 52.8 / −24.1 | −47.6 | −39.6 | 0.91 + 0.73 + 0.18 | +0.68 |
| + 4 mm panels, edge contacts × 4 | 37.8 / −15.4 | 39.9 / −19.6 | 51.9 / −18.5 | −34.3 | −32.4 | 0.98 + 0.79 + 0.00 | +0.58 |

*Its heaters:*

| Heater | Demand (W) | Range (W) | Installed (W) | Duty | Duty with the range |
|---|---:|---:|---:|---:|---:|
| battery | 0.98 | 0.51 | 2.5 | 0.39 | 0.60 |
| payload | 0.79 | 1.32 | 2.5 | 0.31 | 0.84 |
| transceiver | 0.00 | 0.00 | 0.5 | 0.00 | 0.00 |

*One heater fault at a time:*

| Orbit | Fault | Battery | Payload | Transceiver | Average heater power |
|---|---|---:|---:|---:|---:|
| hot operating | no fault | 37.4 to 37.8 | 38.6 to 39.9 | 30.9 to 32.7 | 0.00 + 0.00 + 0.00 |
| hot operating | battery stuck on, without cutoff | 61.5 to 62.0 | 50.2 to 51.4 | 35.3 to 36.9 | 2.50 + 0.00 + 0.00 |
| hot operating | battery stuck on, with cutoff | 37.4 to 37.8 | 38.6 to 39.9 | 30.9 to 32.7 | 0.00 + 0.00 + 0.00 |
| hot operating | payload stuck on, without cutoff | 49.0 to 49.5 | 55.0 to 56.2 | 33.7 to 35.3 | 0.00 + 2.50 + 0.00 |
| cold operating | no fault | 1.9 to 5.1 | −8.0 to −3.3 | −15.6 to −4.0 | 1.01 + 0.78 + 0.00 |
| cold operating | battery stuck off | −7.7 to −5.5 | −8.1 to −4.4 | −17.3 to −5.3 | 0.00 + 1.39 + 0.00 |
| cold operating | battery stuck on, without cutoff | 16.6 to 18.6 | −5.5 to −0.8 | −12.5 to −2.2 | 2.50 + 0.00 + 0.00 |
| cold operating | battery stuck on, with cutoff | 5.7 to 8.2 | −8.1 to −2.6 | −14.9 to −3.5 | 1.38 + 0.57 + 0.00 |
| cold operating | payload stuck off | 1.7 to 5.2 | −12.0 to −6.9 | −15.9 to −4.2 | 1.33 + 0.00 + 0.00 |
| cold operating | payload stuck on, without cutoff | 1.9 to 5.4 | 1.2 to 6.2 | −14.2 to −3.3 | 0.28 + 2.50 + 0.00 |
| cold operating | payload stuck on, with cutoff | 1.8 to 5.3 | −4.1 to −1.3 | −15.2 to −3.8 | 0.80 + 1.31 + 0.00 |

The requirements of the selected design are in the
[report](examples/reports/cubesat_3u/report.md#4-are-the-requirements-met).

**What changes in the conclusions of D-047.** The order of the changes and the selected
design stay. These points are different:

- The baseline has 0.2 instead of 3 K to spare at the hot battery limit.
- Hard anodized ends no longer leave the hot orbit alone. The clear anodize hardly changes
  with the conversion (0.67 to 0.66), the hard one does (0.86 to 0.81). The battery gets
  0.4 K hotter, before 0.03 K. Alone this takes it to 45.1 °C, above the limit.
- A weak mount and foil cut the heat for the payload from 4.3 to 0.6 W, before from 4.8 to
  0.8 W.
- A payload heater stuck on without its cutoff can now be supplied in the cold orbit. The
  cutoff is still needed: in the hot orbit this fault takes the payload to 56 °C and the
  battery to 49.5 °C, both above their limits.
- Over the full ranges 0.67 W are missing, before 0.99 W. The stack mounts are still the largest
  input, with 1.12 W.
- With an end at the Sun in survival mode and without heaters the battery falls to −42 °C and
  the payload to −44 °C. That stays open.

**Close to a boundary.** The battery of the selected design has a time constant of 1830 s
(before 1858 s). Below 1800 s the rule of D-017 takes the environment averaged over 896 s.
The hot battery would then be 0.9 K hotter, with 6.2 K to its limit. A small change of the
design can cause this step, so the work on the power balance has to look at both.

**Alternatives.**

- *One factor for all non-metals.* A rule of thumb gives 0.95 to 0.97
  ([Electronics Cooling, November 2008](https://www.electronics-cooling.com/2008/11/emissivity-in-practical-numerical-modeling/)),
  without a source. For the clear anodize it is 1 to 3 % too low.
- *Measured hemispherical values for every coating.* Better where they exist. For one
  coating here a measurement was found, for the others none.
- *Keep the normal values and widen the ranges.* The error has a known sign. A range is
  for what is not known.
- *Change the design until the battery passes again.* It would be changed twice, here and
  for the power balance.

**Limits.**

- Real coatings are rough, or thin and partly transparent. For one coating the error was
  0.009. For paint, anodize and solar cells it is not known.
- The tables of D-020 and D-040 to D-047 stay as they were found on their dates. The current
  numbers are in this entry, in the [report](examples/reports/cubesat_3u/report.md) and in the
  README.
- The absorptivities of the tables are also measured close to the normal. Low Sun on
  the cells is not corrected. The range of ±0.10 on α covers it only roughly.
- With heaters two runs with different time steps switch at different times. For the
  computer in the cold orbit the difference between them went up from 0.2 to 2.1 K. It
  counts as numerical error, and no verdict depends on it.

## D-053 Power and survival of the 3U example

Date: 2026-12-24.

**Question.** D-052 left three points of the 3U example open: the hot battery, the power over
the ranges of the inputs, and survival with an end at the Sun. What closes them?

**Physics.** On orbit average the cells have to feed the loads and the heaters,

```math
\eta\,\overline{P}_\text{cells} \ge P_\text{loads} + \sum P_\text{heat},
```

where η is the share of the electricity that converters and wires pass on. The model had
η = 1. What gets lost is heat inside the spacecraft. In the cold it does the work of a
heater, so it costs little power. In the hot orbit it warms the battery. The review report
listed the missing losses as "too much power" only and missed that second part.

Power and the hot battery pull in opposite directions. More cells on the long faces and a
better insulated payload leave more power in the cold and make the battery hotter. Cells on
the ends do not: they get half as much sunlight in the hottest orbit (β = 70.2°) as in the
cold one (β = 0°).

**Decision.**

1. *Losses.* η = 0.80 with a range of 0.70 to 0.90 (`path_efficiency`). The heat goes to a
   power board of its own next to the battery. Its mass of 100 g is that of the GomSpace P31u
   (H. Kalita et al., IEEE Aerospace Conference 2020, p. 4). Its limits of −40 to +85 °C are
   those of the ISISPACE ICEPS2 board without its battery (data sheet, p. 7).
2. *Whole cells.* 75 % of a long face are 8.4 cells, so no real panel. Now a long face
   carries 7 cells and an end 2, the numbers of the EnduroSat panels for a 3U and a 1U.
3. *Coating.* Silver coated Teflon of 2 mil instead of 5 mil between the cells: 0.08 / 0.68
   instead of 0.08 / 0.81. It reflects the Sun as well and loses less heat in the cold.
4. *Payload mount.* Four titanium rods, 6 mm thick and 10 mm long, in series with the contacts:
   0.065 W/K. The resistance of a contact is known to ±50 %. That of a rod follows from its
   length and conductivity (NIST, Ti 6Al 4V), ±15 % assumed. In D-052 the mounts moved the
   heater demand by 1.1 W. Contacts and rods now move the power draw by 0.14 and 0.13 W.
5. *Rule for the payload.* Above |β| = 65° it runs for half of the time. That is 6.2 % of the
   time in this orbit, about 23 days per year. It may run in one block of half an orbit.
   The battery then gets 0.9 K hotter than with the heat spread evenly, which is still
   cooler than while transmitting.
6. *Two environments.* D-017 assigns an environment to a node by its time constant. Where the
   uncertainty of the time constant reaches over a tabulated time, both environments count
   and the worse value decides. The battery gets 896 and 1800 s. This costs about 1 K.
7. *Battery limits in survival mode.* An orbit can only repeat if the battery is charged on
   it. The charging limits of 0 to 45 °C hold there too, not the discharging limits of −20 to
   60 °C.
8. *An end at the Sun* is no longer an attitude that has to last. The cells then deliver up to
   2.6 W less than loads, heaters and losses need. A full battery of 45 Wh, the pack of
   the ISISPACE ICEPS2, bridges 17 hours, about 11 orbits.

**Sources of the losses.** B. Molton's thesis on KySat-2 (Morehead State University, 2013)
assumes 0.8 in the power budget (Table A.1). Its converters alone were measured at 0.69 and
0.76 for 0.1 A and at 0.86 and 0.89 for 1 A (Tables 4.1 and 4.2). F. Meijering's thesis
(TU Delft, 2024, p. 71) uses 0.9 for the converter between cells and battery. The product with
the values at 1 A is 0.77 to 0.80.

**Why an end at the Sun does not last.** A body that spins about its axis of least inertia
and dissipates energy leaves that spin and ends up spinning about the axis of largest inertia
(P. Likins, JPL TR 32-860, 1966, p. 4). For a 3U the axis of least inertia is the long one. In
the final spin the ends sweep past the Sun. How long the transition takes is not computed.
Cells on the ends cut the missing power but do not close it.

**Options.** `python examples/cubesat_design.py --options`: what is left in K after the
uncertainty allowance, and in W for the power. All with losses, heaters and the hottest
orbits of both operating attitudes:

| Option | Battery, hot | Payload, hot | Transceiver, hot | Long faces, cold | Ends, cold | Power (W) |
|---|---:|---:|---:|---:|---:|---:|
| D-052 design: 75 % cells, 5 mil, no cells on the ends | −5.8 | −0.8 | −4.2 | +4.1 | +7.0 | −0.41 |
| 7 cells per long face, 5 mil, rods of 8 mm | −0.9 | +3.6 | +2.1 | −0.1 | +2.5 | −0.36 |
| 7 cells per long face, 2 mil, rods of 10 mm | −4.6 | −0.8 | +0.1 | +1.6 | +3.5 | +0.09 |
| **the same with the rule for the payload** | +1.2 | +7.2 | +0.1 | +1.6 | +3.5 | +0.09 |
| 4 instead of 7 cells on +y and −y, 2 mil, rods of 14 mm, no rule | +4.0 | +7.3 | +10.1 | +1.0 | +2.4 | +0.21 |

The sides +y and −y get almost no sunlight in the cold orbit and most of it in the hot one, so
their cells mainly heat the battery. Four cells there leave more margin in the hot orbits and
more power, without the rule of point 5. The price: the payload can then not run all the time
near β = 0°, and only the faces with seven cells can point at the Sun. With seven cells on
every face all panels are the same and any of them can point there. A rule for 23 days a
year is the smaller price.

**Result.** Every published limit holds with its allowance: 24 operating limits and four in
survival mode, single nodes counted. The least is left at the transmitting transceiver, 0.1 K
after 7.9 K of allowance. The hot battery keeps 1.2 K after 8.4 K. The cells have 0.66 W
left where they are weakest, and 0.09 W over all input ranges. The verdicts are in the
[report](examples/reports/cubesat_3u/report.md#4-are-the-requirements-met), the orbits behind them
come from 2917 orbits of `python examples/cubesat_design.py --cases`. None of them lacks power.

An efficiency of 0.8 instead of 1 takes 0.3 W more from the cells in the cold orbit, because
the heaters then need 0.5 W less. While transmitting it makes the battery 8 K hotter.

**Current tables.** They replace those of D-044, D-046, D-047 and D-052. °C, hottest / coldest
where two values stand together.

*Baseline against the limits,* `python examples/cubesat_requirements.py`, the node with the
least margin of each part:

| Limit | Reached | Margin | δ | Left | Numerical error | Verdict |
|---|---:|---:|---:|---:|---:|---|
| battery ≤ 45 | 47.9 | −2.9 | 8.0 | −10.9 | 0.03 | fail |
| battery ≥ 0 | −14.6 | −14.6 | 5.6 | −20.2 | 0.14 | fail |
| payload ≤ 50 | 46.9 | +3.1 | 7.4 | −4.2 | 0.07 | fail with allowance |
| payload ≥ −10 | −25.5 | −15.5 | 4.5 | −20.0 | 0.19 | fail |
| power board ≤ 85 | 55.9 | +29.1 | 9.2 | +19.9 | 0.03 | pass |
| power board ≥ −40 | −16.5 | +23.5 | 6.1 | +17.4 | 0.11 | pass |
| computer ≤ 65 | 59.7 | +5.3 | 7.5 | −2.2 | 0.05 | fail with allowance |
| computer ≥ −25 | −17.1 | +7.9 | 4.7 | +3.2 | 0.18 | pass |
| transceiver ≤ 60 | 68.6 | −8.6 | 8.0 | −16.6 | 0.07 | fail |
| transceiver ≥ −20 | −18.7 | +1.3 | 4.3 | −3.0 | 0.22 | fail with allowance |
| magnetorquer board ≤ 70 | 50.9 | +19.1 | 7.6 | +11.5 | 0.09 | pass |
| magnetorquer board ≥ −40 | −25.7 | +14.3 | 4.2 | +10.1 | 0.30 | pass |
| long faces ≤ 80 (+y) | 63.2 | +16.8 | 10.6 | +6.2 | 0.15 | pass |
| long faces ≥ −40 (+z) | −40.9 | −0.9 | 3.8 | −4.7 | 0.74 | fail |
| end faces ≤ 80 (−x) | 43.3 | +36.7 | 7.1 | +29.6 | 0.11 | pass |
| end faces ≥ −40 (+x) | −32.6 | +7.4 | 4.1 | +3.3 | 0.50 | pass |
| survival, battery ≤ 45 | 48.0 | −3.0 | 8.4 | −11.4 | 0.02 | fail |
| survival, battery ≥ 0 | −19.5 | −19.5 | 5.1 | −24.6 | 0.16 | fail |
| survival, payload ≤ 75 | 48.9 | +26.1 | 8.2 | +17.8 | 0.02 | pass |
| survival, payload ≥ −10 | −28.0 | −18.0 | 4.5 | −22.4 | 0.20 | fail |

*One node against five units* (D-044), `python examples/cubesat_boards.py`, 0.04 W/K:

| Mode | Single node | Payload | Power board | Computer | Transceiver | Magnetorquer | Battery, before / after |
|---|---:|---:|---:|---:|---:|---:|---:|
| hot operating | 51.7 | 51.0 | 57.0 | 56.1 | 54.8 | 51.3 | 51.8 / 54.3 |
| hot transmit | 53.9 | 48.0 | 60.8 | 64.5 | 73.2 | 56.6 | 54.0 / 54.9 |
| cold operating | −22.5 | −25.4 | −16.1 | −17.0 | −18.9 | −26.1 | −15.7 / −14.6 |
| cold survival | −54.3 | −58.2 | −53.4 | −50.8 | −53.2 | −56.6 | −52.0 / −54.1 |

*Case lists* (D-046), heaters off:

| Part | Baseline: operating | survival | Selected: operating | survival |
|---|---:|---:|---:|---:|
| end faces | 43.3 / −32.5 | 47.6 / −37.4 | 25.8 / −34.5 | 26.7 / −36.1 |
| long faces | 63.2 / −40.8 | 66.6 / −43.3 | 28.8 / −35.7 | 32.2 / −37.2 |
| payload | 46.8 / −25.5 | 48.9 / −27.9 | 35.5 / −19.4 | 24.4 / −23.5 |
| power board | 55.8 / −16.5 | 51.2 / −23.1 | 41.4 / −15.7 | 28.4 / −23.1 |
| computer | 59.7 / −17.0 | 53.0 / −23.8 | 43.4 / −16.9 | 30.0 / −23.5 |
| transceiver | 68.6 / −18.7 | 51.3 / −28.1 | 52.0 / −18.9 | 28.3 / −27.3 |
| magnetorquer board | 50.9 / −25.6 | 49.2 / −33.2 | 31.7 / −26.0 | 27.3 / −31.8 |
| battery | 47.9 / −14.6 | 48.0 / −19.5 | 35.4 / −15.1 | 25.4 / −21.6 |

*Uncertainty of the baseline* (D-042), `--samples 256 --seed 817`, zero failures:

| Case | Node | Nominal | Range shifts combined (K) | Sample std (K) | P05 / P50 / P95 |
|---|---|---:|---:|---:|---|
| hot transmit, maximum | battery | 47.9 | 8.0 | 4.34 | 41.2 / 47.7 / 55.4 |
| hot transmit, maximum | transceiver | 67.1 | 8.2 | 4.43 | 60.1 / 66.9 / 73.9 |
| cold operating, minimum | battery | −14.6 | 5.6 | 2.95 | −19.5 / −15.2 / −9.6 |
| cold operating, minimum | magnetorquer board | −26.2 | 4.6 | 2.58 | −30.2 / −26.6 / −22.1 |
| cold survival, minimum | battery | −19.5 | 5.1 | 2.78 | −24.0 / −20.1 / −15.1 |
| cold survival, minimum | magnetorquer board | −33.8 | 4.2 | 2.33 | −37.5 / −34.1 / −30.0 |

*One change at a time* (D-047), `python examples/cubesat_design.py`:

| Design | Battery | Payload | Transceiver | Long faces, cold | End faces, cold | Heat: battery + payload + transceiver (W) | Power left (W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 47.9 / −14.6 | 46.8 / −24.5 | 68.6 / −18.0 | −40.8 | −32.5 | 0.08 + 3.79 + 0.00 | −1.23 |
| 6 cells per long face, rest white paint | 26.4 / −27.5 | 24.9 / −36.6 | 49.3 / −28.7 | −50.6 | −42.6 | 0.16 + 4.66 + 0.00 | −5.27 |
| 7 cells per long face, rest silver Teflon | 28.9 / −25.5 | 27.4 / −34.3 | 51.4 / −26.4 | −47.7 | −40.1 | 0.18 + 4.37 + 0.00 | −4.33 |
| 2 cells per end | 48.1 / −11.8 | 47.3 / −22.1 | 68.7 / −15.9 | −39.1 | −31.1 | 0.06 + 3.77 + 0.00 | −0.08 |
| hard anodized ends | 48.3 / −9.5 | 47.5 / −20.2 | 68.6 / −14.3 | −37.9 | −30.2 | 0.00 + 3.17 + 0.00 | −0.38 |
| bright interior | 58.0 / −9.1 | 51.4 / −19.7 | 85.6 / −7.2 | −44.7 | −32.5 | 0.00 + 1.91 + 0.00 | +0.98 |
| battery in foil | 48.9 / −11.5 | 46.7 / −25.1 | 69.0 / −18.0 | −40.7 | −32.3 | 0.00 + 3.96 + 0.00 | −1.34 |
| payload in foil, on standoffs | 58.7 / −10.4 | 60.0 / −15.3 | 69.6 / −20.2 | −45.5 | −38.5 | 0.68 + 0.06 + 0.01 | +2.17 |
| transceiver strap 0.3 W/K | 46.9 / −15.8 | 46.7 / −24.7 | 54.1 / −32.4 | −40.0 | −33.9 | 0.00 + 2.92 + 1.95 | −2.24 |
| edge contacts × 4 | 48.2 / −14.8 | 47.1 / −25.0 | 68.7 / −18.5 | −39.2 | −33.6 | 0.04 + 4.04 + 0.00 | −1.47 |
| 4 mm panels | 47.9 / −13.3 | 46.5 / −20.8 | 67.7 / −12.5 | −31.4 | −25.6 | 0.22 + 3.34 + 0.00 | −0.88 |

*Added up to the selected design:*

| Design | Battery | Payload | Transceiver | Long faces, cold | End faces, cold | Heat: battery + payload + transceiver (W) | Power left (W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 47.9 / −14.6 | 46.8 / −24.5 | 68.6 / −18.0 | −40.8 | −32.5 | 0.08 + 3.79 + 0.00 | −1.23 |
| + hard anodized ends | 48.3 / −9.5 | 47.5 / −20.2 | 68.6 / −14.3 | −37.9 | −30.2 | 0.00 + 3.17 + 0.00 | −0.38 |
| + 7 cells per long face, rest silver Teflon | 30.1 / −18.9 | 29.0 / −28.4 | 52.2 / −21.5 | −43.5 | −36.4 | 0.09 + 3.70 + 0.00 | −3.40 |
| + 2 cells per end | 30.0 / −19.4 | 28.8 / −28.9 | 52.1 / −21.8 | −43.7 | −36.6 | 0.13 + 4.08 + 0.00 | −2.75 |
| + payload in foil, on standoffs | 41.9 / −15.0 | 43.5 / −19.8 | 53.0 / −23.2 | −47.7 | −42.0 | 0.74 + 0.36 + 0.19 | +0.70 |
| + 4 mm panels, edge contacts × 4 | 41.8 / −15.1 | 43.1 / −19.4 | 52.0 / −18.3 | −35.7 | −34.5 | 0.80 + 0.38 + 0.00 | +0.66 |
| + payload on for half of the time above 65 deg | 35.4 / −15.1 | 35.5 / −19.4 | 52.0 / −18.3 | −35.7 | −34.5 | 0.80 + 0.38 + 0.00 | +0.66 |

*Its heaters.* Demand in the coldest environment:

| Heater | Demand (W) | Range (W) | Installed (W) | Duty | Duty with the range |
|---|---:|---:|---:|---:|---:|
| battery | 0.80 | 0.48 | 2.5 | 0.32 | 0.51 |
| payload | 0.38 | 0.56 | 2.5 | 0.15 | 0.38 |
| transceiver | 0.00 | 0.07 | 0.5 | 0.00 | 0.14 |

*One heater fault at a time.* "Not possible" means that the cells cannot deliver the power, so
the battery drains:

| Orbit | Fault | Battery | Payload | Transceiver | Average heater power |
|---|---|---:|---:|---:|---:|
| hot operating | no fault | 33.8 to 34.2 | 32.8 to 33.6 | 27.3 to 28.9 | 0.00 + 0.00 + 0.00 |
| hot operating | battery stuck on, without cutoff | 64.4 to 64.7 | 50.4 to 51.2 | 31.2 to 32.6 | 2.50 + 0.00 + 0.00 |
| hot operating | battery stuck on, with cutoff | 33.8 to 34.2 | 32.8 to 33.6 | 27.3 to 28.9 | 0.00 + 0.00 + 0.00 |
| hot operating | payload stuck on, without cutoff | 52.4 to 52.8 | 56.0 to 56.8 | 30.3 to 31.7 | 0.00 + 2.50 + 0.00 |
| cold operating | no fault | 1.8 to 5.3 | −8.1 to −4.1 | −16.2 to −6.5 | 0.81 + 0.46 + 0.00 |
| cold operating | battery stuck off | −5.5 to −4.1 | −8.1 to −4.8 | −17.2 to −7.2 | 0.00 + 1.01 + 0.00 |
| cold operating | battery stuck on, without cutoff | not possible |  |  |  |
| cold operating | battery stuck on, with cutoff | 5.7 to 8.3 | −8.0 to −3.2 | −15.8 to −6.3 | 1.19 + 0.16 + 0.00 |
| cold operating | payload stuck off | 1.8 to 5.3 | −10.1 to −6.9 | −16.4 to −6.7 | 1.05 + 0.00 + 0.00 |
| cold operating | payload stuck on, without cutoff | not possible |  |  |  |
| cold operating | payload stuck on, with cutoff | 1.9 to 5.4 | −4.2 to −1.8 | −15.9 to −6.4 | 0.59 + 0.89 + 0.00 |

Every heater keeps its cutoff. Without it a stuck one takes the hot battery above 50 °C or
drains it in the cold orbit. If the heater of the payload fails, the payload ends 0.1 K below
its limit.

**Alternatives.**

- *Four cells on +y and −y.* See the table of options. It stays the way out if the margin of
  the transceiver or of the power turns out too thin.
- *Leave the losses out.* Simpler, and wrong on both sides of the temperature range.
- *Keep ±50 % on the whole payload mount.* The mount is now designed to insulate. Its
  resistance is mostly that of the rods.
- *Always take the shorter averaging time.* Too hard on nodes that are clearly slower.
- *Heaters strong enough for an end at the Sun.* They would need 2.6 W more than the cells
  deliver there. A heater moves heat, it does not add any.
- *Relax an input until a limit holds.* Not done. Two things did become easier, each for its
  own reason: the payload mount has a narrower range because it is another mount (point 4),
  and an end at the Sun does not have to last (point 8). The battery limits in survival mode
  and the losses made it harder.

**Limits.**

- 0.1 K and 0.09 W are thin. They hold for a transmitter that is on all the time and for 30 %
  efficient cells. Ageing and temperature of the cells are not in the model.
- The losses are constant. Real converters are worst at small currents.
- In the hottest orbit there is no eclipse, so the battery is not cycled. Losses inside the
  battery are not modelled anywhere.
- With the payload on all the time and β near 0° the cells just cover the hot operating mode.
- The payload rule needs an operator or software that knows β.
- Rods of 6 mm carry the payload here. Their strength at launch has not been checked.

## D-054 Check of the validation table in CI

Date: 2026-12-26.

**Question.** CI computed the validation cases again but did not compare them with
`VALIDATION.md`. After a change of the code a number there could be out of date, and nobody
noticed as long as the error stayed within its tolerance. How does CI find that?

**Decision.** `python scripts/update_validation.py --check` computes every row, writes nothing
and fails if a cell under "Obtained", "Error" or "Status" differs from the table. It names the
rows. A missed tolerance fails as before.

**Rule.** Text and integers must be identical. Decimals may differ by one unit of the last
written digit or by 1e-12, whichever is larger. If two numbers end at different digits, the
finer unit counts.

- *One unit of the last digit.* A value close to a rounding boundary can be printed either way
  when the last bits of a calculation change.
- *1e-12.* The errors of V-16, V-21 and V-22 are nothing but rounding, 1e-15 to 5e-14, and
  depend on the processor and the operating system. V-22 gives 2.220e-15 on the Linux machine
  of the CI and 2.331e-15 on a Windows PC. The smallest error with another cause is 2.3e-08
  (V-15).

**Alternatives.**

- *`git diff --exit-code` after an update.* It depends on the processor, as V-22 shows.
- *A tolerance of its own for every row.* Hard to maintain with 41 rows.

**Limits.** The script does not compute R-01c and S-01, so their rows are not checked.
