# Decisions

Format: decision, alternatives, rationale. Status: *accepted*, *proposed*
(waiting for the owner), *superseded*.

---

## D-001 Package layout and build backend — accepted

**Decision.** `src/` layout, `pyproject.toml` with the `hatchling` backend.

**Alternatives.** Flat layout; `setuptools`; `poetry`.

**Rationale.** The `src/` layout forces tests to import the *installed*
package, which catches packaging mistakes early. Hatchling needs no extra
config for a pure-Python package; setuptools works too but carries more
legacy options. Poetry adds a lock-file workflow we do not need yet.

---

## D-002 Network representation — accepted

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

**Decision.** Analytic tests for the solver core are written before the core,
marked `xfail(raises=NotImplementedError, strict=True)`.

**Alternatives.** Leave them failing (red CI); `skip`; write them later.

**Rationale.** CI stays green, and `raises=NotImplementedError` means a
*buggy* implementation shows up as a real failure, not as an expected one.
`strict=True` makes the run fail as soon as a test unexpectedly passes, so the
marker must be removed once the core works.

---

## D-004 License — accepted

**Decision.** Apache-2.0.

(options table stays as is)

**Rationale.** The explicit patent grant and patent-retaliation clause give
companies (the long-term audience: TVAC correlation, ECSS reporting) more
legal certainty than MIT. The extra obligations (state changes, keep NOTICE)
are small for users. GPLv2 incompatibility is not relevant for this project.
No per-file license headers, to keep sources short.

---

## D-005 Core dependencies: NumPy and SciPy only — accepted

**Decision.** Runtime dependencies are `numpy` and `scipy`. Matplotlib and
YAML support will be optional extras when they are needed.

**Rationale.** A solver library should install fast and not pull plotting
stacks into headless CI or embedded use.

---

## D-006 Display math uses fenced `math` blocks — accepted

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

**Decision.** `solve_steady` stops when the full (undamped) Newton step
satisfies max|ΔT| < tol, with tol in kelvin (default 1e-9 K).

**Alternatives.** Residual max|F| < tol in watts; both criteria; relative
criteria.

**Rationale.** Users care about temperatures, so tol has the unit of the
answer. Near the solution Newton converges quadratically, so the last step
bounds the remaining error. A residual in watts maps to a temperature error
only through the network's conductances, which vary by orders of magnitude
between models.

---

## D-009 Newton step control: per-node relative limit — accepted

**Decision.** Each component of the Newton step is limited separately: in one
iteration a node's temperature may change by at most a factor
`STEP_FACTOR = 2` up or down, i.e. it stays within [T/2, 2T].

**Alternatives.** Undamped Newton; scaling the whole step by one factor (keeps
the Newton direction); an absolute limit per node (e.g. 100 K); line search;
trust region.

**Rationale.** Scaling the whole step fails on 12 of 16 starting guesses in
`test_cold_node_next_to_hot_node`: far from the solution, the tangent at a hot
node overestimates the change of T^4, Newton prescribes a meaningless step of
order 1e6 K for a cold neighbour, and that one component shrinks the common
factor to ~1e-5 so no node moves. Limiting each node separately converges on
all 16 (8–13 iterations).

A relative limit suits radiation: the range over which the tangent of T^4 can
be trusted grows with T. It also keeps every temperature above 0 K, so Newton
cannot drift towards the negative root of T^4. In the V-03 network it needs 8
iterations from 50 K and 9 from 1000 K; an absolute 100 K limit needs 8 and 11,
undamped Newton 22 and 9. Near the solution the limit is inactive, so
quadratic convergence is kept. The limit gives no global convergence
guarantee; switch to a line search or trust region if a model needs it.

---

## D-010 Singular networks are rejected before solving — accepted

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
