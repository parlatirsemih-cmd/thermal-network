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
