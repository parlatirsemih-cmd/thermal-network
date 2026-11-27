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

## D-004 License — proposed (owner decides)

**Options.**

| | MIT | Apache-2.0 |
|---|---|---|
| Length / readability | Very short | Long, more formal |
| Explicit patent grant | No | Yes, with patent-retaliation clause |
| Requirements on redistributors | Keep copyright + license text | Same, plus state changes, keep `NOTICE` |
| Compatible with GPLv2 | Yes | No (GPLv3 yes) |
| Common in scientific Python | NumPy/SciPy use BSD-3 (similar to MIT) | Common in industry-backed projects |

**Considerations for this project.** If the tool may later attract companies
(TVAC correlation, ECSS reporting), Apache-2.0's patent grant gives users more
legal certainty and is often preferred by corporate legal teams. MIT is
simpler and maximally permissive. Both allow a later commercial offering by the
author. I am not a lawyer; check <https://choosealicense.com> and the license
texts themselves.

**Next action.** Pick one, add `LICENSE`, set `license` in `pyproject.toml`.

---

## D-005 Core dependencies: NumPy and SciPy only — accepted

**Decision.** Runtime dependencies are `numpy` and `scipy`. Matplotlib and
YAML support will be optional extras when they are needed.

**Rationale.** A solver library should install fast and not pull plotting
stacks into headless CI or embedded use.
