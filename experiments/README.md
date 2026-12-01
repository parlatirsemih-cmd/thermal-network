# Experiments

Two kinds of content:

- **Numerical studies** behind numbers quoted in `DECISIONS.md`, so every such
  number can be reproduced from the repository. Each script states its
  assumptions and sources in its docstring and prints the tables.

  | Script | Decision | What it prints |
  |---|---|---|
  | `penumbra.py` | D-014 | Penumbra transit times; sunlit-time error of the cylindrical shadow |

  Run from the repository root, e.g. `python experiments/penumbra.py`.

- **Test data for model correlation.** No physical experiment is planned at
  present (see D-012); the first data set will be synthetic: results of an
  open-source finite-element reference model with a known parameter error and
  added sensor noise, clearly labelled as such. Raw files go in `*/raw/` and
  are not committed.
