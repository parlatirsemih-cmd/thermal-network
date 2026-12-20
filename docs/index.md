# thermal-network: theory notes

These are the notes behind
[thermal-network](https://github.com/parlatirsemih-cmd/thermal-network), an
open-source lumped-parameter (nodal) thermal solver for small satellites,
CubeSats and electronics boxes.

Seven chapters, from a single node to uncertainty and model calibration,
with exercises. They assume first-year calculus and physics; their numbers
are reproduced by the tests or by scripts in the repository's `experiments/`
folder.

1. [Thermal networks: the idea](notes/01-thermal-networks.md): how a
   spacecraft becomes nodes, conductors and radiation links, and a
   heater–radiator pair you can solve by hand.
2. [Steady state: solving for equilibrium](notes/02-steady-state.md): why the
   simple fixed-point (Picard) iteration diverges on one radiator even when
   started within 1 K of the answer, and what Newton's method does instead.
3. [Transient: following temperatures in time](notes/03-transient.md): why
   one small, fast part can force thousands of explicit steps per orbit, and
   why backward Euler stays stable at any step size.
4. [Orbit, eclipse and attitude](notes/04-orbit-and-attitude.md): when an
   orbit has no eclipse at all (β above 70.2° at 400 km), and why a dawn–dusk
   orbit still gets an eclipse season.
5. [Environmental loads: Sun, albedo and Earth IR](notes/05-environmental-loads.md):
   why the textbook albedo shortcut overestimates the albedo on a typical
   radiator face by 27 % (400 km, β = 60°).
6. [Radiation inside an enclosure](notes/06-enclosure-radiation.md)
   follows reflections from a heater to its surrounding shell.
7. [Uncertainty and model correlation](notes/07-uncertainty-and-correlation.md)
   ranks uncertain inputs and tests fitted parameters on a second profile.

The code, the validation cases
([VALIDATION.md](https://github.com/parlatirsemih-cmd/thermal-network/blob/main/VALIDATION.md))
and the design decisions
([DECISIONS.md](https://github.com/parlatirsemih-cmd/thermal-network/blob/main/DECISIONS.md))
are on GitHub. The notes are part of the repository and share its license
(Apache-2.0).
