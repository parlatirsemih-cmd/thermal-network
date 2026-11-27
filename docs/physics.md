# Physics and numerics (Phase 0)

## Governing equation

For each diffusion node $i$ with capacitance $C_i = m_i c_{p,i}$:

$$
C_i \frac{dT_i}{dt} = q_i
  + \sum_j G_{ij}\,(T_j - T_i)
  + \sigma \sum_j R_{ij}\,(T_j^4 - T_i^4)
$$

- $G_{ij}$ [W/K]: linear conductance, e.g. $kA/L$ for a slab, or a contact
  conductance $h_c A$.
- $R_{ij}$ [m²]: radiative exchange factor. For a small gray surface seeing a
  large enclosure, $R = \varepsilon A F$. For two infinite parallel gray plates,
  $R = A / (1/\varepsilon_1 + 1/\varepsilon_2 - 1)$.
- Boundary nodes have $C = \infty$: their temperature is prescribed.

## Assumptions (and when they break)

| Assumption | Breaks when |
|---|---|
| Each node is isothermal (lumped) | Biot number of the node region is not small; refine the mesh |
| Constant properties | Large temperature swings (k, c_p vary with T) |
| Gray, diffuse surfaces; $R$ given by the user | Spectral effects (e.g. solar vs IR), specular surfaces |
| No convection | Ground tests in air; vacuum is assumed |
| Constant loads | Orbital loads (Phase 1) |

## Steady state

Solve $\mathbf{F}(\mathbf{T}) = 0$ for the diffusion nodes, where
$F_i$ is the right-hand side above. The $T^4$ terms make this nonlinear.
Newton: $\mathbf{J}\,\Delta\mathbf{T} = -\mathbf{F}$ with
$J_{ik} = \partial F_i / \partial T_k$.

Without at least one boundary node, $\mathbf{J}$ is singular (temperatures are
only defined up to a constant in a pure-conduction network, and no equilibrium
exists if loads are nonzero).

## Transient: backward Euler

$$
C_i \frac{T_i^{n+1} - T_i^{n}}{\Delta t} = F_i(\mathbf{T}^{n+1})
$$

- Implicit, so each step is itself a nonlinear solve (Newton again).
- A-stable for linear problems: no stability limit on $\Delta t$, only an
  accuracy limit. Global error is $O(\Delta t)$.
- For comparison, explicit Euler is stable only for
  $\Delta t < 2 / |\lambda_{\max}|$, i.e. about twice the smallest time
  constant in the network. Small, well-conducting nodes make the system stiff.

Error estimate for one exponential mode $e^{-t/\tau}$: the backward Euler error
peaks near $t = \tau$ at roughly $\frac{\Delta t}{2e\,\tau}\,|\Delta T|$.
The validation tolerances in `tests/test_analytic_transient.py` are derived
from this.

## References

- Incropera et al., *Fundamentals of Heat and Mass Transfer*: lumped
  capacitance, radiation exchange between gray surfaces.
- Gilmore (ed.), *Spacecraft Thermal Control Handbook*, Vol. I.
- Hairer & Wanner, *Solving Ordinary Differential Equations II* (stiff
  problems, A-stability).
