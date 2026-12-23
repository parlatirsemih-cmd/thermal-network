# 3. Transient: following temperatures in time

[← 2. Steady state](02-steady-state.md) ·
[4. Orbit and attitude →](04-orbit-and-attitude.md)

## 3.1 Why transient analysis

A spacecraft in low Earth orbit goes around the Earth in about 90 minutes and
may spend up to roughly 35 minutes of that in eclipse. Loads switch on and off, heaters cycle,
a box warms up after power-on. Orbit-averaged steady states hide the peaks;
the real minimum and maximum temperatures come from following the energy
balance in time:

```math
\mathbf C\,\frac{d\mathbf T}{dt} = \mathbf F(\mathbf T, t),
\qquad \mathbf T(0) = \mathbf T_0.
```

This is an **initial value problem**. A **time integrator** advances the
solution step by step: from $\mathbf T^n$ at time $t_n$ to $\mathbf T^{n+1}$ at
$t_{n+1} = t_n + \Delta t$.

## 3.2 One node: the time constant

Start with the simplest case, a single node of capacity $C$ linked by $G$ to a
boundary at $T_b$ (validation case V-04):

```math
C\,\frac{dT}{dt} = G\,(T_b - T)
\quad\Rightarrow\quad
T(t) = T_b + (T_0 - T_b)\,e^{-t/\tau},
\qquad
\tau = \frac{C}{G}.
```

The **time constant** $\tau$ [s] is "storage divided by leakage". After one
$\tau$ the node has covered 63 % of the way to equilibrium, after $5\tau$
more than 99 %. The 90 J/K plate of chapter 1 on a 0.6 W/K link has
$\tau = 150$ s.

With radiation, use the linearised conductance from chapter 1:
$\tau \approx C / (4\sigma R T^3)$, which grows as the node cools.

## 3.3 Many nodes: modes and stiffness

A network of $n$ nodes does not have one time constant but $n$ of them. For a
linear network, $\mathbf C \dot{\mathbf T} = -\mathbf K \mathbf T + \mathbf b$,
the solution is a sum of decaying **modes**:

```math
\mathbf T(t) = \mathbf T_\mathrm{ss} + \sum_k a_k\,\mathbf v_k\,e^{\lambda_k t},
\qquad
\tau_k = -\frac{1}{\lambda_k},
```

where $\lambda_k$ are the eigenvalues of $-\mathbf C^{-1}\mathbf K$ and
$\mathbf v_k$ the corresponding mode shapes. For conduction only,
$\mathbf C^{-1}\mathbf K$ is similar to the symmetric
$\mathbf C^{-1/2}\mathbf K\,\mathbf C^{-1/2}$, and with boundary nodes as in
chapter 2 it is positive definite: all $\lambda_k$ are real and negative,
every mode decays, none oscillates. With radiation, $\mathbf J$ takes the
place of $-\mathbf K$ locally, but it is no longer symmetric (its entries carry
$T^3$ of the column's node), and the eigenvalues can come in complex pairs:
three nodes linked by conduction and radiation, steady at 400, 200 and 300 K,
give −0.138 and −0.231 ± 0.018i s⁻¹ (`tests/test_jacobian.py`). They still all
decay; $-1/\mathrm{Re}\,\lambda$ is the decay time, and the small imaginary
part shows no visible oscillation.

Validation case V-05 is a two-node example with $\tau_1 \approx 2070$ s and
$\tau_2 \approx 181$ s. The fast mode is the two nodes equalising with each
other; the slow mode is the pair cooling to the boundary together.

The ratio between the slowest and fastest time constants is the **stiffness
ratio**:

```math
S = \frac{\tau_\mathrm{max}}{\tau_\mathrm{min}}.
```

Real spacecraft models are **stiff**: a thick structural panel may have a time
constant of hours, while a small, well-connected component (a chip, a thin
film, a sensor) settles in seconds. Stiffness ratios of $10^3$ or more are
common. As the next section shows, this decides which integrator you can use.

## 3.4 Explicit (forward) Euler

The simplest integrator evaluates the right-hand side at the *known* state:

```math
C_i\,\frac{T_i^{n+1} - T_i^{n}}{\Delta t} = F_i(\mathbf T^{n})
\quad\Rightarrow\quad
T_i^{n+1} = T_i^n + \frac{\Delta t}{C_i}\,F_i(\mathbf T^n).
```

No equations to solve: each step is a direct update. Cheap and easy. The
catch is stability. For a conduction-only node, expand $F_i$:

```math
T_i^{n+1}
= \Big(1 - \frac{\Delta t}{C_i}\sum_j G_{ij}\Big)\,T_i^n
+ \frac{\Delta t}{C_i}\sum_j G_{ij}\,T_j^n
+ \frac{\Delta t}{C_i}\,q_i.
```

If the coefficient in brackets becomes negative, a node that is warmer now
will be *colder* at the next step, and the error flips sign and grows. That is
physically impossible. To keep all coefficients non-negative:

```math
\Delta t \;\le\; \min_i \frac{C_i}{\sum_j G_{ij}}.
```

(With radiation, include $4\sigma R_{ij} T^3$ in the sum.) Stability, i.e.
errors that do not grow, needs $\Delta t \lt 2/\lambda_\text{max}$ of
$\mathbf C^{-1}\mathbf K$. For a single node that is exactly twice the bound
above, but in a network it can be almost the same: two nodes of
$C$ = 1 J/K, linked by 1 W/K to each other and by 0.01 W/K each to a
boundary, give 1/1.01 = 0.990 s for the bound above and 2/2.01 = 0.995 s
for stability. Between the two the solution stays bounded but its error
changes sign from step to step (for one node at $\Delta t/\tau = 1.5$ it is
multiplied by −0.5 each step), so the bound above is the practical limit.

**Connection to the textbook criterion.** In Incropera's finite-difference chapter the
explicit method requires $\mathrm{Fo} = \alpha \Delta t / \Delta x^2 \le 1/2$
for a 1D interior node. For such a node $C = \rho c_p A \Delta x$ and
$\sum G = 2kA/\Delta x$, so $C/\sum G = \Delta x^2/(2\alpha)$: the Fourier
number criterion *is* this bound.

**The problem with stiffness.** The limit is set by the *single fastest node*
in the whole model. Illustrative numbers: if one small component has
$C/\sum G = 1$ s, an explicit run of one 5400 s orbit needs at least 5400
steps, even if everything you care about changes on a scale of minutes.
Making the model more detailed (smaller nodes) makes this worse.

## 3.5 Implicit (backward) Euler

Evaluate the right-hand side at the *unknown* new state instead:

```math
C_i\,\frac{T_i^{n+1} - T_i^{n}}{\Delta t} = F_i(\mathbf T^{n+1}).
```

Now $\mathbf T^{n+1}$ appears on both sides, so each step requires solving a
(nonlinear) system, exactly like a steady-state problem. Using Newton:

```math
\Big(\frac{\mathbf C}{\Delta t} - \mathbf J\Big)\,\Delta\mathbf T
= -\Big[\frac{\mathbf C}{\Delta t}\big(\mathbf T - \mathbf T^n\big) - \mathbf F(\mathbf T)\Big].
```

The term $\mathbf C/\Delta t$ acts like an extra conductance tying each node to
its own previous temperature. It makes the matrix non-singular even without
boundary nodes, and a good initial guess is free: the previous step. It does
not always make it better conditioned: with $-\mathbf J = \mathbf I$,
$\Delta t$ = 1 s and $\mathbf C$ = diag(1, 1000) J/K the condition number
grows from 1 to 1001/2 = 500.5.

**Why pay for that?** Backward Euler is **unconditionally stable** for decaying
problems: no step size makes it blow up. A mode with time constant $\tau$ is
multiplied each step by

```math
g = \frac{1}{1 + \Delta t/\tau},
```

which lies between 0 and 1 for any $\Delta t$. Fast modes with
$\Delta t \gg \tau$ are simply damped to their equilibrium, which is the right
physical behaviour. The step size is now chosen for **accuracy**, not
stability.

**Accuracy.** Backward Euler is **first order**. Once the leading error
term dominates, halving $\Delta t$ approximately halves the error.
For a single exponential mode, the error peaks near $t = \tau$ at about

```math
e_\mathrm{max} \approx \frac{\Delta t}{2e\,\tau}\,|T_0 - T_\infty|.
```

With $\Delta t / \tau = 10^{-3}$ and a 100 K swing that is about 0.018 K; the
test of case V-04 measures 0.0184 K. Practical guidance:

- Choose $\Delta t$ small compared with the time constants *you care about*
  and with the time scale of the loads (e.g. eclipse entry and exit).
- Compare the same quantity $Q$ at $h = \Delta t$, $h/2$ and $h/4$.
  If $Q(h) = Q(0) + c h + O(h^2)$, the difference
  $|Q(h) - Q(h/2)|$ estimates the error at $h/2$. For the result at
  $h$, estimate the error from both refinements.

```math
e_h \approx 2 |Q(h) - Q(h/2)|
    \approx \frac{4}{3} |Q(h) - Q(h/4)|.
```

These estimates depend on first-order convergence. A sampled peak may
move between time samples as the step changes. Check the peak time and
refine further if the two estimates disagree. Load sampling and convergence
to a periodic state also need separate checks.

**How far is a run from its periodic state?** Repeat a load cycle of length
$P$. A small change from one cycle to the next looks like convergence, but it
is not the distance that is left. For one node with time constant $\tau$ an
error $e$ shrinks to $re$ over a cycle, with $r = \exp(-P/\tau)$. The cycle
changes the temperature by $(1-r)e$ only. With $\tau = 10P$ that is 9.5 % of
the error, so a change of 0.1 K hides about 1 K. For a network, let
$\mathbf M$ be the product of the linearised time steps
$(\mathbf C/h - \mathbf J)^{-1}\,\mathbf C/h$ over the cycle. Then

```math
(\mathbf I - \mathbf M)\,\mathbf e = \mathbf T(P) - \mathbf T(0),
```

where $\mathbf e$ is the distance of the cycle's start from the periodic state.
This is exact without radiation and first order in $\mathbf e$ with it.
`periodic_error` returns it for every node (V-27, D-038).

The same equation finds the periodic state. Run one cycle, add $\mathbf e$ to its
start and run it again. This is Newton's method for
$\mathbf T(P) - \mathbf T(0) = \mathbf 0$. `solve_periodic` begins at the steady
state for the averaged loads and needs three or four cycles, also for a node with
$\tau = 10P$ (V-31, D-049). Simple repetition needs dozens there.

**A stability trap near 0 K.** Take a node at 300 K with heat capacity
100 J/K, connected to a 300 K wall by 0.01 W/K. A constant load of −5 W
gives $T(t) = -200 + 500 \exp(-t/10000)$ in kelvin, with $t$ in seconds.
It reaches 0 K after about 9162.91 s. One backward Euler step of 10 000 s
would return 50 K. A run past the crossing is physically inconsistent.
The solver checks a cooling bound for nodes with only fixed neighbours
(D-029). With changing loads or coupled nodes, refine the time grid and
check the minima around load changes. This bound can miss a short excursion.

## 3.6 Other integrators

| Method | Order | Stability | Behaviour on stiff modes | Notes |
|---|---|---|---|---|
| Forward Euler | 1 | $\Delta t \lesssim \min C/\sum G$ | Unstable if step too large | Simplest; only for non-stiff models |
| Backward Euler | 1 | Unconditional | Damped (correct) | Robust default for stiff models |
| Crank–Nicolson | 2 | Unconditional | Barely damped, oscillates | Average of forward and backward |
| BDF (orders 1–5) | 1–5 | Unconditional up to order 2, nearly so above | Damped | Adaptive step; `solve_ivp(method="BDF")` |
| Radau IIA | 5 | Unconditional | Damped | Adaptive step; `solve_ivp(method="Radau")` |

**Crank–Nicolson** deserves a warning. It is more accurate per step and
unconditionally stable, but for a fast mode its amplification factor is

```math
g = \frac{1 - \Delta t/(2\tau)}{1 + \Delta t/(2\tau)} \;\to\; -1
\quad\text{as}\quad \Delta t/\tau \to \infty.
```

A stiff mode is not damped but flips sign every step: a small, non-physical
oscillation that slowly fades. With $\Delta t/\tau = 10$, $g \approx -0.67$;
with $\Delta t/\tau = 100$, $g \approx -0.96$. If you see a node "chattering"
in a Crank–Nicolson run, this is the likely reason. Backward Euler with
$g \approx 0.009$ at $\Delta t/\tau = 100$ has no such problem.

**Adaptive integrators** such as SciPy's BDF and Radau choose $\Delta t$
automatically from an error estimate. They need the Jacobian; if you do not
provide it, they approximate it by finite differences, which costs one extra
evaluation of $\mathbf F$ per node each time the Jacobian is updated.

## 3.7 How we know an integrator is right

1. **Analytic solutions.** V-04 (exponential cooling), V-05 (two-node modes,
   exact via the matrix exponential), V-06 (radiative cooling to 0 K, which
   has the closed form
   $T(t) = (T_0^{-3} + 3\sigma R t / C)^{-1/3}$).
2. **Observed order of accuracy.** Run with $\Delta t$, $\Delta t/2$,
   $\Delta t/4$ and compute $p = \log_2(e_{\Delta t} / e_{\Delta t/2})$. For
   backward Euler $p$ must approach 1. A wrong $p$ reveals bugs that a single
   comparison can hide (for example evaluating loads at the wrong time).
3. **Consistency with steady state.** A long transient with constant loads must
   end at the steady solution (V-07).
4. **Energy balance over time.** The energy stored plus the energy that left
   through boundaries must equal the energy put in.

## 3.8 Industrial practice

The methods above are not academic. Codes in the SINDA tradition, for
example, have long offered explicit, Crank–Nicolson ("forward–backward") and
implicit options side by side, and report the smallest $C/\sum G$ in the model
to guide the explicit step size. They also distinguish three node types:
*diffusion* nodes (with capacity), *boundary* nodes (fixed temperature), and
*arithmetic* nodes with zero capacity, which are solved for instantaneous
balance at each step. Turning a tiny, unimportant capacity into an arithmetic
node removes its time constant from the model: a modelling fix for stiffness
rather than a numerical one. (Details vary between codes and versions; see the
public SINDA/FLUINT user documentation and Gilmore, *Spacecraft Thermal
Control Handbook*, Vol. I.)

Older codes were also designed for small computer memories and solved the
linear systems node by node with relaxation (Gauss–Seidel-like) iterations,
the same idea as the iterative finite-difference solution in Incropera.
Modern tools also use sparse direct solvers.

## 3.9 Decision map

| Situation | Choice | Reason |
|---|---|---|
| Conduction only, steady | One linear solve | $\mathbf F$ is linear |
| Radiation, steady, reasonable guess | Newton | Quadratic convergence |
| Radiation, steady, poor or extreme guess | Newton with per-node step limits | Avoids overshoot on the $T^4$ curve |
| Transient, low stiffness | Explicit, or adaptive `RK45` | Simple; small steps anyway |
| Transient, stiff model | Backward Euler, BDF or Radau | No stability limit |
| Very small, unimportant capacity | Arithmetic node ($C = 0$) | Removes stiffness at the source |
| Need high accuracy with large steps | BDF/Radau, or CN if no stiff modes | Higher order |
| Very large model ($10^4$+ nodes) | Sparse matrices; CG if symmetric, otherwise sparse LU or GMRES | Memory and speed |
| Sensitivities, test correlation | Reuse the Jacobian | Steady: $\partial\mathbf T/\partial p = -\mathbf J^{-1} \partial\mathbf F/\partial p$. Transient: integrate $\mathbf C\,\dot{\mathbf S} = \mathbf J\mathbf S + \partial\mathbf F/\partial p - (\partial\mathbf C/\partial p)\,\dot{\mathbf T}$ for $\mathbf S = \partial\mathbf T/\partial p$, from the sensitivity of the initial state |

## 3.10 Exercises

1. For V-05 ($C_1 = 500$, $C_2 = 1500$ J/K, $G_{12} = 2$, $G_{2b} = 1$ W/K),
   compute the eigenvalues of $-\mathbf C^{-1}\mathbf K$ by hand and check the
   two time constants quoted above. What is the stiffness ratio?
2. For the same model, what is the largest explicit step allowed by the
   positivity bound? How many steps would 10 000 s take?
3. Show that backward Euler's Jacobian $\mathbf C/\Delta t - \mathbf J$ reduces
   to the steady-state problem as $\Delta t \to \infty$. What does that mean
   physically?
4. Why is the previous time step a good initial guess for Newton inside
   backward Euler? When might it not be (hint: a heater switching on)?
5. Plot the amplification factors of forward Euler, backward Euler and
   Crank–Nicolson against $\Delta t/\tau$ from 0.01 to 100 (log scale).
   Explain each curve in one sentence.

## References

- F. P. Incropera, D. P. DeWitt et al., *Fundamentals of Heat and Mass
  Transfer*: lumped capacitance; finite-difference methods (steady and
  transient); radiation exchange between surfaces.
- D. G. Gilmore (ed.), *Spacecraft Thermal Control Handbook, Vol. I*.
- J. R. Howell et al., *Thermal Radiation Heat Transfer*: view factors,
  Monte Carlo methods.
- E. Hairer, G. Wanner, *Solving Ordinary Differential Equations II: Stiff and
  Differential-Algebraic Problems*.
- SciPy documentation, `scipy.integrate.solve_ivp`.
