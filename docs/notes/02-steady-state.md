# 2. Steady state: solving for equilibrium

[← 1. Thermal networks](01-thermal-networks.md) ·
[3. Transient →](03-transient.md)

## 2.1 What steady state means and when it is useful

At **steady state** nothing changes in time: $dT_i/dt = 0$ for every node.
The energy balance of chapter 1 becomes

```math
\mathbf F(\mathbf T) = \mathbf 0
\qquad\text{i.e.}\qquad
q_i + \sum_j G_{ij}(T_j - T_i) + \sigma\sum_j R_{ij}(T_j^4 - T_i^4) = 0
\quad\text{for every diffusion node } i.
```

Heat capacities have dropped out: at equilibrium it does not matter how much
energy a node *can* store.

Engineers use steady-state solutions for:

- **Hot and cold cases** with constant (orbit-averaged) loads: a fast first
  check of whether a design is in the right range.
- **Sizing**: how large must a radiator be so that a component stays below its
  limit?
- **Starting points** for transient runs.
- **Checking a transient code**: a long transient must end at the steady
  solution (validation case V-07).

Steady state is a set of $n$ algebraic equations for $n$ unknown temperatures.
How hard it is depends entirely on whether $\mathbf F$ is linear.

## 2.2 The linear case: conduction only

Without radiation every term is linear in the temperatures, and the equations
can be written as a matrix system. Take the chain of validation case V-01:

```mermaid
graph LR
  N1["n1<br/>q = 10 W"] -- "G12 = 0.5 W/K" --> N2["n2"]
  N2 -- "G23 = 2 W/K" --> N3["n3<br/>293.15 K (boundary)"]
```

Balance at n1: $q + G_{12}(T_2 - T_1) = 0$.
Balance at n2: $G_{12}(T_1 - T_2) + G_{23}(T_3 - T_2) = 0$.

Move the known boundary temperature $T_3$ to the right-hand side:

```math
\underbrace{\begin{bmatrix}
G_{12} & -G_{12} \\
-G_{12} & G_{12} + G_{23}
\end{bmatrix}}_{\mathbf K}
\begin{bmatrix} T_1 \\ T_2 \end{bmatrix}
=
\underbrace{\begin{bmatrix} q \\ G_{23} T_3 \end{bmatrix}}_{\mathbf b}
```

$\mathbf K$ is the **conductance matrix**. You can build it for any network by
a simple rule, for every link between $i$ and $j$:

- add $G_{ij}$ to the diagonal entries $K_{ii}$ and $K_{jj}$,
- subtract $G_{ij}$ from the off-diagonal entries $K_{ij}$ and $K_{ji}$,
- if $j$ is a boundary node, its column moves to $\mathbf b$ instead.

One call to a linear solver gives the answer. The rule is the same
"assembly" idea as in finite element codes.

**Why a boundary node is required.** Without $T_3$, every row of $\mathbf K$
sums to zero, so $\mathbf K [1, 1, \dots]^\top = \mathbf 0$: adding the same
constant to all temperatures changes nothing. The matrix is singular and the
solution is not unique. Physically: if heat cannot leave, the absolute
temperature level is undefined (and with any heat input there is no steady
state at all).

## 2.3 The nonlinear case: radiation

With radiation, $\mathbf F$ contains $T^4$ and there is no matrix to invert
once. All practical methods follow the same pattern:

1. Start from a guess $\mathbf T^{(0)}$.
2. Replace the nonlinear problem by a **linear approximation** around the
   current guess.
3. Solve the linear problem, update the guess, repeat until it stops changing.

The methods differ only in *how* they linearise the $T^4$ terms.

### Picard (fixed-point) iteration: the secant

Factorise the radiation term exactly:

```math
T_j^4 - T_i^4 = (T_j + T_i)(T_j^2 + T_i^2)\,(T_j - T_i)
```

so a radiation link looks like a conduction link with conductance

```math
G^\mathrm{sec}_{ij} = \sigma R_{ij}\,(T_i + T_j)(T_i^2 + T_j^2).
```

This is the **radiation heat transfer coefficient** $h_r$ from Incropera,
multiplied by area. Picard iteration evaluates $G^\mathrm{sec}$ at the current
guess, solves the resulting *linear* conduction problem with the assembly rule
of 2.2, and repeats.

Geometrically this is a **secant**: a straight line through two points of the
$T^4$ curve. Picard is simple, but it converges at best **linearly** (each
iteration reduces the error by roughly a constant factor), and only if that
factor is smaller than 1 in magnitude. For radiation driven by a heat load it
often is not.

Take a node whose load $q$ leaves only by radiation to a much colder sink, like
the radiator of chapter 1. The Picard update is then roughly
$T_\mathrm{new} \approx q / (\sigma R T_\mathrm{old}^3)$, whose slope at the
solution is $-3$: every iteration multiplies the error by about $-3$. Undamped
Picard therefore diverges on the worked example of chapter 1 even when started
within 1 K of the solution, with the guess jumping back and forth further each
time.

The fix is **under-relaxation**: move only a fraction $\omega$ of the way to
the new Picard value, $T \leftarrow T + \omega (T_\mathrm{new} - T)$. The
error factor becomes $1 - 4\omega$, so here $\omega$ must be below 0.5. The
right $\omega$ depends on the problem, and a safe choice is often a slow one.

### Newton's method: the tangent

Newton instead uses the **tangent** of $\mathbf F$ at the current guess. For
one unknown it is the familiar formula:

```math
T^{(n+1)} = T^{(n)} - \frac{F(T^{(n)})}{F'(T^{(n)})}
```

For many unknowns, $F'$ becomes the **Jacobian matrix**

```math
J_{ik} = \frac{\partial F_i}{\partial T_k} \qquad [\mathrm{W/K}]
```

and each iteration solves a linear system:

```math
\mathbf J(\mathbf T^{(n)})\,\Delta\mathbf T = -\mathbf F(\mathbf T^{(n)}),
\qquad
\mathbf T^{(n+1)} = \mathbf T^{(n)} + \Delta\mathbf T.
```

Near a simple root (one where the Jacobian is not singular) Newton converges
**quadratically**: the number of correct digits roughly doubles every
iteration. A well-posed thermal model typically converges in a handful of
iterations. At a multiple root it is only linear: a node that radiates to a
0 K sink and has no load has $F = -\sigma R T^4$, the root $T = 0$ four times
over, and each Newton step gives $T - F/F' = \tfrac34 T$.

## 2.4 What the Jacobian means physically

Look at the units: watts per kelvin. **The Jacobian is a conductance matrix.**
$J_{ik}$ answers a physical question:

> If node $k$ were 1 K warmer, how much more heat would flow into node $i$?

- For a conduction link it is just $G_{ik}$, constant.
- For a radiation link it is the local slope $4\sigma R_{ik} T_k^3$, which
  changes with temperature.

So for a conduction-only model $\mathbf J = -\mathbf K$: Newton solves a linear
problem in exactly one step. With radiation, $\mathbf J$ is "the network,
linearised at the current temperatures", and Newton keeps updating it.

The tangent and the secant can be very different. In the worked example of
chapter 1 the radiator is at 364 K and space at 3 K:

| Linearisation | Conductance of the radiation link |
|---|---|
| Secant (Picard), $\sigma R (T_i + T_j)(T_i^2 + T_j^2)$ | 0.028 W/K |
| Tangent (Newton), $4\sigma R T_i^3$ | 0.110 W/K |

They differ by almost a factor of four, which shows how strongly nonlinear
radiation to a cold sink is.

## 2.5 When Newton goes wrong, and how to protect it

Newton's guarantee is *local*: it converges fast *once it is close*. Far from
the solution the tangent can point somewhere unreasonable. Radiation makes this
easy to see. The slope of $T^4$ at a very low temperature is almost zero, so
the tangent is almost flat and crosses zero very far away. Start a radiating
node at 50 K and the first Newton step lands far beyond any physical
temperature. From there the iteration comes back down monotonically, but
slowly: while $T^4$ dominates, each step only removes about a quarter of $T$
(the tangent of $T^4$ crosses zero at $\tfrac34 T$). In larger models an
overshoot can also push a node to a negative, unphysical temperature.

Standard protections, from simplest to most elaborate:

- **A good initial guess**: e.g. the initial temperatures of the model, or the
  solution of a similar case.
- **Step limits (damping)**: limit how much each node may change in one
  iteration, for example to at most a factor of 2 up or down. A relative limit
  suits radiation: the range over which the tangent of $T^4$ can be trusted
  grows with $T$, and the lower limit keeps every temperature above 0 K.
  Limit each node separately. Scaling the whole step by one factor
  keeps the Newton direction, which sounds better, but one meaningless
  component can then freeze every other node: a very cold node next to a hot
  one has an almost zero slope $4\sigma R T^3$, Newton prescribes it an enormous
  step, and the common factor shrinks to almost nothing. In a two-node example
  of exactly this kind, scaling the whole step converged from 4 of 16 starting
  guesses; per-node limits converged from all 16. Near the solution the limits
  are inactive, so Newton's fast convergence is kept.
- **Line search**: shorten the step until the residual $\lVert\mathbf F\rVert$
  actually decreases.

Validation case V-03 deliberately starts from 50 K and 1000 K to test this.

## 2.6 When to stop: convergence criteria

An iterative solver needs a stopping rule. Common choices:

- **Step size**: $\max_i |\Delta T_i| \lt \varepsilon_T$ (e.g. $10^{-6}$ K).
  Easy to interpret.
- **Residual**: $\max_i |F_i| \lt \varepsilon_Q$ in watts. Tells you how far each
  node is from energy balance.
- **Global energy balance**: total heat into the boundaries equals total heat
  generated. Engineering reports often state this as a percentage error; it
  catches modelling errors as well as numerical ones.

A small step does not always mean a small residual (and vice versa) when the
problem is badly scaled, so robust codes check more than one. Whatever you
choose, write it down: "converged" is meaningless without the criterion.

## 2.7 Symmetry, and why it matters for the linear solver

Each Newton or Picard iteration solves a linear system. The structure of that
matrix decides which linear solvers you can use.

**The conductance matrix is symmetric.** $G_{ij} = G_{ji}$: the same link
carries heat both ways. It is also **positive semi-definite**:

```math
\mathbf T^\top \mathbf K\,\mathbf T = \sum_{\text{links}} G_{ij}\,(T_i - T_j)^2 \ \ge 0
```

This is the second law of thermodynamics in matrix form: heat only flows
downhill. The full $\mathbf K$ stays semi-definite (a uniform temperature
change costs nothing). Remove the rows and columns of the boundary nodes: if
every connected group of diffusion nodes has a path of links to a boundary
node, the remaining block $\mathbf K_{ff}$ is positive definite and the
solution is unique. `solve_steady` checks this path condition first. This structure brings three benefits:

1. **Cholesky factorisation** can be used: about half the work of a general LU
   factorisation and stable without pivoting.
2. **Conjugate gradient (CG)**, a fast iterative method, works for very large
   sparse models (tens of thousands of nodes and more).
3. **Eigenvalues are real.** Chapter 3 shows this means a thermal network can
   only decay, never oscillate on its own. If a numerical solution oscillates,
   blame the method, not the physics.

**The Newton Jacobian with radiation is not symmetric.** The entry
$\partial F_i / \partial T_k$ contains $T_k^3$, while
$\partial F_k / \partial T_i$ contains $T_i^3$. Cholesky and CG no longer apply;
you need a general LU factorisation or an iterative method such as GMRES.

**The Picard matrix stays symmetric**, because
$(T_i + T_j)(T_i^2 + T_j^2)$ does not change when $i$ and $j$ swap.

That is the real trade-off between the two methods:

| | Picard | Newton |
|---|---|---|
| Matrix per iteration | Symmetric positive definite | Non-symmetric |
| Cost per iteration | Lower | Higher |
| Iterations | Many (linear convergence) | Few (quadratic convergence) |
| Far from the solution | Often diverges unless under-relaxed | Needs step limits or a good guess |

**What this means for a small model.** For up to a few hundred nodes, a dense
LU solve (`numpy.linalg.solve`) takes microseconds to milliseconds; symmetry
makes no practical difference and Newton is the natural choice. Matrix
structure starts to matter at $10^4$ nodes and above, where sparse storage and
specialised solvers become necessary. Know the reasoning, but do not optimise
before you need to.

## 2.8 The Jacobian keeps coming back

The same matrix appears in several other places.

**Implicit time stepping** (chapter 3). Every time step is a small
steady-state-like problem with Jacobian $\mathbf C/\Delta t - \mathbf J$.

**Sensitivity.** How much does a temperature change if a parameter $p$ (a
conductance, an emissivity) changes? Differentiating $\mathbf F(\mathbf T, p)=0$
with respect to $p$ gives

```math
\frac{\partial \mathbf T}{\partial p} = -\mathbf J^{-1}\,\frac{\partial \mathbf F}{\partial p}.
```

**Test correlation.** Fitting model parameters to measured temperatures uses
exactly these sensitivities (Gauss–Newton and related methods).

## 2.9 Exercises

Work through these before implementing a steady-state solver.

1. Derive $\partial F_i / \partial T_i$ for a node with conduction and radiation
   links.
2. Derive $\partial F_i / \partial T_k$ for $k \neq i$. What is it if $i$ and
   $k$ are not linked?
3. Show that $\mathbf J$ is symmetric for conduction only and not symmetric
   with radiation. What does this change for the choice of linear solver?
4. A diffusion node is linked to a boundary node. Where does that link
   contribute to $\mathbf J$, and where does it not?
5. Single node: $F(T) = q - \sigma R (T^4 - T_s^4)$ with $q = 10$ W,
   $R = 0.01$ m², $T_s = 3$ K. Write the Newton update explicitly. Starting
   from 50 K, roughly where does the first step land? Sketch the curve and the
   tangent.
6. Write down the global energy balance check for a steady solution in terms
   of the net heat into each node.
