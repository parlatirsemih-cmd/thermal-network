# 1. Thermal networks: the idea

These notes explain the physics and numerics behind `thermal-network` from the
ground up. They assume first-year calculus and physics, nothing more. If you
have taken a heat transfer course, chapter 1 will be a review with a different
point of view; chapters 2 and 3 are about *solving* the equations, which most
courses only touch on; chapters 4 and 5 bring in the orbit and the heat loads
it sets. Chapters 6 and 7 cover internal radiation and the evidence behind
a temperature estimate.

Chapters:

1. Thermal networks: the idea (this chapter)
2. [Steady state: solving for equilibrium](02-steady-state.md)
3. [Transient: following temperatures in time](03-transient.md)
4. [Orbit, eclipse and attitude](04-orbit-and-attitude.md)
5. [Environmental loads: Sun, albedo and Earth IR](05-environmental-loads.md)
6. [Radiation inside an enclosure](06-enclosure-radiation.md)
7. [Uncertainty and model correlation](07-uncertainty-and-correlation.md)

---

## 1.1 The problem

Every electronic box and every spacecraft has temperature limits. A battery
may need to stay between roughly 0 °C and 40 °C, a camera detector may need to
be cold, a propellant line must not freeze. The thermal engineer has to answer
one question over and over:

> Given the heat sources, the materials and the environment, what will the
> temperature of each part be, and how does it change over time?

The exact answer comes from the **heat equation**, a partial differential
equation for the temperature field $T(x, y, z, t)$ inside every solid:

```math
\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T) + \dot q
```

where $\rho$ is density, $c_p$ specific heat, $k$ thermal conductivity and
$\dot q$ internal heat generation per volume. Solving this in full 3D, for a
whole spacecraft, with radiation between hundreds of surfaces, over many orbits,
is expensive. A finite element model can do it, but it takes a long time to
build, and it is hard to see *why* a part is hot.

The **thermal network** (also called the *lumped-parameter* or *nodal* method)
trades spatial detail for speed and insight. It is the standard method for
spacecraft thermal analysis.

## 1.2 The node

A **node** is a piece of the system that we treat as having **one single
temperature**. It might be a whole circuit board, a quarter of a panel, a
battery cell, or the tip of a bracket. Inside the node, we assume the
temperature is uniform; the node's temperature represents the average.

Why is that allowed? Because heat spreads quickly through a piece of material
that is small, thin or highly conductive, compared with how fast heat enters or
leaves it through its surface. The **Biot number** measures this:

```math
\mathrm{Bi} = \frac{h L_c}{k}
```

with $h$ the heat transfer coefficient at the surface, $L_c$ a characteristic
length (volume divided by surface area) and $k$ the conductivity. If
$\mathrm{Bi} \lesssim 0.1$, the temperature inside is nearly uniform and one
node is a good approximation (Incropera, *lumped capacitance method*). If not,
split the part into more nodes. The number holds for the length and the
boundary conditions it was computed with: for a thin panel, Bi based on its
thickness says the temperature is uniform *through* the panel, not *along*
it. A local heat source on the panel (a component, a heater) still makes
in-plane gradients, which need their own check.

Choosing nodes is an engineering decision, not a mathematical one. More nodes
give more spatial detail but more input data to get right and more to check.
A good model has nodes where you need answers (a sensor location, a component
with a limit) and where temperatures actually differ.

## 1.3 Heat capacity: how a node stores energy

Each node can store thermal energy. Its **heat capacity** is

```math
C = m\, c_p \qquad [\mathrm{J/K}]
```

the energy needed to raise the node's temperature by one kelvin. A node with
large $C$ (a thick aluminium plate) changes temperature slowly; a node with
small $C$ (a thin film, a small chip) reacts almost instantly.

*Example (illustrative numbers):* a 0.1 kg aluminium plate with
$c_p \approx 900\ \mathrm{J/(kg{\cdot}K)}$ has $C \approx 90\ \mathrm{J/K}$.
Supplying 9 W for 10 s, with no losses, warms it by 1 K. Always take $c_p$ for
your actual alloy from a datasheet or a reference table (e.g. Incropera,
Appendix A); it also varies with temperature.

## 1.4 Conduction links

Heat flows through solids from hot to cold. **Fourier's law** for a slab of
cross-section $A$ and length $L$ gives the heat flow

```math
Q = \frac{k A}{L}\,(T_a - T_b) = G\,(T_a - T_b)
\qquad
G = \frac{k A}{L} \quad [\mathrm{W/K}]
```

$G$ is the **conductance** of the link: how many watts flow per kelvin of
temperature difference. Its inverse $R_\mathrm{th} = 1/G$ is the **thermal
resistance**.

*Example:* two nodes on an aluminium strip 100 mm wide and 2 mm thick, with
node centres 50 mm apart. With an illustrative $k = 150\ \mathrm{W/(m{\cdot}K)}$
(aluminium alloys span roughly 100–240 W/(m·K); check yours),
$G = 150 \times (0.1 \times 0.002) / 0.05 = 0.6\ \mathrm{W/K}$.

The **electrical analogy** helps a lot:

| Thermal | Electrical |
|---|---|
| Temperature $T$ [K] | Voltage [V] |
| Heat flow $Q$ [W] | Current [A] |
| Conductance $G$ [W/K] | Conductance [S] |
| Heat capacity $C$ [J/K] | Capacitance [F] |

So resistances in series add ($R_\mathrm{th} = R_1 + R_2$) and conductances in
parallel add ($G = G_1 + G_2$), exactly like in a circuit.

Two practical sources of conductance that are not plain slabs:

- **Contact (interface) conductance** where two parts are bolted or bonded:
  $G = h_c A$, with $h_c$ the contact conductance per area. It depends strongly
  on pressure, surface finish and filler, and is one of the most uncertain
  numbers in any model. When a model is correlated against test data, contact
  conductances are often among the first parameters adjusted.
- **Conductance through a long path** (a strap, a harness, a bracket): sum the
  resistances of its parts in series.

Conduction is **linear**: double the temperature difference, double the heat
flow. That makes it easy to solve.

## 1.5 Radiation links

Every surface emits thermal radiation. A perfect emitter (a *black body*)
emits $\sigma T^4$ per unit area, where
$\sigma = 5.670374419 \times 10^{-8}\ \mathrm{W{\cdot}m^{-2}{\cdot}K^{-4}}$ is the
Stefan–Boltzmann constant. At 300 K that is about 459 W/m². Real surfaces emit
a fraction $\varepsilon$ of that; $\varepsilon$ is the **emissivity**
(between 0 and 1; white paint is high, polished metal is low).

In vacuum there is no air, so no convection. Radiation is often the *only* way
a spacecraft can reject heat to space. That is why it matters so much here.

The net radiative exchange between two surfaces $a$ and $b$ depends on:

- their temperatures, through $T^4$,
- their emissivities,
- their areas,
- the **view factor** $F_{ab}$: the fraction of radiation leaving $a$ that
  arrives directly at $b$ (pure geometry).

In these notes all of that is collected into one number per link, the
**radiative exchange factor** $R_{ab}$ [m²]:

```math
Q_{a \to b} = \sigma\, R_{ab}\,\left(T_a^4 - T_b^4\right)
```

Common cases, for gray, diffuse surfaces (Incropera, radiation exchange
between surfaces):

| Situation | $R$ |
|---|---|
| Small convex surface seeing a large enclosure or deep space | $\varepsilon A$ |
| Two large parallel plates, area $A$ | $\dfrac{A}{1/\varepsilon_1 + 1/\varepsilon_2 - 1}$ |
| General two-surface enclosure | $\left[\dfrac{1-\varepsilon_1}{\varepsilon_1 A_1} + \dfrac{1}{A_1 F_{12}} + \dfrac{1-\varepsilon_2}{\varepsilon_2 A_2}\right]^{-1}$ |

Deep space is modelled as a boundary node at about 3 K.

Radiation is **nonlinear** because of $T^4$. This single fact drives most of
the numerical methods in chapters 2 and 3.

A useful trick: near a temperature $T$, a radiation link behaves *like* a
conduction link with conductance

```math
G_\mathrm{rad} \approx 4 \sigma R\, T^3
```

(the derivative of $\sigma R T^4$). For $R = 0.0085\ \mathrm{m^2}$
($\varepsilon = 0.85$, $A = 0.01\ \mathrm{m^2}$) at 300 K this is about
0.052 W/K; at 250 K only 0.030 W/K. Radiation gets "weaker" as things get
colder, which is why cold cases are often hard to keep warm.

## 1.6 Heat loads and boundary nodes

A **heat load** $q$ [W] is energy put directly into a node: electrical
dissipation of a component, a heater, or absorbed sunlight. In these notes
loads are constant; time-varying loads (for example orbital heating) enter the
same equations as $q_i(t)$.

A **boundary node** has a prescribed temperature that does not change no matter
how much heat flows into it. Deep space at 3 K is the classic example; a
temperature-controlled test fixture or a large structure that barely changes
temperature are others. Mathematically it is a node with infinite heat
capacity.

For a steady state, every connected group of diffusion nodes needs a path
of links to a boundary node; one boundary node somewhere in the model is not
enough if part of the network is not linked to it. Without such a path,
energy has nowhere to go: with heat input the temperatures of that group
rise forever, and without it its steady temperatures are not unique.
Chapter 2 shows how this appears in the mathematics. A transient run needs
no boundary node: it starts from the initial temperatures, and an insulated
model simply keeps its energy.

## 1.7 The energy balance: one equation per node

Now put it together. For each non-boundary node $i$ (we call these
**diffusion nodes**), energy conservation says:

> rate of energy stored = heat generated + heat flowing in from all neighbours

```math
C_i \frac{dT_i}{dt}
= q_i
+ \sum_j G_{ij}\,(T_j - T_i)
+ \sigma \sum_j R_{ij}\,\left(T_j^4 - T_i^4\right)
```

Each term flows *into* node $i$ when the neighbour $j$ is hotter. This is
Kirchhoff's current law with a capacitor at every node. We write the
right-hand side as $F_i(\mathbf T)$, the **net heat into node $i$**, so the
whole model is

```math
\mathbf C\,\frac{d\mathbf T}{dt} = \mathbf F(\mathbf T)
```

That is all a thermal network is: a set of coupled ordinary differential
equations (ODEs), one per node. (In the `thermal-network` package,
`net_heat(model, T)` computes $\mathbf F(\mathbf T)$.)

Relation to the heat equation: if you cut a solid into small cells and apply
this balance to each cell, you get the finite-difference (or finite-volume)
form of the heat equation. A thermal network is the same idea with cells chosen
by the engineer instead of a mesh generator.

## 1.8 Worked example

A heater dissipates $q = 10$ W. It is conducted to a radiator through
$G = 1$ W/K, and the radiator radiates to deep space (3 K) with
$R = 0.01$ m².

```mermaid
graph LR
  H["heater<br/>q = 10 W"] -- "G = 1 W/K" --> RAD["radiator"]
  RAD -- "R = 0.01 m²" --> S["space<br/>3 K (boundary)"]
```

What are the steady temperatures?

At steady state nothing changes, so all 10 W must flow from the heater to the
radiator, and then from the radiator to space. The heat goes through the two
links in series. Start at the end that is known:

```math
10 = \sigma \times 0.01 \times \left(T_\mathrm{rad}^4 - 3^4\right)
\;\Rightarrow\;
T_\mathrm{rad} = \left(\frac{10}{\sigma \times 0.01} + 81\right)^{1/4}
\approx 364.4\ \mathrm{K}
```

```math
10 = 1 \times (T_\mathrm{heater} - T_\mathrm{rad})
\;\Rightarrow\;
T_\mathrm{heater} \approx 374.4\ \mathrm{K}
```

This is validation case V-03 in `VALIDATION.md`. It only works by hand because
the network is a simple chain. As soon as there are loops (node A connects to
B and C, and B connects to C), you need the solvers of chapter 2.

## 1.9 Assumptions and their limits

| Assumption | When it breaks | What to do |
|---|---|---|
| Each node is isothermal | Large Biot number, steep gradients | More nodes |
| Constant material properties | Large temperature range | Temperature-dependent $k$, $c_p$ |
| Gray, diffuse surfaces | Solar vs infrared optical properties differ | Separate solar absorptivity and infrared emissivity |
| $R$ is supplied by the user | Complex geometry, shadowing | Compute view factors, e.g. by Monte Carlo ray tracing |
| No convection | Ground tests in air | Add convective conductances $hA$ for test cases |

How many nodes is "more"? Validation case V-18 in `VALIDATION.md` measures
it on two analytic cases: the error falls as $1/N^2$ when a part is split into
$N$ nodes, and for its fin ($mL = 1$) a single node draws 12.5 % less heat
from the base than the exact solution. Where the worst node sits depends on
the case: in the fin it is the one next to the base, linked to its fixed
temperature through half a cell; in the slab it is in the middle, and the
node next to the wall has the smallest error.

A model is only as good as its inputs. The most uncertain inputs are usually
contact conductances, emissivities and the node breakdown itself. This is why
validation against analytic cases and against measurements is part of any
serious thermal analysis, not an afterthought.

## 1.10 Exercises

1. A 2 mm thick aluminium plate, 100 mm × 100 mm, is heated at one edge. Using
   the Biot number with a radiative $h \approx 4\sigma\varepsilon T^3$ at
   300 K and $\varepsilon = 0.85$, is one node enough through the
   *thickness*? Along the *length*? (Use a conductivity from a reference table
   and state which.)
2. In the worked example, double $G$ to 2 W/K. Which temperature changes and
   which does not? Why?
3. Two plates face each other, $\varepsilon_1 = \varepsilon_2 = 0.1$
   (polished). By what factor is $R$ smaller than for two black plates?
   What does this tell you about using polished surfaces?
4. Why does the model need at least one boundary node? Answer in one sentence
   of physics, not mathematics.
