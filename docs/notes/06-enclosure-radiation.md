# 6. Radiation inside an enclosure

[Chapter 5](05-environmental-loads.md) followed sunlight and Earth radiation
to the outside of a spacecraft. Inside a box, a warm board can also heat
a panel across a vacuum gap. Some of the radiation reaches the panel
directly. Some arrives after a reflection from another wall.

**Worked question.** A spherical heater dissipates 4 W inside a shell
held at 280 K. A support provides a conductive path to the shell. How
much power travels through the support, and how much crosses the gap?
The answer depends on geometry, surface properties and temperature.

## 6.1 What does a surface see?

A view factor $F_{ij}$ is the fraction of diffuse power leaving surface
$i$ that reaches surface $j$ directly. For uniform emission from the
source, write the double area integral as

```math
F_{ij}=\frac{1}{A_i}\int_{A_i}\int_{A_j}
V_{ij}\frac{\cos\theta_i\cos\theta_j}{\pi r^2}\,dA_j\,dA_i .
```

Here $r$ joins two points on the surfaces. Each angle is measured from
the normal pointing into the gap towards the other point. Set $V_{ij}=1$
only for mutually facing points with a clear line of sight. Otherwise
set it to zero. A support that blocks a significant part of the view
would have to enter the geometry.

Interchange the two points in the integral. The kernel stays the same,
so $A_i F_{ij}=A_j F_{ji}$. This is **reciprocity**. In a closed cavity
each ray ends somewhere, giving **closure**, $\sum_j F_{ij}=1$.
A concave surface can see itself.

Take concentric spheres. The heater has area $A_1=0.02$ m². The inside
of the shell has area $A_2=0.08$ m². Every ray leaving the heater hits
the shell, so $F_{12}=1$. Reciprocity gives $F_{21}=0.25$, and closure
gives the rest.

```math
F=\begin{bmatrix}0&1\\0.25&0.75\end{bmatrix}.
```

The shell sends three quarters of its diffuse outgoing power back to
itself. Setting both diagonal entries to zero would lose that power.

## 6.2 Follow the reflections

Assume opaque, grey, diffuse surfaces separated by a transparent medium.
Use one uniform temperature and radiosity per surface. Let $H_i$ denote
incoming irradiance and $J_i$ total outgoing radiosity, both in W/m².
Define $E_i=\sigma T_i^4$ using absolute temperatures in kelvin.
Reciprocity lets us express the incoming flux using row $i$ of $F$.

```math
H_i=\sum_j F_{ij}J_j+f_i E_s,\qquad
f_i=1-\sum_j F_{ij}.
```

The optional opening sees a black boundary at temperature $T_s$. For
the spheres $f_i=0$. Each surface emits and reflects, so

```math
J_i=\varepsilon_i E_i+(1-\varepsilon_i)H_i,\qquad
q_i=A_i(J_i-H_i).
```

Positive $q_i$ means heat leaving the surface. The solver's net input
uses the opposite sign. Fix the geometry and emissivities. These
equations are linear in the blackbody powers, even though those powers
vary with the fourth power of temperature.

With $D=\mathrm{diag}(\varepsilon_i)$, gather the unknown radiosities.

```math
[I-(I-D)F]J=DE+(I-D)fE_s .
```

Solving for the response to each unit blackbody power gives exchange
areas $R_{ij}$ in m². The contribution from a path and from its reverse
has the same area weighting by reciprocity. Equal temperatures give
zero net heat. Together these properties let the solver use symmetric
pairwise links, plus a link to the black boundary where applicable.

```math
q_i=\sigma\sum_{j\ne i}R_{ij}(T_i^4-T_j^4)
+\sigma R_{i,s}(T_i^4-T_s^4).
```

For black surfaces $J_i=E_i$ and $R_{ij}=A_i F_{ij}$ for distinct
surfaces. A perfect diffuse reflector has $J_i=H_i$, hence zero net
heat, but can change the exchange between other surfaces. A sealed
group of perfect reflectors with no absorbing exit makes the radiosity
system singular. The library rejects such a group.

## 6.3 A calculation you can reproduce

For two surfaces only, write the three drops in blackbody power per
unit area across emission, the gap and absorption. The same net power
$q$ passes through all three.

```math
E_1-E_2=q\left(
\frac{1-\varepsilon_1}{A_1\varepsilon_1}
+\frac{1}{A_1F_{12}}
+\frac{1-\varepsilon_2}{A_2\varepsilon_2}
\right).
```

For $F_{12}=1$, $\varepsilon_1=0.80$ and $\varepsilon_2=0.60$, the
quantity in parentheses is $1/R$. It gives $R=0.01411765$ m².
With support conductance $G=0.10$ W/K and shell temperature $T_b$,
the heater balance is

```math
Q=G(T-T_b)+\sigma R(T^4-T_b^4).
```

For positive $G$, $R$ and $Q$, the right side increases with positive
$T$. It is zero at $T_b$ and exceeds $Q$ at $T_b+Q/G$. This brackets a
unique positive root between 280 and 320 K. The example uses the nodal
Newton solver. V-24 separately brackets the scalar root.

```bash
python examples/enclosure_uncertainty.py
```

| Result | Nominal value |
|---|---:|
| Heater temperature | 302.32694 K |
| Conduction through support | 2.23269 W |
| Thermal radiation to shell | 1.76731 W |
| Total heat rejected | 4.00000 W |

The fixed shell removes the full 4 W. Its own temperature is a prescribed
boundary. To predict that temperature, supply its heat capacity and a
physical path to an external sink.

## 6.4 From spheres to a CubeSat

The example uses `add_enclosure` with the analytic matrix. In a box
containing a stack, the stack blocks some panel-to-panel views.
Use all the surfaces in one scene. Computing each pair as an isolated
two-surface enclosure would assign several different destinations to
the same reflected energy.

For flat rectangular surfaces the package can launch rays from uniform
positions with cosine-weighted directions. For a raw hit fraction $p$
from $N$ independent rays, the standard deviation is
$\sqrt{p(1-p)/N}$ when $p$ denotes the true probability. Estimates for
one row share the same rays. Seeing zero hits is inconclusive for a
small view.

1. Supply inward-facing rectangles in body coordinates. Include both
   sides of an internal sheet that can intercept rays from either side.
2. Check raw escape counts. Use `enforce="closed"` only for a sealed
   scene. For openings use `enforce="open"` and verify their destinations.
   The library models the missing fraction as a view of one black sink.
3. Compare several ray counts and seeds. Enforcing closure and reciprocity
   couples the fitted entries. The raw counting formula no longer gives
   their individual uncertainties.
4. Subdivide a panel when local temperatures matter. Recompute the views
   and compare the temperature of the same physical region on both meshes.
   A panel mean alone cannot bound the hottest cell.

The 3U example maps several isothermal faces to a common stack node.
Temperature differences between those faces are then zero by construction.
Specular surfaces and strong within-face variations require further
modelling. See V-15 through V-20 and decisions D-023 to D-028.

## Exercises

1. Double only the shell area. What happens to $F_{21}$, $F_{22}$ and
   the heater temperature? Check the sign using the expression for $1/R$.
2. Set both emissivities to one. Predict the exchange area before running
   the model. What happens to the power split?
3. Set the heater emissivity to zero and retain the conductive support.
   What is the steady temperature? What changes if the support is removed?

## Reading and next step

- [MIT 10.302, Radiation Exchange](https://web.mit.edu/10.302/www/Fall1999/review2.pdf)
  covers view factors and diffuse-grey enclosures.
- The example and reference are in `examples/enclosure_uncertainty.py`
  and `tests/enclosure_reference.py`. D-024 describes the link reduction.
- [Chapter 7](07-uncertainty-and-correlation.md) asks how much the
  302.33 K prediction moves when the inputs change.
