# 5. Environmental loads: Sun, albedo and Earth IR

[← 4. Orbit and attitude](04-orbit-and-attitude.md) ·
[1. Thermal networks](01-thermal-networks.md)

Chapter 4 gave the geometry: where the spacecraft is, where the Sun is, and
which way each surface faces. This chapter turns that geometry into heat
loads, explains where the hot and cold environment values come from, and
ends with the workflow of a hot/cold analysis as done in
`examples/cubesat_3u.py`. Numbers are printed by
`experiments/orbit_notes.py` unless another source is given.

## 5.1 The energy balance of an external surface

An external surface of area $A$ exchanges energy with three sources and with
deep space:

```math
Q_\text{in} =
\underbrace{\alpha S A \max(0, \hat n\cdot\hat s)}_\text{direct Sun}
+ \underbrace{\alpha\, a\, S A\, F_a}_\text{albedo}
+ \underbrace{\varepsilon\, q_\text{IR} A\, F_E}_\text{Earth IR},
\qquad
Q_\text{out} = \varepsilon\sigma A\left(T^4 - T_\text{space}^4\right).
```

The direct Sun term is zero in eclipse. Symbols:

- $S$: solar flux [W/m²]; $a$: Earth albedo, the fraction of sunlight the
  Earth reflects; $q_\text{IR}$: Earth infrared flux, the outgoing longwave
  radiation (OLR) [W/m²];
- $F_a$, $F_E$: albedo and Earth view factors of the surface (sections
  5.4–5.5);
- $\alpha$: **solar absorptivity**, the fraction of sunlight absorbed;
  $\varepsilon$: **infrared emissivity**.

Why two optical properties? Sunlight peaks around 0.5 µm, while a surface
at room temperature emits around 10 µm. A coating can behave very
differently in the two bands, so one number is used for each band (the
"two-band" or "grey in each band" model). By Kirchhoff's law a surface
absorbs infrared as well as it emits it, which is why $\varepsilon$ multiplies
the Earth IR load. Reflected sunlight (albedo) has the solar spectrum, so it
is absorbed with $\alpha$.

In the network, $Q_\text{in}(t)$ is the load table of the surface's node and
$Q_\text{out}$ is a radiative link $R = \varepsilon A$ to a 3 K boundary node
(`Surface.add_to`, D-015).

**What α/ε does.** A flat plate facing the Sun with an insulated back
reaches $\alpha S = \varepsilon\sigma T^4$, so

```math
T = \left(\frac{\alpha}{\varepsilon}\,\frac{S}{\sigma}\right)^{1/4}.
```

| Coating | α | ε normal | ε | α/ε | T |
|---|---|---|---|---|---|
| TRW solar cell | 0.86 | 0.82 | 0.781 | 1.10 | 403 K (130 °C) |
| Black anodize with sealer, 1.5 mils | 0.73 | 0.86 | 0.815 | 0.90 | 383 K (110 °C) |
| Clear anodize, Type 2 Class 1 | 0.43 | 0.67 | 0.658 | 0.65 | 354 K (81 °C) |

*Table 5.1. Sun-facing plate, back insulated, S = 1360.8 W/m². Measured α and
normal ε: Kauder, NASA/TP-2005-212792, Table 4.7 (solar cell) and Table 4.4
(anodize). The hemispherical ε is computed from the normal one, see below.*

**Normal or hemispherical ε.** A portable reflectometer measures the emissivity
$\varepsilon_n$ normal to the surface, and that is what most tables list. A plate
radiates in all directions, and the network needs the average over the hemisphere:

```math
\varepsilon = 2\int_0^{\pi/2} \varepsilon(\theta)\cos\theta\,\sin\theta\,d\theta.
```

At grazing angles a non-metal reflects more and emits less, and a bare metal emits
more. Fresnel's equations for a smooth, opaque surface give $\varepsilon(\theta)$
from the refractive index, and the index follows from $\varepsilon_n$.

| | | | | | |
|---|---|---|---|---|---|
| non-metal, $\varepsilon_n$ | 0.50 | 0.60 | 0.80 | 0.92 | 0.99 |
| $\varepsilon/\varepsilon_n$ | 1.028 | 1.000 | 0.956 | 0.943 | 0.961 |
| bare metal, $\varepsilon_n$ | 0.03 | 0.14 | 0.30 | | |
| $\varepsilon/\varepsilon_n$ | 1.280 | 1.177 | 1.084 | | |

*Table 5.2. Hemispherical over normal emissivity, `hemispherical_emissivity`
(V-32, D-052).*

Taking $\varepsilon_n$ for $\varepsilon$ makes the plate with solar cells 5 K too
cold. Real coatings are rough, or thin and partly transparent, so the conversion is an
estimate. For 5 mil silver coated Teflon it gives 0.769, and calorimetry gave 0.76
(V-32b).

Coatings with the same name can have very different values: Kauder's table
lists many black and many clear anodize entries, depending on the alloy, the
process and the thickness. Without a measured value for your own part, the
row you pick from the source decides the result, so always quote the full
row name.

The temperature depends only on the ratio α/ε, to the power ¼: halving α/ε
lowers the temperature by 16 %. Choosing coatings is the first and cheapest
thermal control tool.

## 5.2 Direct sunlight

At the Earth's mean distance the solar flux is 1360.8 W/m² (Kopp and Lean
2011). The Earth–Sun distance varies by ±1.7 % over the year, which changes
the flux by ±3.4 %. The design environments use 1407.6 W/m² for hot cases
and 1316.0 W/m² for cold cases (D-017).

The geometric factor is $\max(0, \hat n\cdot\hat s)$ with $\hat n$ and
$\hat s$ in the same frame (chapter 4). It is cut at zero: a surface facing
away from the Sun receives nothing, it does not *lose* sunlight.

## 5.3 Earth infrared

The Earth radiates in the infrared like a body at roughly 250 K. The TM's
mean OLR values are 211–246 W/m² depending on the inclination band (234 W/m²
for 30–60°), with large local variations: clear deserts emit much more than
cold cloud tops (section 5.6).

The **Earth view factor** $F_E$ is the view factor from a small flat surface
to a sphere. With $\gamma$ the angle between the normal and the direction to
the Earth's centre, $H = r/R_s$ the distance to the centre in sphere radii,
and $\varphi = \arcsin(1/H)$ the angular radius of the sphere:

**Whole cap in front of the surface**, $\gamma \le \pi/2 - \varphi$:

```math
F_E = \frac{\cos\gamma}{H^2}.
```

**Cap partly behind the surface**, $\pi/2 - \varphi \lt \gamma \lt \pi/2 + \varphi$,
with $x = \sqrt{H^2-1}$ and $y = -x\cot\gamma$:

```math
F_E = \frac{\cos\gamma\,\arccos y - x\sin\gamma\sqrt{1-y^2}}{\pi H^2}
    + \frac{1}{\pi}\arctan\frac{\sin\gamma\sqrt{1-y^2}}{x}.
```

**Earth entirely behind the surface**: $F_E = 0$.

This is the closed form for an arbitrarily tilted element (Howell's catalog,
B-43; Cunningham 1961), checked against a numerical integral over the
visible cap in V-10. At 400 km a nadir face has $F_E = 0.894$ and a side
face 0.296 (with the 30 km source sphere of section 5.5).

For a nadir-pointing spacecraft $\gamma$ is fixed, so the Earth IR load is
constant along the orbit; in eclipse it is the only external load.

## 5.4 Albedo

Sunlight reflected by the Earth reaches the spacecraft only from the sunlit
part of the Earth that it can see. The Earth is modelled as a **Lambertian**
(diffuse) reflector with a uniform albedo $a$: a ground element lit at local
solar zenith angle $\theta_P$ reflects $a S \cos\theta_P$ per unit area,
evenly in all directions. Summing over the visible cap gives the **albedo
factor**

```math
F_a = \frac{1}{\pi}\int_\text{visible cap}
\max(0, \hat P\cdot\hat s)\,
\frac{\max(0,\cos\theta_1)\cos\theta_2}{d^2}\,dA ,
```

where $\hat P$ is the outward normal of the ground element, $d$ its distance
to the surface, $\theta_1$ the angle at the surface between its normal and
the line to the ground element, and $\theta_2$ the angle at the ground
between $\hat P$ and the same line. The load is $\alpha\,a\,S A F_a$.

**The simple model.** A common shortcut is

```math
F_a \approx F_E(\gamma)\,\max(0, \cos\theta_{ss}),
```

the Earth view factor times the cosine of the solar zenith angle *below the
spacecraft* (chapter 4). Even for a nadir face with the Sun overhead it is
not exact: ground points near the edge of the visible cap see the Sun at a
slant and reflect less than the point below, which the simple model ignores.
It overestimates there by 0.4 % at 400 km, 1.6 % at 1000 km and 7.5 % at
3500 km (spherical Earth of radius $R_E$, as in R-01b); in the R-01b figure
the grey line lies above the θ_s = 0 readings at high altitude. Beyond that,
it ignores two things:

1. **the terminator**: beyond $\theta_{ss}$ = 90° the spacecraft still sees a
   sunlit strip of the Earth, so the true $F_a$ is not zero there;
2. **the azimuth**: a tilted surface facing the sunlit side of the cap gets
   more albedo than one facing the dark side, but the simple model gives both
   the same value.

The second point matters most. At 400 km and β = 60°, the orbit-average
albedo load of the Sun-side orbit-normal face is 1.57 times that of the
shade-side face, while the simple model gives them the same: −19 % and
+27 % errors, on the face where a radiator typically goes (D-016,
`experiments/albedo_models.py`).

**What the code does.** `orbital_loads` evaluates the integral above on a
fixed 128 × 256 grid over the visible cap (Gauss–Legendre in the polar
angle, midpoint rule in azimuth). The cap is fixed in the local frame for any
attitude, so the integration points and weights are computed once; from row
to row the sunlit weight $\max(0, \hat P\cdot\hat s)$ changes, and for an
attitude fixed in inertial space also the surface's view of each point. The
grid error is at most 7·10⁻⁶ on $F_a$ over the 64 cases of V-12. The simple model is kept as an option for hand checks
and for comparison with older data.

**Validation.** R-01a compares the orbit-average loads of a cube with NASA's
TSS Monte Carlo results (within 0.22 %); R-01b compares the albedo factor of
a tilted plate, for three Sun angles and three azimuths, with Convair's
numerical integration (Ballinger and Christensen 1961) as reproduced in NASA
TN D-2750, Figure 18 (within 0.010; the figure is in the README). See
`VALIDATION.md`.

**No albedo in eclipse.** No switch is needed: from inside the shadow no
sunlit part of the Earth is visible, so the integral is zero by geometry
(D-016).

## 5.5 Where the Earth's radiation comes from: the 30 km sphere

Albedo and OLR are measured by satellites at the top of the atmosphere, not
at the ground. Following the TM (§3.2, §3.4.1), albedo and Earth IR are
emitted from a sphere of radius $R_E$ + 30 km
(`Environment.source_altitude`, no default; D-017). The shadow is still a
cylinder of radius $R_E$ (chapter 4). The source sphere is a little larger
than the Earth, so the spacecraft sees it under a slightly larger angle
(71.0° instead of 70.2° at 400 km) but its horizon is closer: the visible cap
reaches less far around the sphere. The last sunlit part of the cap therefore
drops out of view slightly *before* eclipse entry, and albedo fades out
there.

## 5.6 Hot and cold design environments

Albedo and OLR are not constants. Over a clear ocean the albedo is low;
over a hot, clear desert the OLR is high; over thick clouds the albedo is
high and the OLR low, because cloud tops are cold. A short pass over an
extreme region heats or cools thin parts of the spacecraft; massive parts
only feel the average over a longer time.

NASA/TM-2001-211221 (Anderson, Justus, Batts 2001) turned years of ERBE
satellite data into design values (`design_environments`, D-017):

- **three inclination bands** (up to 30°, 30–60°, above 60°);
- **seven averaging times**, from 16 s to 24 h. A part with thermal time
  constant τ should be analysed with extremes averaged over about τ: shorter
  averages give more extreme values;
- **six cases**: three cold (minimum albedo, minimum OLR, minimum combined)
  and three hot (maximum albedo, maximum OLR, maximum combined). Each case is
  an albedo–OLR **pair** that occurred together; albedo and OLR are never
  mixed across pairs, because "maximum albedo with maximum OLR" does not
  happen.

| Case | 128 s: albedo, OLR | 5400 s (one orbit): albedo, OLR |
|---|---|---|
| cold albedo | 0.06, 273 W/m² | 0.16, 239 W/m² |
| cold combined | 0.15, 213 W/m² | 0.19, 218 W/m² |
| cold OLR | 0.38, 155 W/m² | 0.30, 200 W/m² |
| hot albedo | 0.47, 180 W/m² | 0.31, 204 W/m² |
| hot combined | 0.30, 265 W/m² | 0.26, 257 W/m² |
| hot OLR | 0.22, 331 W/m² | 0.22, 274 W/m² |

*Table 5.3. Design pairs for the 30–60° band (NASA/TM-2001-211221, Table
4.2.3-2). The band means are 0.22 and 234 W/m².*

Notice the clouds in the data: the minimum-OLR case has a *high* albedo
(0.38), and the maximum-albedo case a *low* OLR (180 W/m²). Notice also
how much narrower the range becomes for a one-orbit average.

Further details (D-017):

- **Albedo depends on the Sun angle.** The tabulated $a_0$ is for the Sun
  overhead; at each table row $a = a_0 + c(\theta_{ss})$, with the TM's
  polynomial $c$, clipped at 90°: $c$ = 0.027 at 30°, 0.081 at 60°, 0.314 at
  90°. With the Sun low, the Earth reflects more than a Lambertian surface
  would.
- **All six cases are run**, because which case is the worst depends on the
  surface: a solar-cell face (high α) suffers most from high albedo, a
  radiator (high ε, low α) from high OLR.
- **Averaging time.** `averaging_time(tau)` returns the longest tabulated
  time not longer than τ. The STEM tool recommends the next longer one; ours
  selects shorter windows when the rules differ. Check the actual pairs
  before assuming that every node has a more extreme temperature.
- **Constant extremes.** The chosen pair is held for the whole orbit. The TM
  itself applies short extremes only as pulses, centred on orbit noon in hot
  cases and on orbit midnight in cold cases, over a one-orbit base
  environment, so our envelope is usually harsher than the TM's method.
  Not for every node, though: a pair is an albedo and an OLR value, and a
  short-time hot-albedo pair can have a lower OLR than the one-orbit pair
  (51.6°: 0.47 and 180 W/m² for 128 s, 0.31 and 204 W/m² for 5400 s). A
  surface with α = 0 and ε > 0 that sees the Earth gets less heat from the
  first. How much this moves the envelope of all six cases together has not
  been measured.
- **Sun-synchronous orbits** ($i'$ = 82.6°) fall in the high band. For
  sun-synchronous orbits that stay in daylight (dawn–dusk orbits outside
  their eclipse season) the TM notes that the 6 h and 24 h
  maximum-OLR values of that band include dark-side data and may be about
  15 W/m² too low (footnote of Table 4.2.3-3; `DAYLIGHT_SSO_NOTE`).

## 5.7 A hot/cold analysis, step by step

`examples/cubesat_3u.py` puts chapters 1–5 together for a nine-node 3U
CubeSat at 400 km, 51.6°, nadir pointing (D-020). Many inputs there are
illustrative; the workflow is the point.

1. **Build the network.** Six panels, one electronics stack, one battery
   and a space boundary. Plates and joints conduct heat. For internal
   radiation, trace rays between the six inward panel faces and the six
   outward stack faces. The opaque stack blocks some panel-to-panel paths.
   Enforce closure and reciprocity, then solve the diffuse-grey radiosity
   equations. Each stack face receives different irradiation, even though
   all six have the same temperature. Sum the six heat flows **after**
   solving for reflections. Only exterior surfaces radiate to space. The
   battery exchanges heat with the stack only, through its mount and by
   radiation. Near 0 °C the radiation is the larger of the two: 0.08 W/K
   against 0.05 W/K (D-041).
2. **Time constants.** For each node the local $\tau_i = C_i/|J_{ii}|$
   (chapter 3) picks its averaging time. The slowest *mode* of
   $\mathbf C^{-1}\mathbf J$ says how many orbits the run needs before it
   becomes periodic. They can differ a lot: the stack alone looks like 747 s,
   the battery like 1986 s, but together their slowest mode takes 5082 s.
3. **Loads are linear in the environment.** A load table for unit solar
   flux, unit albedo and unit OLR is computed once per β; each of the six
   cases is then a weighted sum. Solar cells: the electricity they deliver
   leaves the panel and becomes heat again where it is used. Over an orbit
   the two must be equal, or the model creates or destroys energy. With the
   load $P$ and the mean sunlight on the cells $\bar Q_\text{cells}$ (direct
   and albedo), the fraction $f = P/\bar Q_\text{cells}$ leaves as
   electricity and $\alpha_\text{eff} = \alpha - f$. The cell efficiency η,
   relative to the incident sunlight, only limits $f \le \eta$. Output that
   nobody uses stays in the cells as heat. In the example 2.3 W is used:
   $f$ = 0.106 in the coldest battery case, although η = 0.25.
4. **Sweep β** over its full range (±75° here), with the critical β and
   points around it, then refine the steps next to each node's extremes: a
   fixed grid can step over the hottest orbit (in the example it is at the
   critical β, 70.2°, and the original coarse grid missed that point).
5. **Periodic state.** Start from the steady state under orbit-average
   loads; repeat whole orbits until $\max|T(t+P) - T(t)|$ < 0.01 K.
6. **Check the time step.** For each extreme, keep the same node, case
   and β and compare $h = P/180$ with $h/2$ and $h/4$. The largest changes
   relative to $h$ are 0.08 K and 0.11 K. Scaling by 2 and 4/3 respectively
   gives two first-order estimates of the error at $h$ (section 3.5).
   The larger of the two estimates is 0.15 K.
   If either estimate reaches 0.5 K, repeat the entire sweep at half
   the step. This checks the selected extremes.
   It does not bound the time error for every orbit.
7. **Envelope.** For each node, the minimum and maximum over all its runs,
   compared with its limits. In the example all hot extremes but one occur
   at the critical β (±70.2°: no eclipse yet the faces well lit) and all
   cold ones at β = 0° (the longest eclipse).

This sweep keeps one attitude and one power. Neither is a safe default. With
a long edge to the Sun two long faces are lit at once, and the battery of the
example gets 8 K hotter than with nadir pointing. With an end face to the Sun
the cells on the long faces see reflected light only. They cannot feed the heaters,
so the battery has to bridge that attitude until the spacecraft leaves it.
`examples/cubesat_cases.py` runs the attitudes that may last (D-040, D-053).

One node for a whole stack returns its average. That is close to every board as
long as the power is spread out. It is not once a single board takes most of it.
While the example transmits, the transceiver is 16 K hotter than the single
node says (`examples/cubesat_boards.py`, D-044). Heat leaves an inner board
through a few spacers only, here 0.04 W/K, so split a stack before you trust
the margin of a board.

A heater does not warm the spacecraft as a whole. Its electricity comes from the
cells, so the panels get less heat by the same amount. The orbit average of what
leaves the surface depends only on what it absorbs. A heater moves heat to one
unit, and from the sunlit part of the orbit into the eclipse. What it needs is
roughly the conductance to the surroundings times the temperature difference, so
insulate a cold unit before you size its heater. The coldest environment is also
not the one with least power. The cold case with the least albedo has more Earth
infrared, so it is warmer, but its cells receive less sunlight
(`examples/cubesat_design.py`, D-047).

Converters and wires lose electricity on its way from the cells to the loads, and
that part becomes heat inside. With an efficiency $\eta$ the cells deliver $P/\eta$ and the
power board gets $P(1/\eta - 1)$. In the cold this heat replaces a part of the heater
power, so the losses cost less than they seem to. In the hot orbit they warm the units
next to the board. In the example an efficiency of 0.8 instead of 1 takes 0.3 W more from the
cells in the cold orbit, but makes the battery 8 K hotter while the transmitter is on
(D-053). Leaving the losses out is not on the safe side for a hot limit.

The original six pairwise links accounted for only 72.4 % of the stack's
outgoing view. The closed enclosure accounts for the full area by
reciprocity. This is a geometric balance. Its effect on the temperature
envelope depends on the node (D-020, `experiments/cubesat_face_radiation.py`).

### How much variation can a single panel node hide?

Hold the hot and cold orbits of +y fixed and subdivide just this panel.
Give each of its $n^2$ equal cells the corresponding share of heat capacity,
external loads and emitting area. For cell sizes $\Delta x$ and $\Delta z$
and thickness $t$, use $G_x = kt\Delta z/\Delta x$ between adjacent centres.
Exchange $x$ and $z$ for the other direction. At each joint, put half a cell,
one segment of the joint and half the neighbouring plate in series.

On a 4×4 grid the peak of the area mean drops by 1.83 K relative to the
single-node result. The hottest cell is just 0.05 K cooler than that
single node, yet the instantaneous spread reaches 5.09 K. The coldest cell
is 0.37 K colder. Compare a component limit with the temperature where
the component sits. The 2×2 and 4×4 peaks still differ, so this study
does not establish spatial convergence.

![Simultaneous +y cell temperatures at the cold and hot local extremes](../images/cubesat_panel.png)

Each map shows the instant of the local extreme, with its own colour scale.
The largest simultaneous spread can occur at a different time.
The experiment uses P/360, the same 128 s design environment at each
resolution and a separate radiosity surface for each cell.
See `experiments/cubesat_node_count.py` and D-020 for the numerical checks.

The full sweep (694 runs) takes a few minutes. A single orbit with
precomputed loads and cached links took about 0.1 s in this run.

## 5.8 Assumptions and their limits

| Assumption | Holds when | Breaks down |
|---|---|---|
| Two-band optical properties (α, ε) | coatings with a clear split between solar and IR behaviour | selective or temperature-dependent coatings; rough or thin coatings, where ε from the normal value is an estimate (5.1) |
| Lambertian Earth, uniform albedo over the visible cap | engineering design with TM extremes | specular sun glint over oceans; regional detail |
| SZA correction at the sub-satellite point | faces near nadir | orbit-normal faces at high β: about ±5 % on the albedo load (D-017) |
| Constant extreme environment | screening at a fixed design pair | realistic transients: use pulses as in TM §5.3 |
| No self-shadowing, no reflections between the spacecraft's own surfaces | convex bodies like a plain CubeSat | deployed panels, antennas, cavities: need ray tracing |
| Diffuse, grey inner surfaces in the radiosity solution | painted or black anodized interiors | bare or polished metal: reflections are mirror-like and ε changes with wavelength |
| Isothermal stack without cables, brackets or gaps between boards | screening of the panels and of the stack mean | temperatures of single boards |

## 5.9 Exercises

1. Using table 5.1, which coating would you put on a radiator, and why is
   the Sun-facing temperature the wrong measure for that choice? (Hint: a
   radiator ideally sees no Sun at all. Then look up the other clear and
   black anodize rows in Kauder's Table 4.4: how much does ε vary under the
   same name?)
2. Compute $F_E$ for a nadir face at 400 km by hand from $\cos\gamma/H^2$,
   with $R_s = R_E$ and with $R_s = R_E$ + 30 km (answers: 0.885 and 0.894).
   Why does the albedo fade out slightly before eclipse entry with the 30 km
   sphere?
3. The table in D-016 shows that the simple albedo model's orbit-average
   error is small for the ram face at both β = 0° and 60°, but −19 % and
   +27 % for the two orbit-normal faces at 60°. Explain why the errors
   cancel over an orbit for the ram face and not for the orbit-normal faces.
4. In table 5.3, why does the hot-albedo pair come with a low OLR? Which
   kind of surface is most sensitive to that case?
5. A part has τ = 200 s. Which averaging time does `averaging_time` give,
   and which would STEM's rule give? Which is more conservative, and why?

## References

- NASA/TM-2001-211221, B. J. Anderson, C. G. Justus, G. W. Batts,
  *Guidelines for the Selection of Near-Earth Thermal Environment Parameters
  for Spacecraft Design* (2001).
- L. Kauder, *Spacecraft Thermal Control Coatings References*,
  NASA/TP-2005-212792 (2005).
- G. Kopp, J. L. Lean, "A new, lower value of total solar irradiance",
  *Geophysical Research Letters* 38 (2011).
- J. R. Howell et al., *Thermal Radiation Heat Transfer*, and the online
  catalog of configuration factors (B-43).
- F. G. Cunningham (1961), the closed form of $F_E$ for a tilted plate, as
  given in Howell's catalog (B-43).
- T. C. Bannister, *Radiation Geometry Factor Between the Earth and a
  Satellite*, NASA TN D-2750 (1965), Figure 18, which reproduces the Convair
  integration of Ballinger and Christensen (1961) (R-01b).
- D. G. Gilmore (ed.), *Spacecraft Thermal Control Handbook, Vol. I*.
- D-015, D-016, D-017 and D-020 in `DECISIONS.md`.
