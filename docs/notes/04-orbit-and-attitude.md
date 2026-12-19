# 4. Orbit, eclipse and attitude: where the spacecraft is and where it faces

[← 3. Transient](03-transient.md) ·
[5. Environmental loads →](05-environmental-loads.md)

Chapters 1–3 treated the heat loads $q_i(t)$ as given. For a spacecraft they
come from its surroundings: the Sun, sunlight reflected by the Earth
(albedo) and the Earth's own infrared emission. How much of each a surface
receives depends on three things:

1. **where** the spacecraft is on its orbit (sunlit or in eclipse, above the
   day side or the night side of the Earth),
2. **where the Sun is** relative to the orbit (the β angle),
3. **which way** each surface faces (the attitude).

This chapter covers that geometry; chapter 5 turns it into watts. The numbers
quoted here are printed by `experiments/orbit_notes.py`.

## 4.1 A circular orbit

Enter altitude in metres. For a 400 km orbit at zero beta use
`CircularOrbit(400e3, 0.0)`. The 100 km minimum is an input safeguard.
Kepler's period formula alone cannot detect a value entered in kilometres.

`thermal-network` models circular orbits (D-014). An orbit at altitude $h$
has radius $r = R_E + h$ and, from Kepler's third law, period

```math
P = 2\pi\sqrt{\frac{r^3}{\mu}},
```

with $R_E$ = 6 378 137 m and $\mu$ = 3.986004418·10¹⁴ m³/s² (WGS 84).

| Altitude | Period | Critical β | Longest eclipse (β = 0) |
|---|---|---|---|
| 400 km | 92.6 min | 70.2° | 36.1 min (39.0 %) |
| 600 km | 96.7 min | 66.1° | 35.5 min (36.7 %) |
| 800 km | 100.9 min | 62.7° | 35.1 min (34.8 %) |

*Table 4.1. Circular orbits; the last two columns are explained below.*

Most CubeSats fly between 400 and 600 km, so one orbit is about an hour and a
half and the spacecraft sees about fifteen sunrises a day. The thermal time
constants of chapter 3 are of the same order (minutes to hours), which is why
orbital analyses must be transient.

## 4.2 The β angle

The **β angle** is the angle between the Sun direction and the orbit plane.

- β = 0: the Sun lies in the orbit plane. The spacecraft passes directly
  between the Sun and the Earth at "orbit noon" and through the middle of the
  Earth's shadow half an orbit later: the longest eclipse.
- β = ±90°: the Sun is perpendicular to the orbit plane. The spacecraft rides
  the day–night line (the terminator) and never enters the shadow.

β is not constant. It changes with the season (the Sun's declination moves
between ±23.44°) and as the orbit plane slowly turns (precession caused by
the Earth's oblateness), over weeks to months. For an orbit of inclination
$i$ it stays within

```math
|\beta| \le \min\left(90°,\ i' + 23.44°\right),
\qquad i' = \min(i,\ 180° - i),
```

where $i'$ folds retrograde orbits ($i$ > 90°) back onto prograde ones. For
the ISS-like inclination of 51.6° this gives |β| ≤ 75.0°.

A sun-synchronous orbit ($i \approx 97.4°$, $i'$ = 82.6°) can in principle
reach any β. Its plane follows the *mean* Sun, so the local time of the
ascending node (LTAN) sets the β band; but the Sun's declination still swings
by ±23.44° over the year, and how much of that reaches β depends on the LTAN:

| LTAN | β over a year | Swing |
|---|---|---|
| 12:00 (noon–midnight) | −4.6° … +4.6° | 9° |
| 10:30 or 13:30 | ±16.2° … ±26.0° | 10° |
| 06:00 or 18:00 (dawn–dusk) | ±59.2° … ±88.6° | 29° |

*Table 4.2. β of a sun-synchronous orbit over a year, i = 97.4°, the
sun-synchronous inclination at about 500 km (Earth's orbit taken as
circular, plane following the mean Sun).*

Noon–midnight and mid-morning orbits keep β within about ±5° of their mean.
A dawn–dusk orbit swings by about 30°. Its smallest |β| (59.2° at 500 km)
is below the critical β of section 4.4, so it has an **eclipse season** for
part of the year, which matters for its cold case. The sun-synchronous
inclination grows with altitude (from the $J_2$ precession of the orbit
plane: 97.0° at 400 km, 98.6° at 800 km), the smallest |β| falls with it and
the critical β falls faster; the eclipse season disappears only above about
1390 km, so it is there at all the usual altitudes.

Thermal analyses therefore sweep β over its whole range rather than picking
one value: the hot case of one surface and the cold case of another usually
occur at different β (chapter 5 and `examples/cubesat_3u.py`).

### Calculating β from mean LTAN

An LTAN of 10:30 means 10.5 hours of **mean solar time** at the south-to-north
equator crossing. For a descending-node time, add 12 hours modulo 24.
In a circular year, let $\lambda$ be the Sun's ecliptic longitude from
the March equinox. The mean Sun advances uniformly with this angle.
The right ascension of the ascending node is

```math
\Omega = \lambda + 15^\circ(\mathrm{LTAN}_{\mathrm{h}}-12).
```

For a circular orbit of radius $a$ and mean motion $n$, solve for the
retrograde inclination $i$ by matching the average nodal rate to the Sun.

```math
-\frac{3}{2}n J_2 (R_E/a)^2\cos i =
\frac{2\pi}{365.2422\times 86400\ \mathrm{s}}.
```

Tilt the ecliptic by $\varepsilon=23.44^\circ$ to express the Sun in
equatorial coordinates. The orbit normal points along angular momentum.

```math
\hat s=(\cos\lambda,\ \sin\lambda\cos\varepsilon,\ \sin\lambda\sin\varepsilon),
\qquad
\hat h=(\sin i\sin\Omega,\ -\sin i\cos\Omega,\ \cos i),
\qquad
\sin\beta=\hat s\cdot\hat h.
```

At the March equinox, 06:00 gives negative β and 18:00 gives positive β.
This swaps the sunlit side of a panel normal to the orbital plane.
At 500 km and 06:00, β is −82.60° at the March equinox and −59.16° at the
December solstice. Only the second of these snapshots crosses the shadow.

```python
from thermal_network import CircularOrbit

orbit = CircularOrbit.from_ltan(500e3, ltan_h=6.0, solar_longitude_deg=270.0)
print(orbit.beta_deg, orbit.eclipse_fraction * orbit.period / 60)
```

Use 0°, 90°, 180° and 270° for the March equinox, June solstice, September
equinox and December solstice. Each snapshot holds β fixed. The phase
still starts at orbit noon by default. For date-specific work, obtain β
from an ephemeris and use the direct constructor. The first-order node rate
and circular year omit higher gravity terms and Earth's orbital eccentricity.

## 4.3 Coordinate frames

Two frames are used (D-014, D-015).

**Orbit frame** (fixed in space for one analysis): the orbit lies in the
$x$–$y$ plane, $z$ is the orbit normal and $x$ points to **orbit noon**, the
point of the orbit closest to the Sun. Then

```math
\hat s = (\cos\beta,\ 0,\ \sin\beta), \qquad
\hat r(t) = (\cos u,\ \sin u,\ 0), \qquad
u = u_0 + \frac{2\pi t}{P},
```

where $\hat s$ is the Sun direction, $\hat r$ the direction from the Earth's
centre to the spacecraft, and $u$ the angle from orbit noon.

**Local frame** (rotates with the spacecraft position):

| Axis | Name | Direction |
|---|---|---|
| $x$ | ram | direction of flight, $\hat z_\text{orbit}\times\hat r$ |
| $y$ | orbit normal | $\hat z_\text{orbit}$ |
| $z$ | zenith | away from the Earth, $\hat r$; nadir is $-z$ |

In the local frame the Sun is at

```math
\hat s_L = \left(-\cos\beta\sin u,\ \ \sin\beta,\ \ \cos\beta\cos u\right).
```

Its $z$ component is the cosine of the **sub-satellite solar zenith angle**
$\theta_{ss}$: the angle between the local vertical and the Sun, seen from
the point directly below the spacecraft. The Sun's elevation above the
horizon there is $90° - \theta_{ss}$.

```math
\cos\theta_{ss} = \hat r\cdot\hat s = \cos\beta\cos u .
```

$\theta_{ss}$ < 90° means the spacecraft is above the day side. Note that the
$y$ component, $\sin\beta$, is constant: a surface facing the orbit normal
sees the Sun at the same angle whenever the spacecraft is out of eclipse. At
positive β the $+y$ face is lit for the whole sunlit part of the orbit and the
$-y$ face never sees the Sun, which makes the shaded orbit-normal face a
natural place for a radiator.

## 4.4 Eclipse

The Earth's shadow is modelled as a **cylinder** of radius $R_E$ behind the
Earth (D-014). The spacecraft is in shadow when it is on the night side and
its distance from the Earth–Sun line is less than $R_E$:

```math
\hat r\cdot\hat s < 0
\quad\text{and}\quad
r^2\left(1 - (\hat r\cdot\hat s)^2\right) < R_E^2 .
```

With $\hat r\cdot\hat s = \cos\beta\cos u$ this happens for
$|u - \pi| \lt u_e$, with the **eclipse half-angle**

```math
\cos u_e = \frac{\sqrt{1 - (R_E/r)^2}}{\cos\beta},
\qquad
\text{eclipse fraction} = \frac{u_e}{\pi}.
```

When the right-hand side exceeds 1 there is no eclipse. That happens above
the **critical β**

```math
\beta^\ast = \arcsin\frac{R_E}{r},
```

which is also the angular radius of the Earth seen from the orbit (70.2° at
400 km).

| β | Eclipse | Fraction of the orbit |
|---|---|---|
| 0° | 36.1 min | 39.0 % |
| 30° | 34.5 min | 37.2 % |
| 50° | 29.9 min | 32.3 % |
| 60° | 24.4 min | 26.3 % |
| 65° | 18.9 min | 20.4 % |
| 69° | 9.9 min | 10.7 % |
| 70° | 4.3 min | 4.6 % |
| 71° | none | 0 |

*Table 4.3. Eclipse duration at 400 km.*

The eclipse shrinks slowly at first and then collapses within a few degrees of
$\beta^\ast$: near it the duration falls like $\sqrt{\beta^\ast - \beta}$, from
10 min at 69° to none at 70.2°. The hottest orbit of a well-lit node is
therefore often at $\beta^\ast$ itself, where the eclipse has just vanished
while the faces are still turned to the Sun about as well as before. The
example model puts $\beta^\ast$ and points 1° on either side into its 15°
grid and then refines the grid around every node's extremes (D-020).

**Why a sharp shadow is good enough.** The real shadow has a penumbra, where
the Sun is partly hidden. The edge of the cylinder is where the line to the
Sun's *centre* grazes the Earth, i.e. the middle of the penumbra, and the
light curve through the penumbra is nearly symmetric about that point: a
sharp jump puts in too much energy on one side and too little on the other,
and the two cancel. `experiments/penumbra.py` compares the sunlit time per
orbit of a full penumbra model with the cylinder: below 0.35 s per orbit at
400 km up to β = 68°. The penumbra *transit* itself grows with β (8 s at
β = 0, 48 s at 68°), so the argument is energy cancellation, not a short
penumbra. In a narrow band around $\beta^\ast$, where the eclipse is only
partial (at 400 km from 69.95° to 70.49°, around $\beta^\ast$ = 70.22°;
`experiments/penumbra.py`), the cylinder misplaces up to tens of seconds of
sunlight per orbit (D-014 gives the table and the limitations). Below the
band, at 69.5° for example, there is still a full umbra.

## 4.5 Attitude

Each external surface has an outward normal $\hat n$, given in **body axes**.
The attitude says how the body axes sit in a reference frame: a rotation
matrix $\mathbf R$ with

```math
\hat n_\text{frame} = \mathbf R\,\hat n_\text{body},
```

whose columns are the body axes written in the frame (D-019). Two reference
frames are supported:

- **local**: the body is fixed in the local frame. Nadir pointing is
  $\mathbf R = \mathbf I$ (the default); a fixed yaw, pitch or roll offset
  is another constant rotation. The normals are fixed in the local frame, so
  the Earth-related angles do not change along the orbit; only the Sun
  moves.
- **inertial**: the body is fixed in the orbit frame. A sun-pointing
  spacecraft is the common case: `Attitude.sun_pointing` turns a chosen body
  axis to the Sun and a second one as close as possible to the orbit normal.
  The Sun angle of every face is then constant (zero load in eclipse), while
  the view of the Earth changes all the time.

At β = ±90° the Sun lies on the orbit normal and "as close as possible to
the orbit normal" is undefined. The code uses the limit of the regular case,
$-\mathrm{sign}(\beta)$ times the orbit-noon direction, so that the
attitude does not flip by 180° at exactly β = 90° (D-019; a test approaches
90° from both sides).

Spinning spacecraft are out of scope for now. When they are added, the
*loads* must be averaged over the spin phase, not the normals, because
$\max(0, \hat n\cdot\hat s)$ is not linear.

## 4.6 From geometry to a load table

The loads computed from this geometry go into a `LoadTable` (D-013): values
at given times, linear in between, with the solver using the exact average of
each time step. Three kinds of rows are placed (D-015):

- regular rows at most 30 s apart. For a cosine with period $P$ sampled every
  $\Delta t$, the linear interpolation error is at most
  $(\omega\Delta t)^2/8$ of the peak, $\omega = 2\pi/P$: 1.4·10⁻⁴ at 30 s;
- two rows at the same time at each eclipse entry and exit, so the load jumps
  exactly there;
- rows where $\hat n\cdot\hat s$ crosses zero, so the kink of
  $\max(0, \hat n\cdot\hat s)$ is not smeared (without them the error is
  about 1 % of the peak).

The transient run then uses a time step $\Delta t = P/n$ and a whole number
of orbits (D-018). Every orbit is sampled at the same phases, so whether the
temperatures have become periodic can be checked directly as
$\max|T(t+P) - T(t)|$.

## 4.7 Assumptions and their limits

| Assumption | Holds when | Breaks down |
|---|---|---|
| Circular orbit | near-circular orbits (most LEO missions) | elliptical orbits: altitude, eclipse and Earth view change along the orbit |
| Fixed Sun direction during a run | runs of a few orbits | multi-day runs: β drifts from day to day |
| Cylindrical shadow | away from the critical β | grazing eclipses; parts with τ comparable to the penumbra transit see a jump instead of a ramp |
| Spherical Earth, no atmosphere in the shadow | almost always | eclipse entry and exit may shift by a few seconds |
| Fixed attitude (local or inertial) | nadir, offset, sun pointing | spinning or slewing spacecraft |

## 4.8 Exercises

1. Derive the eclipse half-angle formula from the two shadow conditions.
   Check the β = 0 value at 400 km (36.1 min) by hand.
2. Show that the critical β equals the angular radius of the Earth seen from
   the orbit. Why must this be so? (Hint: at $\beta^\ast$ the Sun direction
   just grazes the Earth's limb as seen from orbit midnight.)
3. A nadir-pointing CubeSat at 400 km and β = 60° has a radiator on its $-y$
   face. How much direct sunlight does that face get? What changes for
   β = −60°?
4. For a sun-pointing spacecraft, why are there no kink rows in the direct
   solar load, while a nadir-pointing one needs them?
5. Using table 4.3, sketch the eclipse duration against β and explain why
   most of the change happens in the last ten degrees.

## References

- [ISSFD 2015, paper 054, p. 10, equations 4 and 5](https://issfd.org/2015/files/downloads/papers/054_Joffre.pdf#page=10)
  for the mean local time convention and secular nodal rate.

- D. G. Gilmore (ed.), *Spacecraft Thermal Control Handbook, Vol. I*:
  orbits, β angle, eclipse fraction.
- NASA/TM-2001-211221, B. J. Anderson, C. G. Justus, G. W. Batts,
  *Guidelines for the Selection of Near-Earth Thermal Environment Parameters
  for Spacecraft Design* (2001).
- D-013 (load tables), D-014 (orbit and shadow), D-015 (frames and load
  table rows), D-018 (time step), D-019 (attitudes), D-030 (mean LTAN) in `DECISIONS.md`.
