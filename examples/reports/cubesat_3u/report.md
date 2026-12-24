# Thermal review of the 3U example

An illustrative spacecraft, not a real one. Component data are published values.
Geometry, mounts and coatings are choices of this example. Nothing here has been
compared with hardware. `examples/cubesat_report.py` writes this page from the files
next to it.

**Result.** 24 of 24 operating limits pass. 4 of 4 survival
limits are shown to hold, and 10 nodes have no published survival limit.

**Open points.**

1. *Operating limits.* All of them hold with their allowance. The least is
   left at the hot transceiver with 0.1 K and the hot battery with 1.2 K.
2. *Power.* In the environment that leaves the least power (`cold_albedo`) the
   cells deliver 4.71 W over an orbit. Loads, heaters and the losses on the way
   to them take 4.05 W, so 0.66 W are left. Over the input ranges the
   draw can grow by 0.57 W. Then 0.09 W are left, so the lower limits of units with a heater
   hold over the ranges too.
3. *An end at the Sun.* In survival mode the cells then deliver up to 2.6 W too
   little for the heaters. A full battery bridges about 17 hours. The attitude
   must not last longer. A slender body does not keep spinning about its long axis, but
   nothing here shows how fast it leaves it
   ([D-053](../../../DECISIONS.md#d-053-power-and-survival-of-the-3u-example)).
4. *Choices of the model.* Emissivity of the boards read as a hemispherical value.
   With the alternative (0.85 instead of 0.90, if the table gives the normal one) the transceiver gets
   0.6 K hotter, but only 0.1 K are left after the allowance.
   The [assumptions page](assumptions.md) gives the size of every assumption and lists
   those without a number.

## 1. What temperatures will the equipment reach?

Hottest and coldest values in °C while operating, with heaters, and the minutes after
orbit noon at which they occur:

| Part | Hottest | At [min] | Set by | Coldest | At [min] | Set by |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| end faces | 25.8 | 19 | hot operating, nadir | −32.9 | 70 | cold operating, nadir |
| long faces | 28.8 | 15 | hot operating, nadir | −34.8 | 67 | cold operating, nadir |
| payload | 35.5 | 40 | hot operating, nadir | −8.1 | 72 | cold operating, nadir |
| power board | 41.4 | 21 | hot transmit, nadir | −4.4 | 72 | cold operating, nadir |
| computer | 43.4 | 20 | hot transmit, nadir | −10.9 | 74 | cold operating, nadir |
| transceiver | 52.0 | 19 | hot transmit, nadir | −15.8 | 68 | cold operating, nadir |
| magnetorquer board | 31.8 | 70 | hot transmit, nadir | −24.8 | 64 | cold operating, nadir |
| battery | 35.4 | 47 | hot transmit, nadir | 1.8 | 74 | cold operating, nadir |

| Orbit | Environment | Averaged over [s] | β [°] |
| --- | --- | --- | ---: |
| hot transmit, nadir | `hot_olr` | 16, 128, 896 | 70.2 |
| cold operating, nadir | `cold_combined`, `cold_olr` | 16, 128, 1800 | 0.0 |
| hot operating, nadir | `hot_olr` | 16, 128, 896 | 65.0, 70.2 |

Every case starts from the steady state for the average loads of its orbit. The first
16 orbits settle and are left out, the next 8 are assessed.

Every part is judged in the environment that is averaged over its own time constant
([D-017](../../../DECISIONS.md#d-017-design-environments-nasatm-2001-211221-with-a-30-km-source-sphere--accepted)).
The curves use the environments of the transceiver (hot) and the battery (cold). There
the other parts go up to 1.9 K beyond the table.

![Battery, payload and transceiver over one orbit](temperatures.png)

One orbit of the hottest transmitting and of the coldest operating case. Grey is the
eclipse, the dashed lines are the limits. The kinks on the right are thermostats that
switch.

## 2. How uncertain is the prediction?

19 inputs vary over ranges, most of them published, independent of each other.
*Combined* is the root sum of squares of the changes at the ends of the ranges. The
percentiles come from 256 random draws. P95 itself lies in the
interval given with 95 % confidence, which shows whether the draws are enough.

| Result | Combined | P05 / P50 / P95 [°C] | P95 lies in [°C] | Largest inputs, low / high end |
| --- | ---: | ---: | --- | --- |
| battery hottest | 8.4 K | 27.8 / 35.2 / 43.0 | 42.0 to 44.4 | Efficiency between cells and loads: +5.7 / −4.6 K; Absorptivity of the solar cells: −5.3 / +5.0 K; Absorptivity of the silver Teflon: −2.4 / +2.3 K |
| transceiver hottest | 7.9 K | 46.2 / 52.1 / 58.9 | 58.1 to 61.2 | Absorptivity of the solar cells: −4.8 / +4.6 K; Conductance between boards: +4.7 / −3.0 K; Power of the electronics: −2.7 / +2.6 K |
| long faces coldest | 3.9 K | – | – | Absorptivity of the solar cells: −3.3 / +3.1 K; Absorptivity of the silver Teflon: −1.2 / +1.2 K; Emissivity of the solar cells: +1.2 / −1.2 K |
| power draw | 0.57 W | – | – | Absorptivity of the solar cells: +0.39 / −0.36 W; Power of the electronics: −0.21 / +0.21 W; Efficiency between cells and loads: +0.18 / −0.17 W |

## 3. What should change?

Hottest / coldest values in °C without heaters, with twice the time step of the other
sections. *Heat* keeps battery, payload, transceiver at their switch-on
temperatures in the coldest half hour. *Power left* is what the cells deliver over a
whole orbit minus loads, heaters and losses.

| Design | battery | payload | transceiver | long faces, coldest | heat [W] | power left [W] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 47.9 / −14.6 | 46.8 / −24.5 | 68.6 / −18.0 | −40.8 | 3.87 | −1.23 |
| selected | 35.4 / −15.1 | 35.5 / −19.4 | 52.0 / −18.3 | −35.7 | 1.19 | +0.66 |

| Change | Baseline | Selected |
| --- | ---: | ---: |
| Share of the long faces covered with cells | 100 % | 62 %, 7 cells |
| Coating of the rest of the long faces | white paint | silver Teflon, 2 mil |
| Share of the end faces covered with cells | 0 % | 60 %, 2 cells |
| Coating of the end faces | clear anodize | hard anodize |
| Payload wrapped in aluminium foil | no | yes |
| Length of the titanium standoffs under the payload [m] | as the stack | 0.01 |
| Contacts of the panel edges (factor) | 1 | 4 |
| Thickness of the long faces [m] | 0.0016 | 0.004 |
| Share of the time that the payload runs, β beyond ±65° | 1 | 0.5 |

| Heater on | Power [W] | On below [°C] | Off above [°C] |
| --- | ---: | ---: | ---: |
| battery | 2.5 | 2 | 5 |
| payload | 2.5 | −8 | −5 |
| transceiver | 0.5 | −18 | −15 |

Average heat into the units with a heater, in W. Negative values leave the unit:

| Unit and case | own power | heater | mounts to panels | radiation, panels | other units |
| --- | ---: | ---: | ---: | ---: | ---: |
| payload, hot transmit | 0.00 | 0.00 | −0.71 | −0.11 | +0.82 |
| transceiver, hot transmit | +4.04 | 0.00 | 0.00 | −1.47 | −2.57 |
| battery, hot transmit | +0.13 | 0.00 | 0.00 | 0.00 | −0.13 |
| payload, cold operating | 0.00 | +0.46 | −1.08 | −0.13 | +0.75 |
| transceiver, cold operating | +0.52 | 0.00 | 0.00 | −0.38 | −0.14 |
| battery, cold operating | +0.13 | +0.81 | 0.00 | 0.00 | −0.94 |

[heat.csv](heat.csv) has every path of every node. The steps in between are in
[D-053](../../../DECISIONS.md#d-053-power-and-survival-of-the-3u-example), the reasons of
the other changes in [D-047](../../../DECISIONS.md#d-047-design-study-of-the-3u-example).
The input to measure first is the one that moves the power draw most:
Absorptivity of the solar cells: +0.39 / −0.36 W.

## 4. Are the requirements met?

Limits and temperatures in °C, the other numbers in K. *Allowance* is the combined
effect of the input ranges and *left* the margin after it. A limit that a heater holds
has no allowance in kelvin, its uncertainty is the power draw of section 2.
*Numerical* is the error estimated from a run with half the time step.

| Limit | Reached | Margin | Allowance | Left | Numerical | Verdict | Set by |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| battery ≤ 45 | 35.4 | +9.6 | 8.4 | +1.2 | 0.01 | pass | hot transmit, nadir |
| battery ≥ 0 | 1.8 | +1.8 | heater |  | 0.52 | pass | cold operating, nadir |
| payload ≤ 50 | 35.5 | +14.5 | 7.4 | +7.2 | 0.05 | pass | hot operating, nadir |
| payload ≥ −10 | −8.1 | +1.9 | heater |  | 0.13 | pass | cold operating, nadir |
| power board ≤ 85 | 41.4 | +43.6 | 9.5 | +34.2 | 0.01 | pass | hot transmit, nadir |
| power board ≥ −40 | −4.4 | +35.6 | 8.2 | +27.4 | 0.35 | pass | cold operating, nadir |
| computer ≤ 65 | 43.4 | +21.6 | 6.9 | +14.6 | 0.03 | pass | hot transmit, nadir |
| computer ≥ −25 | −10.9 | +14.1 | 5.4 | +8.7 | 0.21 | pass | cold operating, nadir |
| transceiver ≤ 60 | 52.0 | +8.0 | 7.9 | +0.1 | 0.03 | pass | hot transmit, nadir |
| transceiver ≥ −20 | −15.8 | +4.2 | heater |  | 0.30 | pass | cold operating, nadir |
| magnetorquer board ≤ 70 | 31.8 | +38.2 | 6.8 | +31.4 | 0.06 | pass | hot transmit, nadir |
| magnetorquer board ≥ −40 | −24.8 | +15.2 | 4.7 | +10.5 | 0.26 | pass | cold operating, nadir |
| panel +y ≤ 80 | 28.8 | +51.2 | 7.6 | +43.6 | 0.03 | pass | hot operating, nadir |
| panel +y ≥ −40 | −34.0 | +6.0 | 3.9 | +2.1 | 0.18 | pass | cold operating, nadir |
| panel -y ≤ 80 | 20.2 | +59.8 | 6.5 | +53.3 | 0.03 | pass | hot transmit, nadir |
| panel -y ≥ −40 | −34.0 | +6.0 | 3.9 | +2.1 | 0.18 | pass | cold operating, nadir |
| panel +z ≤ 80 | 22.4 | +57.6 | 6.9 | +50.7 | 0.05 | pass | hot operating, nadir |
| panel +z ≥ −40 | −34.8 | +5.2 | 3.9 | +1.4 | 0.17 | pass | cold operating, nadir |
| panel -z ≤ 80 | 23.7 | +56.3 | 6.7 | +49.6 | 0.08 | pass | hot operating, nadir |
| panel -z ≥ −40 | −33.1 | +6.9 | 3.9 | +3.0 | 0.18 | pass | cold operating, nadir |
| panel +x ≤ 80 | 24.8 | +55.2 | 6.4 | +48.8 | 0.11 | pass | hot transmit, nadir |
| panel +x ≥ −40 | −31.7 | +8.3 | 4.0 | +4.2 | 0.13 | pass | cold operating, nadir |
| panel -x ≤ 80 | 25.8 | +54.2 | 6.7 | +47.5 | 0.16 | pass | hot operating, nadir |
| panel -x ≥ −40 | −32.9 | +7.1 | 3.9 | +3.2 | 0.23 | pass | cold operating, nadir |

Survival, in every attitude that may last. The battery is charged on every orbit, so its
charging limits hold here too:

| Limit | Reached | Margin | Allowance | Left | Numerical | Verdict | Set by |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| battery ≤ 45 | 25.4 | +19.6 | 7.3 | +12.4 | 0.01 | pass | hot survival, long edge to Sun |
| battery ≥ 0 | 1.8 | +1.8 | heater |  | 0.27 | pass | cold survival, nadir |
| payload ≤ 75 | 24.4 | +50.6 | 7.3 | +43.4 | 0.00 | pass | hot survival, long edge to Sun |
| payload ≥ −10 | −8.1 | +1.9 | heater |  | 0.21 | pass | cold survival, nadir |

No published survival limit: power board, computer, transceiver, magnetorquer board, panel +y, panel -y, panel +z, panel -z, panel +x, panel -x.

## 5. Can the result be defended?

| Question | Evidence |
| --- | --- |
| Inputs | [inputs.csv](inputs.csv), every value with unit and source, or marked illustrative |
| Settings | [facts.json](facts.json): orbit, design, heaters, steps, seeds, versions |
| Temperatures | [temperatures.csv](temperatures.csv), all nodes over the two orbits above |
| Verdicts | [requirements.csv](requirements.csv), with the source of each limit |
| Uncertainty | [assumptions.csv](assumptions.csv) and [samples.csv](samples.csv) |
| Time step | half of it changes the results of section 2 by up to 0.04 K |
| View factors | another ray seed changes them by up to 0.0003 K |
| Heat balance | closes at every node within 7e-14 W |
| Method | closed-form and published cases in [VALIDATION.md](../../../VALIDATION.md) |
| Hardware | none |

Made with thermal-network 0.3.0, source hash `c1dc9f65b89e`.
This command runs everything again and compares the numbers:

```bash
python examples/cubesat_report.py --check examples/reports/cubesat_3u
```
