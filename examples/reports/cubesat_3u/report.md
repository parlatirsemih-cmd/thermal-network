# Thermal review of the 3U example

An illustrative spacecraft, not a real one. Component data are published values.
Geometry, mounts and coatings are choices of this example. Nothing here has been
compared with hardware. `examples/cubesat_report.py` writes this page from the files
next to it.

**Result.** 21 of 22 operating limits pass. 0 of 4 survival
limits are shown to hold, and 9 nodes have no published survival limit.

**Open points.**

1. *Operating limits.* Hottest battery:
   fail with allowance, margin 7.2 K, allowance 7.4 K.
2. *Power.* In the environment that leaves the least power (`cold_albedo`) the
   cells deliver 4.36 W over an orbit. Load and heaters take 3.77 W,
   so 0.58 W or 13 % are left. The model has no losses in
   converters and harness and no ageing of the cells. Over the input ranges the heaters
   can need 1.26 W more, which is 0.67 W too much. The lower
   limits of battery, payload, transceiver therefore hold with nominal inputs only.
3. *Survival.* The cells cannot sustain: cold survival, +x end to Sun. Such an attitude
   has to be excluded from safe mode, or the survival limits stay open.
4. *Choices of the model.* None of them uses up a hot margin that is left.
   The [assumptions page](assumptions.md) gives the size of every assumption and lists
   those without a number.

## 1. What temperatures will the equipment reach?

Hottest and coldest values in °C while operating, with heaters, and the minutes after
orbit noon at which they occur:

| Part | Hottest | At [min] | Set by | Coldest | At [min] | Set by |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| end faces | 32.2 | 19 | hot operating, nadir | −30.6 | 70 | cold operating, nadir |
| long faces | 35.6 | 14 | hot operating, nadir | −33.3 | 67 | cold operating, nadir |
| payload | 39.9 | 36 | hot operating, nadir | −8.0 | 63 | cold operating, nadir |
| computer | 40.7 | 19 | hot transmit, nadir | −8.6 | 67 | cold operating, nadir |
| transceiver | 51.9 | 18 | hot transmit, nadir | −15.4 | 67 | cold operating, nadir |
| magnetorquer board | 35.5 | 70 | hot transmit, nadir | −23.6 | 64 | cold operating, nadir |
| battery | 37.8 | 44 | hot operating, nadir | 1.9 | 48 | cold operating, nadir |

| Orbit | Environment | Averaged over [s] | β [°] |
| --- | --- | --- | ---: |
| hot operating, nadir | `hot_olr` | 16, 128, 1800 | 70.2 |
| cold operating, nadir | `cold_combined`, `cold_olr` | 16, 128, 1800 | 0.0 |
| hot transmit, nadir | `hot_olr` | 16, 128 | 70.2 |

Every case starts from the steady state for the average loads of its orbit. The first
16 orbits settle and are left out, the next 8 are assessed.

Every part is judged in the environment that is averaged over its own time constant
([D-017](../../../DECISIONS.md#d-017-design-environments-nasatm-2001-211221-with-a-30-km-source-sphere--accepted)).
The curves use the environments of the transceiver (hot) and the battery (cold). There
the other parts go up to 0.6 K beyond the table.

![Battery, payload and transceiver over one orbit](temperatures.png)

One orbit of the hottest transmitting and of the coldest operating case. Grey is the
eclipse, the dashed lines are the limits. The kinks on the right are thermostats that
switch.

## 2. How uncertain is the prediction?

17 inputs vary over published ranges, independent of each other.
*Combined* is the root sum of squares of the changes at the ends of the ranges. The
percentiles come from 256 random draws. P95 itself lies in the
interval given with 95 % confidence, which shows whether the draws are enough.

| Result | Combined | P05 / P50 / P95 [°C] | P95 lies in [°C] | Largest inputs, low / high end |
| --- | ---: | ---: | --- | --- |
| battery hottest | 7.4 K | 31.3 / 37.6 / 43.8 | 43.0 to 44.7 | Absorptivity of the solar cells: −5.7 / +5.4 K; Resistance of the stack and payload mounts: −3.9 / +2.8 K; Absorptivity of the silver Teflon: −1.5 / +1.4 K |
| transceiver hottest | 7.3 K | 46.1 / 52.1 / 58.1 | 57.1 to 58.7 | Absorptivity of the solar cells: −5.2 / +4.9 K; Conductance between boards: +4.0 / −2.6 K; Power of the electronics: −2.2 / +2.2 K |
| long faces coldest | 3.3 K | – | – | Absorptivity of the solar cells: −2.7 / +2.5 K; Emissivity of the solar cells: +1.2 / −1.2 K; Absorptivity of the end faces: −1.1 / +1.0 K |
| heater demand | 1.26 W | – | – | Resistance of the stack and payload mounts: +1.12 / −0.45 W; Absorptivity of the solar cells: +0.45 / −0.43 W; Absorptivity of the end faces: +0.21 / −0.21 W |

## 3. What should change?

Hottest / coldest values in °C without heaters, with twice the time step of the other
sections. *Heat* keeps battery, payload, transceiver at their switch-on
temperatures in the coldest half hour. *Power left* is what the cells deliver over a
whole orbit minus load and heaters.

| Design | battery | payload | transceiver | long faces, coldest | heat [W] | power left [W] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 44.8 / −16.3 | 44.2 / −25.1 | 64.1 / −20.7 | −41.6 | 4.97 | −0.82 |
| selected | 37.8 / −15.4 | 39.9 / −19.6 | 51.9 / −18.5 | −34.3 | 1.77 | +0.58 |

| Change | Baseline | Selected |
| --- | ---: | ---: |
| Share of the long faces covered with cells | 1 | 0.75 |
| Coating of the rest of the long faces | white paint | silver Teflon |
| Coating of the end faces | clear anodize | hard anodize |
| Payload wrapped in aluminium foil | no | yes |
| Conductance of the payload mount [W/K] | as the stack | 0.1 |
| Contacts of the panel edges (factor) | 1 | 4 |
| Thickness of the long faces [m] | 0.0016 | 0.004 |

| Heater on | Power [W] | On below [°C] | Off above [°C] |
| --- | ---: | ---: | ---: |
| battery | 2.5 | 2 | 5 |
| payload | 2.5 | −8 | −5 |
| transceiver | 0.5 | −18 | −15 |

Average heat into the units with a heater, in W. Negative values leave the unit:

| Unit and case | own power | heater | mounts to panels | radiation, panels | other units |
| --- | ---: | ---: | ---: | ---: | ---: |
| payload, hot transmit | 0.00 | 0.00 | −0.63 | −0.06 | +0.69 |
| transceiver, hot transmit | +4.04 | 0.00 | 0.00 | −1.61 | −2.43 |
| battery, hot transmit | +0.13 | 0.00 | 0.00 | 0.00 | −0.13 |
| payload, cold operating | 0.00 | +0.78 | −1.27 | −0.11 | +0.60 |
| transceiver, cold operating | +0.52 | 0.00 | 0.00 | −0.47 | −0.05 |
| battery, cold operating | +0.13 | +1.01 | 0.00 | 0.00 | −1.14 |

[heat.csv](heat.csv) has every path of every node. The steps in between are in
[D-052](../../../DECISIONS.md#d-052-hemispherical-emissivity), the reasons and the
alternatives in [D-047](../../../DECISIONS.md#d-047-design-study-of-the-3u-example).
The input to measure first is the one that moves the heater demand most:
Resistance of the stack and payload mounts: +1.12 / −0.45 W.

## 4. Are the requirements met?

Limits and temperatures in °C, the other numbers in K. *Allowance* is the combined
effect of the input ranges and *left* the margin after it. A limit that a heater holds
has no allowance in kelvin, its uncertainty is the heater demand of section 2.
*Numerical* is the error estimated from a run with half the time step.

| Limit | Reached | Margin | Allowance | Left | Numerical | Verdict | Set by |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| battery ≤ 45 | 37.8 | +7.2 | 7.4 | −0.2 | 0.01 | fail with allowance | hot operating, nadir |
| battery ≥ 0 | 1.9 | +1.9 | heater |  | 1.01 | pass | cold operating, nadir |
| payload ≤ 50 | 39.9 | +10.1 | 8.2 | +1.9 | 0.01 | pass | hot operating, nadir |
| payload ≥ −10 | −8.0 | +2.0 | heater |  | 0.25 | pass | cold operating, nadir |
| computer ≤ 65 | 40.7 | +24.3 | 6.2 | +18.1 | 0.02 | pass | hot transmit, nadir |
| computer ≥ −25 | −8.6 | +16.4 | 4.5 | +11.9 | 2.09 | pass | cold operating, nadir |
| transceiver ≤ 60 | 51.9 | +8.1 | 7.3 | +0.8 | 0.04 | pass | hot transmit, nadir |
| transceiver ≥ −20 | −15.4 | +4.6 | heater |  | 0.60 | pass | cold operating, nadir |
| magnetorquer board ≤ 70 | 35.5 | +34.5 | 6.3 | +28.1 | 0.07 | pass | hot transmit, nadir |
| magnetorquer board ≥ −40 | −23.6 | +16.4 | 4.2 | +12.2 | 0.25 | pass | cold operating, nadir |
| panel +y ≤ 80 | 35.6 | +44.4 | 7.6 | +36.8 | 0.04 | pass | hot operating, nadir |
| panel +y ≥ −40 | −32.5 | +7.5 | 3.3 | +4.1 | 0.22 | pass | cold operating, nadir |
| panel -y ≤ 80 | 25.5 | +54.5 | 6.3 | +48.2 | 0.04 | pass | hot transmit, nadir |
| panel -y ≥ −40 | −32.5 | +7.5 | 3.3 | +4.1 | 0.22 | pass | cold operating, nadir |
| panel +z ≤ 80 | 28.3 | +51.7 | 6.8 | +44.9 | 0.06 | pass | hot operating, nadir |
| panel +z ≥ −40 | −33.3 | +6.7 | 3.3 | +3.4 | 0.21 | pass | cold operating, nadir |
| panel -z ≤ 80 | 29.4 | +50.6 | 6.5 | +44.1 | 0.09 | pass | hot operating, nadir |
| panel -z ≥ −40 | −31.5 | +8.5 | 3.4 | +5.1 | 0.12 | pass | cold operating, nadir |
| panel +x ≤ 80 | 30.0 | +50.0 | 6.0 | +44.0 | 0.12 | pass | hot transmit, nadir |
| panel +x ≥ −40 | −30.3 | +9.7 | 3.5 | +6.2 | 0.18 | pass | cold operating, nadir |
| panel -x ≤ 80 | 32.2 | +47.8 | 6.2 | +41.6 | 0.18 | pass | hot operating, nadir |
| panel -x ≥ −40 | −30.6 | +9.4 | 3.8 | +5.7 | 0.28 | pass | cold operating, nadir |

Survival. The values are those of the orbits that the cells can sustain:

| Limit | Reached | Margin | Allowance | Left | Numerical | Verdict | Set by |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| battery ≤ 60 | 30.6 | +29.4 | 7.3 | +22.1 | 0.01 | not assessed | hot survival, long edge to Sun |
| battery ≥ −20 | 1.7 | +21.7 | heater |  | 0.75 | not assessed | cold survival, nadir |
| payload ≤ 75 | 29.4 | +45.6 | 7.3 | +38.3 | 0.00 | not assessed | hot survival, long edge to Sun |
| payload ≥ −10 | −8.2 | +1.8 | heater |  | 0.16 | not assessed | cold survival, nadir |

No published survival limit: computer, transceiver, magnetorquer board, panel +y, panel -y, panel +z, panel -z, panel +x, panel -x.

## 5. Can the result be defended?

| Question | Evidence |
| --- | --- |
| Inputs | [inputs.csv](inputs.csv), every value with unit and source, or marked illustrative |
| Settings | [facts.json](facts.json): orbit, design, heaters, steps, seeds, versions |
| Temperatures | [temperatures.csv](temperatures.csv), all nodes over the two orbits above |
| Verdicts | [requirements.csv](requirements.csv), with the source of each limit |
| Uncertainty | [assumptions.csv](assumptions.csv) and [samples.csv](samples.csv) |
| Time step | half of it changes the results of section 2 by up to 0.05 K |
| View factors | another ray seed changes them by up to 0.0002 K |
| Heat balance | closes at every node within 6e-14 W |
| Method | closed-form and published cases in [VALIDATION.md](../../../VALIDATION.md) |
| Hardware | none |

Made with thermal-network 0.3.0, source hash `722b09466938`.
This command runs everything again and compares the numbers:

```bash
python examples/cubesat_report.py --check examples/reports/cubesat_3u
```
