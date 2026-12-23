# Thermal review of the 3U example

An illustrative spacecraft, not a real one. Component data are published values.
Geometry, mounts and coatings are choices of this example. Nothing here has been
compared with hardware. `examples/cubesat_report.py` writes this page from the files
next to it.

**Result.** 22 of 22 operating limits pass. 0 of 4 survival
limits are shown to hold, and 9 nodes have no published survival limit.

**Open points.**

1. *Power.* In the environment that leaves the least power (`cold_albedo`) the
   cells deliver 4.36 W over an orbit. Load and heaters take 4.04 W,
   so 0.32 W or 7 % are left. The model has no losses in
   converters and harness and no ageing of the cells. Over the input ranges the heaters
   can need 1.31 W more, which is 0.99 W too much. The lower
   limits of battery, payload, transceiver therefore hold with nominal inputs only.
2. *Survival.* The cells cannot sustain: cold survival, +x end to Sun. Such an attitude
   has to be excluded from safe mode, or the survival limits stay open.
3. *Choices of the model.* Tabulated normal emittance taken for the whole hemisphere.
   With the alternative (5 % lower on the outer coatings) the battery gets
   2.8 K hotter, but only 2.6 K are left after the allowance.
   The [assumptions page](assumptions.md) gives the size of every assumption and lists
   those without a number.

## 1. What temperatures will the equipment reach?

Hottest and coldest values in °C while operating, with heaters, and the minutes after
orbit noon at which they occur:

| Part | Hottest | At [min] | Set by | Coldest | At [min] | Set by |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| end faces | 29.4 | 18 | hot operating, nadir | −32.5 | 64 | cold operating, nadir |
| long faces | 32.9 | 14 | hot operating, nadir | −35.5 | 66 | cold operating, nadir |
| payload | 37.3 | 36 | hot operating, nadir | −8.2 | 59 | cold operating, nadir |
| computer | 37.7 | 19 | hot transmit, nadir | −9.7 | 74 | cold operating, nadir |
| transceiver | 49.0 | 18 | hot transmit, nadir | −17.0 | 66 | cold operating, nadir |
| magnetorquer board | 32.6 | 16 | hot transmit, nadir | −25.6 | 64 | cold operating, nadir |
| battery | 35.1 | 44 | hot operating, nadir | 1.8 | 81 | cold operating, nadir |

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
| battery hottest | 7.3 K | 28.6 / 34.8 / 40.9 | 40.3 to 42.0 | Absorptivity of the solar cells: −5.6 / +5.3 K; Resistance of the stack and payload mounts: −4.0 / +2.9 K; Absorptivity of the silver Teflon: −1.4 / +1.4 K |
| transceiver hottest | 7.2 K | 43.3 / 49.2 / 55.0 | 54.0 to 55.7 | Absorptivity of the solar cells: −5.1 / +4.8 K; Conductance between boards: +4.0 / −2.6 K; Power of the electronics: −2.2 / +2.1 K |
| long faces coldest | 3.2 K | – | – | Absorptivity of the solar cells: −2.6 / +2.5 K; Emissivity of the solar cells: +1.1 / −1.1 K; Absorptivity of the end faces: −1.0 / +1.0 K |
| heater demand | 1.31 W | – | – | Resistance of the stack and payload mounts: +1.15 / −0.51 W; Absorptivity of the solar cells: +0.53 / −0.42 W; Absorptivity of the end faces: +0.20 / −0.20 W |

## 3. What should change?

Hottest / coldest values in °C without heaters, with twice the time step of the other
sections. *Heat* keeps battery, payload, transceiver at their switch-on
temperatures in the coldest half hour. *Power left* is what the cells deliver over a
whole orbit minus load and heaters.

| Design | battery | payload | transceiver | long faces, coldest | heat [W] | power left [W] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 41.8 / −18.5 | 41.4 / −27.4 | 61.2 / −23.2 | −43.6 | 5.52 | −1.34 |
| selected | 35.1 / −17.7 | 37.3 / −21.8 | 48.9 / −21.1 | −36.7 | 2.07 | +0.32 |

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
| payload, hot transmit | 0.00 | 0.00 | −0.62 | −0.04 | +0.66 |
| transceiver, hot transmit | +4.04 | 0.00 | 0.00 | −1.66 | −2.38 |
| battery, hot transmit | +0.13 | 0.00 | 0.00 | 0.00 | −0.13 |
| payload, cold operating | 0.00 | +0.96 | −1.44 | −0.10 | +0.58 |
| transceiver, cold operating | +0.52 | 0.00 | 0.00 | −0.50 | −0.02 |
| battery, cold operating | +0.13 | +1.11 | 0.00 | 0.00 | −1.24 |

[heat.csv](heat.csv) has every path of every node. The steps in between and the
alternatives are in
[D-047](../../../DECISIONS.md#d-047-design-study-of-the-3u-example).
The input to measure first is the one that moves the heater demand most:
Resistance of the stack and payload mounts: +1.15 / −0.51 W.

## 4. Are the requirements met?

Limits and temperatures in °C, the other numbers in K. *Allowance* is the combined
effect of the input ranges and *left* the margin after it. A limit that a heater holds
has no allowance in kelvin, its uncertainty is the heater demand of section 2.
*Numerical* is the error estimated from a run with half the time step.

| Limit | Reached | Margin | Allowance | Left | Numerical | Verdict | Set by |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| battery ≤ 45 | 35.1 | +9.9 | 7.3 | +2.6 | 0.01 | pass | hot operating, nadir |
| battery ≥ 0 | 1.8 | +1.8 | heater |  | 0.07 | pass | cold operating, nadir |
| payload ≤ 50 | 37.3 | +12.7 | 8.2 | +4.5 | 0.01 | pass | hot operating, nadir |
| payload ≥ −10 | −8.2 | +1.8 | heater |  | 0.05 | pass | cold operating, nadir |
| computer ≤ 65 | 37.7 | +27.3 | 6.0 | +21.3 | 0.02 | pass | hot transmit, nadir |
| computer ≥ −25 | −9.7 | +15.3 | 4.6 | +10.7 | 0.18 | pass | cold operating, nadir |
| transceiver ≤ 60 | 49.0 | +11.0 | 7.2 | +3.9 | 0.04 | pass | hot transmit, nadir |
| transceiver ≥ −20 | −17.0 | +3.0 | heater |  | 0.26 | pass | cold operating, nadir |
| magnetorquer board ≤ 70 | 32.6 | +37.4 | 6.2 | +31.2 | 0.07 | pass | hot transmit, nadir |
| magnetorquer board ≥ −40 | −25.6 | +14.4 | 4.1 | +10.3 | 0.22 | pass | cold operating, nadir |
| panel +y ≤ 80 | 32.9 | +47.1 | 7.4 | +39.7 | 0.04 | pass | hot operating, nadir |
| panel +y ≥ −40 | −34.7 | +5.3 | 3.2 | +2.1 | 0.23 | pass | cold operating, nadir |
| panel -y ≤ 80 | 22.9 | +57.1 | 6.1 | +51.0 | 0.04 | pass | hot transmit, nadir |
| panel -y ≥ −40 | −34.7 | +5.3 | 3.2 | +2.1 | 0.23 | pass | cold operating, nadir |
| panel +z ≤ 80 | 25.6 | +54.4 | 6.6 | +47.8 | 0.06 | pass | hot operating, nadir |
| panel +z ≥ −40 | −35.5 | +4.5 | 3.2 | +1.3 | 0.22 | pass | cold operating, nadir |
| panel -z ≤ 80 | 26.8 | +53.2 | 6.3 | +46.9 | 0.09 | pass | hot operating, nadir |
| panel -z ≥ −40 | −33.6 | +6.4 | 3.2 | +3.1 | 0.17 | pass | cold operating, nadir |
| panel +x ≤ 80 | 27.2 | +52.8 | 5.8 | +46.9 | 0.12 | pass | hot transmit, nadir |
| panel +x ≥ −40 | −32.5 | +7.5 | 3.3 | +4.1 | 0.14 | pass | cold operating, nadir |
| panel -x ≤ 80 | 29.4 | +50.6 | 6.1 | +44.5 | 0.17 | pass | hot operating, nadir |
| panel -x ≥ −40 | −32.5 | +7.5 | 3.7 | +3.8 | 0.25 | pass | cold operating, nadir |

Survival. The values are those of the orbits that the cells can sustain:

| Limit | Reached | Margin | Allowance | Left | Numerical | Verdict | Set by |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| battery ≤ 60 | 27.6 | +32.4 | 7.1 | +25.3 | 0.01 | not assessed | hot survival, long edge to Sun |
| battery ≥ −20 | 1.7 | +21.7 | heater |  | 0.63 | not assessed | cold survival, nadir |
| payload ≤ 75 | 26.5 | +48.5 | 7.1 | +41.5 | 0.00 | not assessed | hot survival, long edge to Sun |
| payload ≥ −10 | −8.2 | +1.8 | heater |  | 0.71 | not assessed | cold survival, nadir |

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
| Heat balance | closes at every node within 7e-14 W |
| Method | closed-form and published cases in [VALIDATION.md](../../../VALIDATION.md) |
| Hardware | none |

Made with thermal-network 0.3.0, source hash `1c8e548ce816`.
This command runs everything again and compares the numbers:

```bash
python examples/cubesat_report.py --check examples/reports/cubesat_3u
```
