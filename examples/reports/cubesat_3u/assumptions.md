# Assumptions of the 3U review

What each assumption is worth for the selected design. The numbers are changes against
the [report](report.md): positive means hotter, or more heat needed, than reported. The
heaters keep their nominal power in the three temperature columns.

## Choices of the model

| Assumption | Alternative | battery hottest [K] | transceiver hottest [K] | long faces coldest [K] | heater demand [W] |
| --- | --- | ---: | ---: | ---: | ---: |
| Environment averaged over the time just below the time constant | the next longer tabulated time | −0.4 | −1.7 | −0.2 | −0.44 |
| Transmits all the time | 10 minutes per orbit | – | −1.4 | – | – |
| Emissivity of the boards read as a hemispherical value | 0.85 instead of 0.90, if the table gives the normal one | +0.1 | +0.5 | 0.0 | −0.01 |

A dash means not computed.

## Inputs with a range

Changes at the low / high end:

| Input and range | battery hottest [K] | transceiver hottest [K] | long faces coldest [K] | heater demand [W] |
| --- | ---: | ---: | ---: | ---: |
| Absorptivity of the solar cells, 0.76 to 0.96 | −5.7 / +5.4 | −5.2 / +4.9 | −2.7 / +2.5 | +0.45 / −0.43 |
| Conductance between boards [W/K], 0.01 to 0.07 | +0.4 / −0.4 | +4.0 / −2.6 | 0.0 / 0.0 | −0.07 / +0.07 |
| Resistance of the stack and payload mounts (factor), 0.5 to 1.5 | −3.9 / +2.8 | −1.3 / +0.9 | +0.4 / −0.2 | +1.12 / −0.45 |
| Power of the electronics (factor), 0.9 to 1.1 | −1.2 / +1.2 | −2.2 / +2.2 | −0.2 / +0.2 | +0.04 / −0.04 |
| Absorptivity of the silver Teflon, 0.0008 to 0.159 | −1.5 / +1.4 | −1.3 / +1.3 | −0.7 / +0.7 | +0.12 / −0.12 |
| Emissivity of the solar cells, 0.751 to 0.811 | +1.3 / −1.3 | +1.2 / −1.1 | +1.2 / −1.2 | −0.15 / +0.14 |
| Absorptivity of the end faces, 0.8 to 1 | −0.5 / +0.5 | −0.4 / +0.4 | −1.1 / +1.0 | +0.21 / −0.21 |
| Emissivity of the aluminium foil, 0.00839 to 0.0684 | +0.7 / −0.6 | 0.0 / 0.0 | 0.0 / 0.0 | −0.09 / +0.09 |

The other 9 inputs change these temperatures by less than 0.5 K
and the heater demand by less than 0.1 W. [assumptions.csv](assumptions.csv) has all of
them with the sources of the ranges and alternatives.

## Without a number

*Error* is the direction in which the report is wrong if the assumption fails.

| Assumption | What is left out | Error |
| --- | --- | --- |
| One temperature per board | a part on a board is hotter than its board | too cool |
| Payload without cables and opening | both are further heat paths | too little heat |
| No losses in converters and harness, no ageing of the cells | all three | too much power |
| Exact pointing | tumbling, other attitudes after a fault | either way |
| Material values do not vary with temperature | k(T), c(T), emittance(T) | either way |
| Constant heat of the battery | charge and discharge over the orbit | either way |
