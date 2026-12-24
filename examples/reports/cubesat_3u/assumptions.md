# Assumptions of the 3U review

What each assumption is worth for the selected design. The numbers are changes against
the [report](report.md): positive means hotter, or more power needed, than reported. The
heaters keep their nominal power in the three temperature columns.

## Choices of the model

| Assumption | Alternative | battery hottest [K] | transceiver hottest [K] | long faces coldest [K] | power draw [W] |
| --- | --- | ---: | ---: | ---: | ---: |
| Environment averaged over the time just below the time constant | the next longer tabulated time | −0.9 | −1.7 | −0.1 | −0.06 |
| Transmits all the time | 10 minutes per orbit | −1.0 | −3.9 | – | – |
| Payload spread evenly over the orbit above a beta of 65 deg | on in one block of 50% of the orbit | 0.0 | – | – | – |
| Emissivity of the boards read as a hemispherical value | 0.85 instead of 0.90, if the table gives the normal one | 0.0 | +0.6 | 0.0 | −0.01 |

A dash means not computed.

## Inputs with a range

Changes at the low / high end:

| Input and range | battery hottest [K] | transceiver hottest [K] | long faces coldest [K] | power draw [W] |
| --- | ---: | ---: | ---: | ---: |
| Efficiency between cells and loads, 0.7 to 0.9 | +5.7 / −4.6 | +1.3 / −1.0 | +0.5 / −0.4 | +0.18 / −0.17 |
| Absorptivity of the solar cells, 0.76 to 0.96 | −5.3 / +5.0 | −4.8 / +4.6 | −3.3 / +3.1 | +0.39 / −0.36 |
| Conductance between boards [W/K], 0.01 to 0.07 | −0.2 / +0.1 | +4.7 / −3.0 | 0.0 / 0.0 | −0.02 / +0.03 |
| Power of the electronics (factor), 0.9 to 1.1 | −1.4 / +1.3 | −2.7 / +2.6 | −0.2 / +0.2 | −0.21 / +0.21 |
| Absorptivity of the silver Teflon, 0.0008 to 0.159 | −2.4 / +2.3 | −2.2 / +2.1 | −1.2 / +1.2 | +0.14 / −0.14 |
| Resistance of the stack and payload mounts (factor), 0.5 to 1.5 | −0.7 / +0.6 | −1.3 / +1.0 | 0.0 / 0.0 | +0.14 / −0.11 |
| Emissivity of the solar cells, 0.751 to 0.811 | +1.2 / −1.2 | +1.1 / −1.1 | +1.2 / −1.2 | −0.10 / +0.10 |
| Emissivity of the silver Teflon, 0.636 to 0.696 | +0.6 / −0.6 | +0.6 / −0.6 | +0.6 / −0.6 | −0.05 / +0.05 |
| Emissivity of the interior, 0.785 to 0.845 | +0.4 / −0.4 | +0.6 / −0.5 | 0.0 / 0.0 | −0.03 / +0.03 |
| Emissivity of the aluminium foil, 0.00839 to 0.0684 | +0.5 / −0.4 | +0.1 / 0.0 | 0.0 / 0.0 | −0.10 / +0.10 |
| Resistance of the standoffs under the payload (factor), 0.85 to 1.15 | −0.5 / +0.4 | −0.1 / +0.1 | 0.0 / 0.0 | +0.13 / −0.10 |

The other 8 inputs change these temperatures by less than 0.5 K
and the power draw by less than 0.1 W. [assumptions.csv](assumptions.csv) has all of
them with the sources of the ranges and alternatives.

## Without a number

*Error* is the direction in which the report is wrong if the assumption fails.

| Assumption | What is left out | Error |
| --- | --- | --- |
| One temperature per board | a part on a board is hotter than its board | too cool |
| Payload without cables and opening | both are further heat paths | too little heat |
| Constant losses between cells and loads | they follow the current | either way |
| Efficiency of the cells is 30 % | ageing, temperature, low Sun | too much power |
| Exact pointing | tumbling, other attitudes after a fault | either way |
| Material values do not vary with temperature | k(T), c(T), emittance(T) | either way |
| Constant heat of the battery | charge and discharge over the orbit | either way |
