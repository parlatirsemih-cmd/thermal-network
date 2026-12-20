"""A heater inside a spherical shell. Run python examples/enclosure_uncertainty.py.

Both surfaces are isothermal, opaque, grey and diffuse. The shell is held
at 280 K. The support is represented by a lumped conductance with negligible
shadowing. All values are illustrative (notes 06 and 07, V-24).
"""

from __future__ import annotations

from thermal_network import (
    SIGMA,
    Model,
    UniformInput,
    add_enclosure,
    linearized_uncertainty,
    monte_carlo,
    solve_steady,
)

SHELL_K = 280.0
AREAS = (0.02, 0.08)  # m², inner sphere and inside of outer shell
SHELL_EPS = 0.6
INPUTS = {
    "Q": UniformInput(4.0, 0.20, "W", "illustrative heater power"),
    "G": UniformInput(0.10, 0.01, "W/K", "illustrative support"),
    "eps": UniformInput(0.80, 0.04, "1", "illustrative inner coating"),
}


def solve(x: dict[str, float]) -> tuple[float, float]:
    """Return heater temperature [K] and effective exchange area [m²]."""
    model = Model()
    model.add_node("heater", capacitance=50.0, T0=SHELL_K, q=x["Q"])
    model.add_boundary("shell", T=SHELL_K)
    model.add_conductor("heater", "shell", G=x["G"])
    fraction = AREAS[0] / AREAS[1]
    (link,) = add_enclosure(
        model,
        ["heater", "shell"],
        AREAS,
        [x["eps"], SHELL_EPS],
        [[0.0, 1.0], [fraction, 1.0 - fraction]],
    )
    return float(solve_steady(model)[0]), link.R


def response(x: dict[str, float]) -> dict[str, float]:
    return {"T_K": solve(x)[0]}


def main() -> None:
    nominal = {k: p.nominal for k, p in INPUTS.items()}
    t, area = solve(nominal)
    conduction = nominal["G"] * (t - SHELL_K)
    radiation = SIGMA * area * (t**4 - SHELL_K**4)
    print(f"Heater {t:.5f} K, exchange area {area:.8f} m²")
    print(f"Support {conduction:.5f} W, radiation {radiation:.5f} W")
    print(f"Heat imbalance {nominal['Q'] - conduction - radiation:.3e} W")
    local = linearized_uncertainty(response, INPUTS, fraction=0.01)["T_K"]
    for k, effect in local.effect.items():
        print(f"{k} signed effect {effect:+.5f} K")
    print(f"First-order standard uncertainty {local.u:.5f} K")
    study = monte_carlo(response, INPUTS, samples=1024, seed=1107)
    print("Sample statistics in K", study.summary()["T_K"])


if __name__ == "__main__":
    main()
