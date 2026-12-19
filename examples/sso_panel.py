"""One panel, two coatings, four seasons in a dawn-dusk orbit (D-030).

Run from the repository root with python examples/sso_panel.py.
Use --steps 720 and --steps 1440 to refine both time grids.
Each snapshot starts at orbit noon and 293.15 K. The common environment
isolates the effect of geometry. These are first orbits, with illustrative
panel properties, no neighbouring hardware and no electrical power extraction.
"""

import argparse

from thermal_network import (
    CircularOrbit,
    Model,
    Surface,
    design_environments,
    orbital_loads,
    solve_transient,
    sso_inclination,
)


def main(steps: int = 360) -> None:
    if steps < 1:
        raise ValueError("steps must be positive")
    altitude = 500e3  # m
    inclination = sso_inclination(altitude)
    # Hold the high-inclination 128 s hot pair fixed for comparison (D-017).
    env = design_environments(inclination, averaging_time_s=128.0)["hot_combined"]
    model = Model()
    model.add_node("panel", capacitance=100.0, T0=293.15)
    model.add_boundary("space", T=3.0)
    # -y points toward the Sun at negative beta. Same node, different coatings.
    faces = [
        Surface("panel", 0.03, absorptivity=0.85, emissivity=0.8, normal=(0.0, -1.0, 0.0)),
        Surface("panel", 0.03, absorptivity=0.20, emissivity=0.6, normal=(0.0, 1.0, 0.0)),
    ]
    for face in faces:
        face.add_to(model)

    print(f"500 km, mean LTAN 06:00, i = {inclination:.3f} deg, one orbit from 293.15 K")
    print(f"Time step P/{steps}. Refine the time grid to check the temperature extrema.")
    print("Solar longitude [deg] | beta [deg] | eclipse [min] | mean input [W] | min / max [K]")
    for longitude in (0, 90, 180, 270):
        orbit = CircularOrbit.from_ltan(altitude, ltan_h=6.0, solar_longitude_deg=longitude)
        P = orbit.period
        loads = orbital_loads(orbit, faces, env, t_end=P, max_dt=P / steps)
        _, T = solve_transient(model, t_end=P, dt=P / steps, loads=loads)
        panel = T[:, model.index("panel")]
        print(
            f"{longitude:21d} | {orbit.beta_deg:10.2f} | {P * orbit.eclipse_fraction / 60:13.2f} | "
            f"{loads.mean(0.0, P)[0]:14.3f} | {panel.min():.2f} / {panel.max():.2f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare four seasonal snapshots of one panel.")
    parser.add_argument("--steps", type=int, default=360, help="steps per orbit (default 360)")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    main(args.steps)
