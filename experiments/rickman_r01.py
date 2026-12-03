"""R-01 (first source): Rickman, "A Simplified, Closed-Form Method for Screening
Spacecraft Orbital Heating Variations", NASA JSC, TFAWS paper, Table 1 (the
paper gives no year; the TFAWS02 path of the PDF suggests 2002).

1 ft cube, alpha = eps = 1 on all faces, nadir pointing, circular orbit at
220 nmi. Solar 443.7 Btu/(h ft^2), albedo 0.3, Earth IR 77.0 Btu/(h ft^2).
Orbit-average total heating of the box [Btu/h]:
  "closed"   Rickman's closed form (simple albedo model, cylindrical shadow),
  "detailed" TSS Monte Carlo, 10 000 rays per surface and heating component.
The paper does not state the Earth radius; WGS 84 (D-014) is used here. The
fluxes come from the Earth's surface (source_altitude = 0), as in the paper.
Tolerances and the pass/fail check of this case are in VALIDATION.md (R-01a)
and tests/test_reference_rickman.py.

Run:  python experiments/rickman_r01.py
"""

from __future__ import annotations

from thermal_network.environment import Environment, Surface, orbital_loads
from thermal_network.orbit import CircularOrbit

BTU_PER_H_PER_W = 3.412141633
W_M2_PER_BTU_H_FT2 = 3.154590745
FT2 = 0.09290304  # m^2
NMI = 1852.0  # m

# beta [deg]: (closed form, TSS detailed) [Btu/h]; Table 1 is symmetric in beta.
TABLE_1 = {
    0: (581.7, 581.9),
    20: (653.9, 654.2),
    40: (682.8, 682.6),
    60: (691.9, 692.3),
    70: (784.2, 786.5),
    71: (787.9, 788.6),
    80: (706.4, 707.8),
    90: (600.1, 607.4),
}

ENV = Environment(
    solar_flux=443.7 * W_M2_PER_BTU_H_FT2,
    earth_ir=77.0 * W_M2_PER_BTU_H_FT2,
    albedo=0.3,
    source_altitude=0.0,
)
FACES = [(0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
BOX = [Surface(f"face{i}", FT2, 1.0, 1.0, n) for i, n in enumerate(FACES)]


def orbit_average(beta: float, albedo: str) -> float:
    """Orbit-average heating of the whole box [Btu/h]."""
    orbit = CircularOrbit(220 * NMI, beta)
    table = orbital_loads(orbit, BOX, ENV, orbit.period, albedo=albedo)  # type: ignore[arg-type]
    return float(table.mean(0.0, orbit.period).sum()) * BTU_PER_H_PER_W


def main() -> None:
    orbit = CircularOrbit(220 * NMI, 0.0)
    print(f"Critical beta at 220 nmi: {orbit.beta_critical_deg:.2f} deg\n")
    print(
        "| beta | ours, simple | Rickman closed | ours, exact | TSS "
        "| exact vs TSS | simple vs TSS |"
    )
    print("|---|---|---|---|---|---|---|")
    for beta, (closed, tss) in TABLE_1.items():
        simple, exact = orbit_average(beta, "simple"), orbit_average(beta, "exact")
        print(
            f"| {beta}° | {simple:.1f} | {closed:.1f} | {exact:.1f} | {tss:.1f} "
            f"| {100 * (exact - tss) / tss:+.2f} % | {100 * (simple - tss) / tss:+.2f} % |"
        )


if __name__ == "__main__":
    main()
