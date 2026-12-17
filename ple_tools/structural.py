"""Structural engineering verification helpers (ASCE-7 / AISC / SDI).

Covers:
- ASCE-7 LRFD load combinations (`1.4D`, `1.2D + 1.6L`, `1.2D + 1.0W + L`, `1.2D + 1.0E + 0.5L`, uplift)
- Diaphragm unit shear demand/capacity & aspect-ratio checks
- Roof-deck gravity & wind-uplift capacity checks
- Demand-to-capacity ratio (DCR) and safety-factor checks
"""
from __future__ import annotations


def asce7_lrfd_combinations(
    dead: float = 0.0,
    live: float = 0.0,
    roof_live: float = 0.0,
    snow: float = 0.0,
    rain: float = 0.0,
    wind: float = 0.0,
    seismic: float = 0.0,
    include_uplift: bool = True,
) -> dict:
    """Evaluates ASCE-7 LRFD load combinations and returns the governing demand."""
    roof_env = max(roof_live, snow, rain)
    combos: dict[str, float] = {
        "1.4D": 1.4 * dead,
        "1.2D + 1.6L + 0.5(Lr|S|R)": 1.2 * dead + 1.6 * live + 0.5 * roof_env,
        "1.2D + 1.6(Lr|S|R) + (L|0.5W)": 1.2 * dead + 1.6 * roof_env + max(live, 0.5 * abs(wind)),
        "1.2D + 1.0W + L + 0.5(Lr|S|R)": 1.2 * dead + 1.0 * abs(wind) + live + 0.5 * roof_env,
        "1.2D + 1.0E + 0.5L + 0.2S": 1.2 * dead + 1.0 * abs(seismic) + 0.5 * live + 0.2 * snow,
    }
    if include_uplift:
        combos["0.9D - 1.0W (uplift)"] = 0.9 * dead - 1.0 * abs(wind)
        combos["0.9D - 1.0E (uplift)"] = 0.9 * dead - 1.0 * abs(seismic)

    rounded = {k: round(v, 4) for k, v in combos.items()}
    governing_combo = max(rounded, key=lambda k: abs(rounded[k]))
    min_uplift_combo = min(rounded, key=lambda k: rounded[k])
    return {
        "combinations": rounded,
        "governing_combo": governing_combo,
        "governing_demand": rounded[governing_combo],
        "min_net_combo": min_uplift_combo,
        "min_net_demand": rounded[min_uplift_combo],
        "code_ref": "ASCE 7-22 Section 2.3.1",
    }


def check_diaphragm_shear(
    total_shear: float,
    diaphragm_depth: float,
    diaphragm_span: float,
    unit_capacity: float,
    phi: float = 1.0,
    max_aspect_ratio: float = 4.0,
) -> dict:
    """Checks diaphragm unit shear (`V / depth`) against capacity and aspect ratio (`span / depth`).

    `total_shear` and `unit_capacity` must be in consistent force / force-per-unit-length units
    (e.g., `lbf` with `ft` and `plf`, or `kN` with `m` and `kN/m`).
    Pass `phi=1.0` if `unit_capacity` is already factored (`phi * Vn`) or ASD allowable.
    """
    if total_shear < 0:
        raise ValueError(f"total_shear must be non-negative, got {total_shear}")
    if diaphragm_depth <= 0 or diaphragm_span <= 0:
        raise ValueError("diaphragm_depth and diaphragm_span must be positive")
    if unit_capacity <= 0 or phi <= 0:
        raise ValueError("unit_capacity and phi must be positive")

    unit_demand = total_shear / diaphragm_depth
    design_capacity = phi * unit_capacity
    dcr = unit_demand / design_capacity
    aspect_ratio = diaphragm_span / diaphragm_depth

    errors: list[str] = []
    if dcr > 1.0:
        errors.append(
            f"Diaphragm shear DCR {dcr:.3f} > 1.0 (demand {unit_demand:.2f} > capacity {design_capacity:.2f})"
        )
    if aspect_ratio > max_aspect_ratio:
        errors.append(
            f"Diaphragm aspect ratio {aspect_ratio:.2f}:1 exceeds max {max_aspect_ratio:.2f}:1"
        )

    return {
        "passed": len(errors) == 0,
        "unit_demand": round(unit_demand, 4),
        "design_capacity": round(design_capacity, 4),
        "dcr": round(dcr, 4),
        "aspect_ratio": round(aspect_ratio, 4),
        "code_ref": "ASCE 7 / AISC / SDI Diaphragm Design",
        "errors": errors,
    }


def check_roof_deck_capacity(
    dead_psf: float,
    live_or_snow_psf: float,
    wind_uplift_psf: float,
    allowable_gravity_psf: float,
    allowable_uplift_psf: float,
    span_ft: float | None = None,
    max_span_ft: float | None = None,
) -> dict:
    """Checks steel/composite roof deck gravity and net uplift DCRs."""
    if allowable_gravity_psf <= 0 or allowable_uplift_psf <= 0:
        raise ValueError("Allowable gravity and uplift capacities must be positive")
    if dead_psf < 0 or live_or_snow_psf < 0 or wind_uplift_psf < 0:
        raise ValueError("Load magnitudes must be non-negative")

    gravity_demand_psf = dead_psf + live_or_snow_psf
    net_uplift_psf = max(0.0, wind_uplift_psf - 0.6 * dead_psf)
    gravity_dcr = gravity_demand_psf / allowable_gravity_psf
    uplift_dcr = net_uplift_psf / allowable_uplift_psf

    errors: list[str] = []
    if gravity_dcr > 1.0:
        errors.append(
            f"Roof deck gravity DCR {gravity_dcr:.3f} > 1.0 ({gravity_demand_psf:.1f} > {allowable_gravity_psf:.1f} psf)"
        )
    if uplift_dcr > 1.0:
        errors.append(
            f"Roof deck net uplift DCR {uplift_dcr:.3f} > 1.0 ({net_uplift_psf:.1f} > {allowable_uplift_psf:.1f} psf)"
        )
    if span_ft is not None and max_span_ft is not None and span_ft > max_span_ft:
        errors.append(
            f"Roof deck span {span_ft:.2f} ft exceeds max span {max_span_ft:.2f} ft"
        )

    return {
        "passed": len(errors) == 0,
        "gravity_demand_psf": round(gravity_demand_psf, 3),
        "net_uplift_psf": round(net_uplift_psf, 3),
        "gravity_dcr": round(gravity_dcr, 4),
        "uplift_dcr": round(uplift_dcr, 4),
        "code_ref": "SDI RD / ASCE 7 ASD Uplift (0.6D + W)",
        "errors": errors,
    }


def check_safety_factor(
    demand: float,
    capacity: float,
    min_safety_factor: float = 1.5,
) -> dict:
    """Verifies `capacity / demand >= min_safety_factor` for geotechnical/structural checks."""
    if demand < 0 or capacity <= 0:
        raise ValueError("demand must be >= 0 and capacity must be > 0")
    if min_safety_factor <= 0:
        raise ValueError("min_safety_factor must be positive")

    if demand == 0:
        sf = float("inf")
        dcr = 0.0
        passed = True
    else:
        sf = capacity / demand
        dcr = demand / capacity
        passed = sf >= min_safety_factor

    errors: list[str] = []
    if not passed:
        errors.append(
            f"Safety factor {sf:.3f} < required minimum {min_safety_factor:.3f} (DCR={dcr:.3f})"
        )

    return {
        "passed": passed,
        "safety_factor": round(sf, 4) if sf != float("inf") else sf,
        "min_safety_factor": min_safety_factor,
        "dcr": round(dcr, 4),
        "errors": errors,
    }
