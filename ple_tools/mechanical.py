"""Mechanical / HVAC engineering verification helpers (ASHRAE / Hydronics).

Covers:
- Hydronic pipe velocity and Reynolds number checks (SI & Imperial)
- Heat-rejection energy balance (`Q = 500 * GPM * dT` and `Q = m_dot * cp * dT`)
- Cooling-water flush-plan turnover, duration, and scouring velocity checks
- Psychrometric state & ASHRAE TC 9.9 envelope checks (pure Python stdlib)
"""
from __future__ import annotations

import math


def check_hydronic_pipe_velocity(
    flow_gpm: float | None = None,
    inner_diameter_in: float | None = None,
    flow_lps: float | None = None,
    inner_diameter_mm: float | None = None,
    min_velocity_fps: float = 2.0,
    max_velocity_fps: float = 8.0,
) -> dict:
    """Checks hydronic pipe velocity (ft/s and m/s) and turbulent Reynolds number."""
    if flow_gpm is not None and inner_diameter_in is not None:
        if flow_gpm < 0 or inner_diameter_in <= 0:
            raise ValueError("flow_gpm must be >= 0 and inner_diameter_in > 0")
        flow_m3_s = flow_gpm * 0.0000630901964
        d_m = inner_diameter_in * 0.0254
    elif flow_lps is not None and inner_diameter_mm is not None:
        if flow_lps < 0 or inner_diameter_mm <= 0:
            raise ValueError("flow_lps must be >= 0 and inner_diameter_mm > 0")
        flow_m3_s = flow_lps * 1e-3
        d_m = inner_diameter_mm * 1e-3
    else:
        raise ValueError(
            "Provide either (flow_gpm, inner_diameter_in) or (flow_lps, inner_diameter_mm)"
        )

    area_m2 = math.pi * (d_m / 2.0) ** 2
    vel_mps = flow_m3_s / area_m2
    vel_fps = vel_mps / 0.3048
    # Kinematic viscosity of water at ~20 C: 1.004e-6 m^2/s
    reynolds = vel_mps * d_m / 1.004e-6

    errors: list[str] = []
    if vel_fps < min_velocity_fps:
        errors.append(
            f"Velocity {vel_fps:.2f} ft/s < minimum {min_velocity_fps:.2f} ft/s (air/sediment settling risk)"
        )
    if vel_fps > max_velocity_fps:
        errors.append(
            f"Velocity {vel_fps:.2f} ft/s > maximum {max_velocity_fps:.2f} ft/s (erosion/noise risk)"
        )

    return {
        "passed": len(errors) == 0,
        "velocity_fps": round(vel_fps, 4),
        "velocity_mps": round(vel_mps, 4),
        "reynolds": round(reynolds, 1),
        "turbulent": reynolds >= 4000.0,
        "code_ref": "ASHRAE Handbook Fundamentals Ch. 22",
        "errors": errors,
    }


def check_heat_rejection_balance_ip(
    flow_gpm: float,
    delta_t_f: float,
    expected_btuh: float | None = None,
    expected_tons: float | None = None,
    fluid_factor: float = 500.0,
    tolerance_pct: float = 2.0,
) -> dict:
    """Verifies Imperial hydronic heat balance `Q = 500 * GPM * delta_T` (BTU/h and TR)."""
    if flow_gpm < 0 or delta_t_f < 0 or fluid_factor <= 0:
        raise ValueError("flow_gpm and delta_t_f must be >= 0 and fluid_factor > 0")

    q_btuh = fluid_factor * flow_gpm * delta_t_f
    q_tons = q_btuh / 12000.0
    q_kw = q_btuh * 0.2930710701722222 / 1000.0

    errors: list[str] = []
    if expected_btuh is not None and expected_btuh > 0:
        err_pct = 100.0 * abs(q_btuh - expected_btuh) / expected_btuh
        if err_pct > tolerance_pct:
            errors.append(
                f"BTU/h mismatch: computed {q_btuh:.1f} vs expected {expected_btuh:.1f} ({err_pct:.2f}% > {tolerance_pct:.2f}%)"
            )
    if expected_tons is not None and expected_tons > 0:
        err_pct = 100.0 * abs(q_tons - expected_tons) / expected_tons
        if err_pct > tolerance_pct:
            errors.append(
                f"Cooling tons mismatch: computed {q_tons:.2f} TR vs expected {expected_tons:.2f} TR ({err_pct:.2f}% > {tolerance_pct:.2f}%)"
            )

    return {
        "passed": len(errors) == 0,
        "q_btuh": round(q_btuh, 2),
        "q_tons": round(q_tons, 4),
        "q_kw": round(q_kw, 4),
        "formula": "Q = fluid_factor * GPM * delta_T_F",
        "errors": errors,
    }


def check_heat_rejection_balance_si(
    mass_flow_kg_s: float,
    delta_t_c: float,
    cp_kj_kg_k: float = 4.184,
    expected_kw: float | None = None,
    tolerance_pct: float = 2.0,
) -> dict:
    """Verifies SI hydronic heat balance `Q = m_dot * cp * delta_T` (kW)."""
    if mass_flow_kg_s < 0 or delta_t_c < 0 or cp_kj_kg_k <= 0:
        raise ValueError("mass_flow_kg_s and delta_t_c must be >= 0 and cp_kj_kg_k > 0")

    q_kw = mass_flow_kg_s * cp_kj_kg_k * delta_t_c
    errors: list[str] = []
    if expected_kw is not None and expected_kw > 0:
        err_pct = 100.0 * abs(q_kw - expected_kw) / expected_kw
        if err_pct > tolerance_pct:
            errors.append(
                f"kW mismatch: computed {q_kw:.3f} vs expected {expected_kw:.3f} ({err_pct:.2f}% > {tolerance_pct:.2f}%)"
            )

    return {
        "passed": len(errors) == 0,
        "q_kw": round(q_kw, 4),
        "q_tons": round(q_kw / 3.516852842066667, 4),
        "formula": "Q = m_dot * cp * delta_T_C",
        "errors": errors,
    }


def check_flush_plan(
    pipe_length_ft: float,
    inner_diameter_in: float,
    flush_flow_gpm: float,
    target_turnovers: float = 3.0,
    min_flush_velocity_fps: float = 3.0,
    available_duration_min: float | None = None,
) -> dict:
    """Verifies cooling-water flush plan scouring velocity, volume, and turnover duration."""
    if pipe_length_ft <= 0 or inner_diameter_in <= 0 or flush_flow_gpm <= 0 or target_turnovers <= 0:
        raise ValueError("pipe_length_ft, inner_diameter_in, flush_flow_gpm, and target_turnovers must be > 0")

    area_ft2 = math.pi * ((inner_diameter_in / 12.0) / 2.0) ** 2
    pipe_volume_ft3 = area_ft2 * pipe_length_ft
    pipe_volume_gal = pipe_volume_ft3 * 7.48051948
    turnover_min = pipe_volume_gal / flush_flow_gpm
    total_flush_min = turnover_min * target_turnovers
    total_flush_gal = pipe_volume_gal * target_turnovers

    vel_check = check_hydronic_pipe_velocity(
        flow_gpm=flush_flow_gpm,
        inner_diameter_in=inner_diameter_in,
        min_velocity_fps=min_flush_velocity_fps,
        max_velocity_fps=15.0,
    )

    errors = list(vel_check["errors"])
    if available_duration_min is not None and total_flush_min > available_duration_min:
        errors.append(
            f"Required flush time {total_flush_min:.1f} min exceeds window {available_duration_min:.1f} min"
        )

    return {
        "passed": len(errors) == 0,
        "pipe_volume_gal": round(pipe_volume_gal, 2),
        "turnover_min": round(turnover_min, 2),
        "total_flush_min": round(total_flush_min, 2),
        "total_flush_gal": round(total_flush_gal, 2),
        "flush_velocity_fps": vel_check["velocity_fps"],
        "turbulent": vel_check["turbulent"],
        "errors": errors,
    }


def check_psychrometrics(
    dry_bulb_c: float,
    relative_humidity_pct: float,
    pressure_kpa: float = 101.325,
    check_ashrae_tc99: bool = False,
) -> dict:
    """Computes moist-air psychrometric properties and optionally checks ASHRAE TC 9.9."""
    if not (0.0 < relative_humidity_pct <= 100.0):
        raise ValueError(f"relative_humidity_pct must be in (0, 100], got {relative_humidity_pct}")
    if pressure_kpa <= 0:
        raise ValueError(f"pressure_kpa must be positive, got {pressure_kpa}")

    # Magnus-Tetens saturation vapor pressure (kPa) for T in [-40, 60] C
    p_ws_kpa = 0.61078 * math.exp((17.27 * dry_bulb_c) / (dry_bulb_c + 237.3))
    p_w_kpa = (relative_humidity_pct / 100.0) * p_ws_kpa
    if p_w_kpa >= pressure_kpa:
        raise ValueError("Vapor pressure >= total atmospheric pressure")

    humidity_ratio = 0.621945 * p_w_kpa / (pressure_kpa - p_w_kpa)
    # Inverse Magnus for dew point
    gamma = math.log(p_w_kpa / 0.61078)
    dew_point_c = (237.3 * gamma) / (17.27 - gamma)
    # Specific enthalpy (kJ/kg dry air)
    enthalpy_kj_kg = 1.006 * dry_bulb_c + humidity_ratio * (2501.0 + 1.86 * dry_bulb_c)

    errors: list[str] = []
    if check_ashrae_tc99:
        if not (18.0 <= dry_bulb_c <= 27.0):
            errors.append(f"Dry bulb {dry_bulb_c:.1f} C outside ASHRAE TC 9.9 recommended 18-27 C")
        if not (5.5 <= dew_point_c <= 15.0):
            errors.append(f"Dew point {dew_point_c:.1f} C outside ASHRAE TC 9.9 recommended 5.5-15 C")
        if relative_humidity_pct > 60.0:
            errors.append(f"Relative humidity {relative_humidity_pct:.1f}% > ASHRAE TC 9.9 60% limit")

    return {
        "passed": len(errors) == 0,
        "dry_bulb_c": round(dry_bulb_c, 3),
        "relative_humidity_pct": round(relative_humidity_pct, 2),
        "dew_point_c": round(dew_point_c, 3),
        "humidity_ratio_kg_kg": round(humidity_ratio, 6),
        "enthalpy_kj_kg": round(enthalpy_kj_kg, 3),
        "p_ws_kpa": round(p_ws_kpa, 4),
        "p_w_kpa": round(p_w_kpa, 4),
        "errors": errors,
    }
