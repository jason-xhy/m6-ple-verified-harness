"""Electrical engineering verification helpers (NEC / IEC).

Covers:
- Voltage-drop checks (`%VD = 2*L*I*R/V` single-phase, `sqrt(3)*L*I*R/V` 3-phase)
- NEC 240.6(A) / 310.16 ampacity, derating, and breaker sizing checks
- Transformer kVA sizing, FLA, and bolted short-circuit current
- Short-circuit AIC rating (NEC 110.9) and OCPD selective coordination sanity checks
"""
from __future__ import annotations

import math

# NEC 240.6(A) standard ampere ratings for fuses and inverse-time circuit breakers
NEC_STANDARD_OCPD_A: tuple[int, ...] = (
    15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 110, 125, 150, 175,
    200, 225, 250, 300, 350, 400, 450, 500, 600, 700, 800, 1000, 1200, 1600,
    2000, 2500, 3000, 4000, 5000, 6000,
)

# NEC Chapter 9 Table 8 DC/uncoated copper resistance at 75 C (Ohm per 1000 ft)
COPPER_OHM_PER_KFT: dict[str, float] = {
    "14": 3.07,
    "12": 1.93,
    "10": 1.21,
    "8": 0.764,
    "6": 0.491,
    "4": 0.308,
    "3": 0.245,
    "2": 0.194,
    "1": 0.154,
    "1/0": 0.122,
    "2/0": 0.0967,
    "3/0": 0.0766,
    "4/0": 0.0608,
    "250": 0.0515,
    "300": 0.0429,
    "350": 0.0367,
    "400": 0.0321,
    "500": 0.0258,
    "600": 0.0214,
    "750": 0.0171,
}

# NEC Table 310.16 75 C copper ampacity (A) for <= 3 current-carrying conductors
COPPER_AMPACITY_75C_A: dict[str, float] = {
    "14": 20.0,
    "12": 25.0,
    "10": 35.0,
    "8": 50.0,
    "6": 65.0,
    "4": 85.0,
    "3": 100.0,
    "2": 115.0,
    "1": 130.0,
    "1/0": 150.0,
    "2/0": 175.0,
    "3/0": 200.0,
    "4/0": 230.0,
    "250": 255.0,
    "300": 285.0,
    "350": 310.0,
    "400": 335.0,
    "500": 380.0,
    "600": 420.0,
    "750": 475.0,
}


def next_standard_ocpd(required_amps: float) -> int:
    """Returns the smallest NEC 240.6(A) standard breaker rating >= `required_amps`."""
    if required_amps <= 0:
        raise ValueError(f"required_amps must be positive, got {required_amps}")
    for rating in NEC_STANDARD_OCPD_A:
        if rating >= required_amps:
            return rating
    raise ValueError(
        f"Required current {required_amps:.1f} A exceeds max NEC 240.6(A) rating (6000 A)"
    )


def check_voltage_drop(
    current_a: float,
    voltage_v: float,
    length: float,
    resistance_ohm_per_unit: float,
    phase: int = 1,
    power_factor: float = 1.0,
    reactance_ohm_per_unit: float = 0.0,
    parallel_sets: int = 1,
    max_pct_vd: float = 3.0,
) -> dict:
    """Checks conductor voltage drop per NEC 210.19(A) / 215.2(A)(1).

    For 1-phase/DC (`phase=1`): `VD = 2 * L * I * Z_eff / parallel_sets`.
    For 3-phase (`phase=3`): `VD = sqrt(3) * L * I * Z_eff / parallel_sets`.
    where `Z_eff = R * pf + X * sin(acos(pf))`.

    `length` and `resistance_ohm_per_unit` must use matching length units
    (e.g., `length` in kft and `R` in Ohm/kft, or `length` in m and `R` in Ohm/m).
    """
    if voltage_v <= 0:
        raise ValueError(f"voltage_v must be positive, got {voltage_v}")
    if current_a < 0 or length < 0 or resistance_ohm_per_unit < 0:
        raise ValueError("current_a, length, and resistance_ohm_per_unit must be non-negative")
    if parallel_sets < 1:
        raise ValueError(f"parallel_sets must be >= 1, got {parallel_sets}")
    if phase not in (1, 3):
        raise ValueError(f"phase must be 1 or 3, got {phase}")
    if not (0.0 < power_factor <= 1.0):
        raise ValueError(f"power_factor must be in (0, 1], got {power_factor}")

    sin_phi = math.sqrt(max(0.0, 1.0 - power_factor * power_factor))
    z_eff = resistance_ohm_per_unit * power_factor + reactance_ohm_per_unit * sin_phi
    multiplier = 2.0 if phase == 1 else math.sqrt(3.0)
    vd_volts = multiplier * length * current_a * z_eff / parallel_sets
    pct_vd = 100.0 * vd_volts / voltage_v

    warnings: list[str] = []
    if pct_vd > max_pct_vd:
        warnings.append(
            f"Voltage drop {pct_vd:.3f}% exceeds limit {max_pct_vd:.2f}% "
            f"(VD={vd_volts:.3f} V on {voltage_v:.1f} V)"
        )

    return {
        "passed": pct_vd <= max_pct_vd,
        "phase": phase,
        "vd_volts": round(vd_volts, 4),
        "pct_vd": round(pct_vd, 4),
        "max_pct_vd": max_pct_vd,
        "code_ref": "NEC 210.19(A) / 215.2(A)(1)",
        "warnings": warnings,
    }


def check_ampacity_and_breaker(
    continuous_current_a: float,
    non_continuous_current_a: float = 0.0,
    conductor_ampacity_a: float | None = None,
    conductor_awg: str | None = None,
    breaker_rating_a: float | None = None,
    temp_correction_factor: float = 1.0,
    bundling_factor: float = 1.0,
    parallel_sets: int = 1,
    allow_next_size_up: bool = True,
) -> dict:
    """Verifies conductor ampacity and OCPD (breaker) sizing per NEC 210.20 / 240.4 / 310.16."""
    if continuous_current_a < 0 or non_continuous_current_a < 0:
        raise ValueError("Load currents must be non-negative")
    if parallel_sets < 1:
        raise ValueError(f"parallel_sets must be >= 1, got {parallel_sets}")
    if temp_correction_factor <= 0 or bundling_factor <= 0:
        raise ValueError("Derating factors must be positive")

    if conductor_ampacity_a is None:
        if conductor_awg is None or conductor_awg not in COPPER_AMPACITY_75C_A:
            raise ValueError(
                "Provide either conductor_ampacity_a or a valid conductor_awg in COPPER_AMPACITY_75C_A"
            )
        conductor_ampacity_a = COPPER_AMPACITY_75C_A[conductor_awg]

    required_ocpd_a = 1.25 * continuous_current_a + non_continuous_current_a
    total_load_a = continuous_current_a + non_continuous_current_a
    effective_ampacity_a = (
        conductor_ampacity_a * temp_correction_factor * bundling_factor * parallel_sets
    )
    recommended_breaker_a = next_standard_ocpd(required_ocpd_a)
    chosen_breaker_a = float(breaker_rating_a) if breaker_rating_a is not None else float(recommended_breaker_a)

    errors: list[str] = []
    if effective_ampacity_a < total_load_a:
        errors.append(
            f"Derated conductor ampacity {effective_ampacity_a:.1f} A < total load {total_load_a:.1f} A"
        )
    if chosen_breaker_a < required_ocpd_a:
        errors.append(
            f"Breaker rating {chosen_breaker_a:.1f} A < required 125% continuous + 100% non-continuous ({required_ocpd_a:.1f} A)"
        )
    if chosen_breaker_a > effective_ampacity_a:
        if allow_next_size_up and chosen_breaker_a <= 800.0:
            # NEC 240.4(B): next standard rating permitted when ampacity does not match a standard rating
            idx = next((i for i, r in enumerate(NEC_STANDARD_OCPD_A) if r >= effective_ampacity_a), None)
            max_next = NEC_STANDARD_OCPD_A[idx] if idx is not None else effective_ampacity_a
            if chosen_breaker_a > max_next:
                errors.append(
                    f"Breaker {chosen_breaker_a:.1f} A exceeds NEC 240.4(B) next-size-up ({max_next} A) for {effective_ampacity_a:.1f} A conductor"
                )
        else:
            errors.append(
                f"Breaker {chosen_breaker_a:.1f} A exceeds derated conductor ampacity {effective_ampacity_a:.1f} A"
            )

    return {
        "passed": len(errors) == 0,
        "required_ocpd_a": round(required_ocpd_a, 3),
        "total_load_a": round(total_load_a, 3),
        "effective_ampacity_a": round(effective_ampacity_a, 3),
        "chosen_breaker_a": chosen_breaker_a,
        "recommended_breaker_a": recommended_breaker_a,
        "code_ref": "NEC 210.20(A) / 240.4(B) / 240.6(A) / 310.16",
        "errors": errors,
    }


def check_transformer_sizing(
    load_kva: float,
    transformer_kva: float,
    primary_v: float,
    secondary_v: float,
    phase: int = 3,
    impedance_pct: float = 5.75,
    max_utilization_pct: float = 80.0,
) -> dict:
    """Verifies transformer kVA capacity, primary/secondary FLA, and bolted fault current."""
    if load_kva < 0 or transformer_kva <= 0:
        raise ValueError("load_kva must be >= 0 and transformer_kva > 0")
    if primary_v <= 0 or secondary_v <= 0:
        raise ValueError("primary_v and secondary_v must be positive")
    if phase not in (1, 3):
        raise ValueError(f"phase must be 1 or 3, got {phase}")
    if impedance_pct <= 0:
        raise ValueError(f"impedance_pct must be positive, got {impedance_pct}")

    divisor = 1.0 if phase == 1 else math.sqrt(3.0)
    primary_fla_a = (transformer_kva * 1000.0) / (divisor * primary_v)
    secondary_fla_a = (transformer_kva * 1000.0) / (divisor * secondary_v)
    bolted_sc_ka = (secondary_fla_a / (impedance_pct / 100.0)) / 1000.0
    utilization_pct = 100.0 * load_kva / transformer_kva

    errors: list[str] = []
    if utilization_pct > 100.0:
        errors.append(f"Transformer overloaded: {utilization_pct:.1f}% > 100%")
    elif utilization_pct > max_utilization_pct:
        errors.append(
            f"Transformer utilization {utilization_pct:.1f}% exceeds target {max_utilization_pct:.1f}%"
        )

    return {
        "passed": len(errors) == 0,
        "utilization_pct": round(utilization_pct, 3),
        "max_utilization_pct": max_utilization_pct,
        "primary_fla_a": round(primary_fla_a, 2),
        "secondary_fla_a": round(secondary_fla_a, 2),
        "bolted_secondary_sc_ka": round(bolted_sc_ka, 3),
        "code_ref": "NEC 450.3 / IEEE C57",
        "errors": errors,
    }


def check_short_circuit_coordination(
    available_fault_ka: float,
    device_aic_ka: float,
    upstream_pickup_a: float | None = None,
    downstream_pickup_a: float | None = None,
    upstream_delay_s: float | None = None,
    downstream_delay_s: float | None = None,
    min_time_margin_s: float = 0.15,
) -> dict:
    """Checks NEC 110.9 interrupting rating (AIC) and OCPD selective coordination margin."""
    if available_fault_ka < 0 or device_aic_ka <= 0:
        raise ValueError("available_fault_ka must be >= 0 and device_aic_ka > 0")

    errors: list[str] = []
    if available_fault_ka > device_aic_ka:
        errors.append(
            f"Insufficient interrupting rating (NEC 110.9): fault {available_fault_ka:.2f} kA > AIC {device_aic_ka:.2f} kA"
        )

    if upstream_pickup_a is not None and downstream_pickup_a is not None:
        if upstream_pickup_a <= downstream_pickup_a:
            errors.append(
                f"Pickup coordination overlap: upstream {upstream_pickup_a:.1f} A <= downstream {downstream_pickup_a:.1f} A"
            )

    if upstream_delay_s is not None and downstream_delay_s is not None:
        margin = upstream_delay_s - downstream_delay_s
        if margin < min_time_margin_s:
            errors.append(
                f"Time-current coordination margin {margin:.3f} s < required {min_time_margin_s:.3f} s"
            )

    return {
        "passed": len(errors) == 0,
        "available_fault_ka": available_fault_ka,
        "device_aic_ka": device_aic_ka,
        "aic_margin_ka": round(device_aic_ka - available_fault_ka, 3),
        "code_ref": "NEC 110.9 / NEC 240.12",
        "errors": errors,
    }
