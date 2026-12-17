"""Tests for ple_tools.electrical NEC/IEC verification helpers."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from ple_tools.electrical import (
    COPPER_OHM_PER_KFT,
    check_ampacity_and_breaker,
    check_short_circuit_coordination,
    check_transformer_sizing,
    check_voltage_drop,
    next_standard_ocpd,
)


def test_voltage_drop_single_and_three_phase():
    # 1-phase: %VD = 2 * L * I * R / V * 100
    res1 = check_voltage_drop(
        current_a=20.0,
        voltage_v=120.0,
        length=0.05,  # 50 ft = 0.05 kft
        resistance_ohm_per_unit=COPPER_OHM_PER_KFT["12"],
        phase=1,
        max_pct_vd=3.0,
    )
    # 2 * 0.05 * 20 * 1.93 = 3.86 V -> 3.2167% > 3.0%
    assert res1["vd_volts"] == pytest.approx(3.86, rel=1e-4)
    assert res1["passed"] is False

    # 3-phase 480V feeder with 250 kcmil
    res3 = check_voltage_drop(
        current_a=200.0,
        voltage_v=480.0,
        length=0.2,  # 200 ft
        resistance_ohm_per_unit=COPPER_OHM_PER_KFT["250"],
        phase=3,
        max_pct_vd=3.0,
    )
    assert res3["passed"] is True
    assert res3["pct_vd"] < 1.5


def test_ampacity_and_breaker_sizing():
    assert next_standard_ocpd(105.0) == 110
    with pytest.raises(ValueError):
        next_standard_ocpd(7000.0)

    # 80 A continuous -> 100 A required OCPD, #3 AWG Cu 75C = 100 A
    ok = check_ampacity_and_breaker(
        continuous_current_a=80.0,
        conductor_awg="3",
        breaker_rating_a=100.0,
    )
    assert ok["passed"] is True
    assert ok["required_ocpd_a"] == 100.0

    # Undersized breaker fails
    bad_brk = check_ampacity_and_breaker(
        continuous_current_a=80.0,
        conductor_awg="3",
        breaker_rating_a=90.0,
    )
    assert bad_brk["passed"] is False

    # Over-protected conductor fails
    bad_cond = check_ampacity_and_breaker(
        continuous_current_a=40.0,
        conductor_awg="8",  # 50 A
        breaker_rating_a=100.0,
    )
    assert bad_cond["passed"] is False


def test_transformer_and_coordination():
    tx_ok = check_transformer_sizing(
        load_kva=750.0,
        transformer_kva=1000.0,
        primary_v=13800.0,
        secondary_v=480.0,
        phase=3,
        impedance_pct=5.75,
        max_utilization_pct=80.0,
    )
    assert tx_ok["passed"] is True
    assert tx_ok["utilization_pct"] == pytest.approx(75.0)
    assert tx_ok["bolted_secondary_sc_ka"] > 20.0

    tx_over = check_transformer_sizing(900.0, 1000.0, 13800.0, 480.0, max_utilization_pct=80.0)
    assert tx_over["passed"] is False

    coord_ok = check_short_circuit_coordination(
        available_fault_ka=28.0,
        device_aic_ka=35.0,
        upstream_pickup_a=400.0,
        downstream_pickup_a=200.0,
        upstream_delay_s=0.35,
        downstream_delay_s=0.10,
    )
    assert coord_ok["passed"] is True

    coord_bad = check_short_circuit_coordination(
        available_fault_ka=42.0,
        device_aic_ka=35.0,
        upstream_pickup_a=200.0,
        downstream_pickup_a=200.0,
        upstream_delay_s=0.15,
        downstream_delay_s=0.10,
    )
    assert coord_bad["passed"] is False
    assert len(coord_bad["errors"]) == 3
