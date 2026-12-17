"""Tests for ple_tools.mechanical ASHRAE / hydronic verification helpers."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from ple_tools.mechanical import (
    check_flush_plan,
    check_heat_rejection_balance_ip,
    check_heat_rejection_balance_si,
    check_hydronic_pipe_velocity,
    check_psychrometrics,
)


def test_hydronic_pipe_velocity_ip_and_si():
    # 4-inch schedule 40 ID ~ 4.026 in, 200 GPM -> ~5.04 ft/s
    res_ip = check_hydronic_pipe_velocity(flow_gpm=200.0, inner_diameter_in=4.026)
    assert res_ip["passed"] is True
    assert res_ip["velocity_fps"] == pytest.approx(5.04, rel=1e-2)
    assert res_ip["turbulent"] is True

    res_si = check_hydronic_pipe_velocity(flow_lps=12.6, inner_diameter_mm=102.3)
    assert res_si["passed"] is True

    too_fast = check_hydronic_pipe_velocity(flow_gpm=500.0, inner_diameter_in=4.026, max_velocity_fps=8.0)
    assert too_fast["passed"] is False


def test_heat_rejection_balance_ip_and_si():
    # Q = 500 * 240 GPM * 10 F = 1,200,000 BTU/h = 100 TR
    ip_ok = check_heat_rejection_balance_ip(flow_gpm=240.0, delta_t_f=10.0, expected_tons=100.0)
    assert ip_ok["passed"] is True
    assert ip_ok["q_btuh"] == pytest.approx(1_200_000.0)
    assert ip_ok["q_tons"] == pytest.approx(100.0)

    ip_bad = check_heat_rejection_balance_ip(flow_gpm=240.0, delta_t_f=10.0, expected_tons=120.0)
    assert ip_bad["passed"] is False

    # Q = 10 kg/s * 4.184 * 5 C = 209.2 kW
    si_ok = check_heat_rejection_balance_si(mass_flow_kg_s=10.0, delta_t_c=5.0, expected_kw=209.2)
    assert si_ok["passed"] is True


def test_flush_plan_and_psychrometrics():
    flush_ok = check_flush_plan(
        pipe_length_ft=1000.0,
        inner_diameter_in=6.065,
        flush_flow_gpm=450.0,
        target_turnovers=3.0,
        min_flush_velocity_fps=3.0,
        available_duration_min=30.0,
    )
    assert flush_ok["passed"] is True
    assert flush_ok["flush_velocity_fps"] >= 3.0
    assert flush_ok["total_flush_min"] < 30.0

    flush_slow = check_flush_plan(
        pipe_length_ft=1000.0,
        inner_diameter_in=6.065,
        flush_flow_gpm=100.0,
        target_turnovers=3.0,
        min_flush_velocity_fps=3.0,
        available_duration_min=30.0,
    )
    assert flush_slow["passed"] is False
    assert len(flush_slow["errors"]) == 2

    psy_ok = check_psychrometrics(dry_bulb_c=22.0, relative_humidity_pct=45.0, check_ashrae_tc99=True)
    assert psy_ok["passed"] is True
    assert 9.0 < psy_ok["dew_point_c"] < 10.5

    psy_bad = check_psychrometrics(dry_bulb_c=32.0, relative_humidity_pct=70.0, check_ashrae_tc99=True)
    assert psy_bad["passed"] is False
    assert len(psy_bad["errors"]) == 3
