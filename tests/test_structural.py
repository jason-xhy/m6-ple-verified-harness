"""Tests for ple_tools.structural ASCE-7 / AISC verification helpers."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from ple_tools.structural import (
    asce7_lrfd_combinations,
    check_diaphragm_shear,
    check_roof_deck_capacity,
    check_safety_factor,
)


def test_asce7_lrfd_load_combinations():
    res = asce7_lrfd_combinations(dead=20.0, live=50.0, wind=35.0, seismic=25.0)
    combos = res["combinations"]
    assert combos["1.2D + 1.6L + 0.5(Lr|S|R)"] == pytest.approx(104.0)
    assert combos["1.2D + 1.0W + L + 0.5(Lr|S|R)"] == pytest.approx(109.0)
    assert combos["1.2D + 1.0E + 0.5L + 0.2S"] == pytest.approx(74.0)
    assert res["governing_combo"] == "1.2D + 1.0W + L + 0.5(Lr|S|R)"
    assert res["governing_demand"] == pytest.approx(109.0)
    assert combos["0.9D - 1.0W (uplift)"] == pytest.approx(-17.0)


def test_diaphragm_shear_and_aspect_ratio():
    ok = check_diaphragm_shear(
        total_shear=40000.0,
        diaphragm_depth=100.0,
        diaphragm_span=250.0,
        unit_capacity=500.0,
    )
    assert ok["passed"] is True
    assert ok["unit_demand"] == pytest.approx(400.0)
    assert ok["dcr"] == pytest.approx(0.8)
    assert ok["aspect_ratio"] == pytest.approx(2.5)

    bad = check_diaphragm_shear(
        total_shear=60000.0,
        diaphragm_depth=100.0,
        diaphragm_span=450.0,
        unit_capacity=500.0,
    )
    assert bad["passed"] is False
    assert len(bad["errors"]) == 2


def test_roof_deck_and_safety_factor():
    deck_ok = check_roof_deck_capacity(
        dead_psf=15.0,
        live_or_snow_psf=30.0,
        wind_uplift_psf=45.0,
        allowable_gravity_psf=60.0,
        allowable_uplift_psf=40.0,
        span_ft=6.0,
        max_span_ft=8.0,
    )
    assert deck_ok["passed"] is True
    assert deck_ok["net_uplift_psf"] == pytest.approx(36.0)

    deck_bad = check_roof_deck_capacity(
        dead_psf=15.0,
        live_or_snow_psf=55.0,
        wind_uplift_psf=60.0,
        allowable_gravity_psf=60.0,
        allowable_uplift_psf=40.0,
    )
    assert deck_bad["passed"] is False
    assert len(deck_bad["errors"]) == 2

    sf_ok = check_safety_factor(demand=100.0, capacity=200.0, min_safety_factor=1.5)
    assert sf_ok["passed"] is True
    assert sf_ok["safety_factor"] == pytest.approx(2.0)

    sf_bad = check_safety_factor(demand=150.0, capacity=200.0, min_safety_factor=1.5)
    assert sf_bad["passed"] is False
