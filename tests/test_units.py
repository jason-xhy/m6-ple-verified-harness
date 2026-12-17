"""Tests for ple_tools.units dimensional analysis and unit consistency."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from ple_tools.units import (
    Quantity,
    check_unit_consistency,
    convert_unit,
    get_dimension_vector,
    get_unit_dimension,
    is_compatible,
    normalize_unit,
    parse_quantity,
)


def test_si_imperial_conversions():
    assert convert_unit(1.0, "ton", "BTU/h") == pytest.approx(12000.0, rel=1e-6)
    assert convert_unit(1.0, "TR", "kW") == pytest.approx(3.5168528, rel=1e-5)
    assert convert_unit(100.0, "psf", "kPa") == pytest.approx(4.7880259, rel=1e-5)
    assert convert_unit(100.0, "GPM", "L/s") == pytest.approx(6.3090196, rel=1e-5)
    assert convert_unit(1000.0, "CFM", "m3/s") == pytest.approx(0.4719474, rel=1e-5)
    assert convert_unit(480.0, "V", "kV") == pytest.approx(0.48, rel=1e-6)
    assert convert_unit(1500.0, "mA", "A") == pytest.approx(1.5, rel=1e-6)
    assert convert_unit(2.5, "kOhm", "Ohm") == pytest.approx(2500.0, rel=1e-6)
    assert convert_unit(500.0, "kVA", "MVA") == pytest.approx(0.5, rel=1e-6)


def test_aliases_and_temperature():
    assert normalize_unit("GPM") == "gpm"
    assert normalize_unit("CFM") == "cfm"
    assert normalize_unit("Ω") == "Ohm"
    assert convert_unit(32.0, "F", "C") == pytest.approx(0.0, abs=1e-9)
    assert convert_unit(273.15, "K", "C") == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError, match="Incompatible units"):
        convert_unit(20.0, "C", "kW")


def test_quantity_arithmetic_and_parsing():
    q1 = parse_quantity("100 GPM")
    q2 = parse_quantity("12.618 L/s")
    total = q1 + q2
    assert total.unit == "gpm"
    assert total.value == pytest.approx(300.0, rel=1e-3)

    q_half = q1 / 2.0
    assert q_half.value == pytest.approx(50.0, rel=1e-6)

    with pytest.raises(ZeroDivisionError):
        _ = q1 / 0
    with pytest.raises(ValueError, match="Could not parse"):
        parse_quantity("invalid-qty")


def test_dimension_vectors_and_consistency():
    assert is_compatible("psf", "kPa") is True
    assert is_compatible("kVA", "kW") is False
    assert get_unit_dimension("Ohm") == "resistance"
    assert get_dimension_vector("V") == (1, 2, -3, -1, 0)

    ok = check_unit_consistency({"d1": (100.0, "psf"), "d2": (4.788, "kPa")}, expected_dimension="pressure")
    assert ok["passed"] is True
    assert ok["base_unit"] == "Pa"

    bad = check_unit_consistency([(10.0, "kW"), (50.0, "kVA")])
    assert bad["passed"] is False
    assert any("apparent_power" in e for e in bad["errors"])

    empty = check_unit_consistency([])
    assert empty["passed"] is False
