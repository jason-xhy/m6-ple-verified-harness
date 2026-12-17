"""Dimensional analysis and unit-consistency verification (SI / Imperial).

Supports mechanical, structural, and electrical engineering units with zero
third-party dependencies. Preserves backward compatibility with
`engineering_verify.convert_unit` while adding Quantity arithmetic, string
parsing, dimensional vectors, and batch unit-consistency checks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

# Canonical base units per physical dimension:
# length -> m, area -> m2, volume -> m3, force -> N, line_load -> N/m,
# pressure -> Pa, power -> W, apparent_power -> VA, flow -> m3/s,
# energy -> J, velocity -> m/s, voltage -> V, current -> A,
# resistance -> Ohm, mass -> kg, frequency -> Hz, temperature -> C/F/K.
_UNIT_FACTORS: dict[str, tuple[str, float]] = {
    # Length (base: m)
    "m": ("length", 1.0),
    "mm": ("length", 1e-3),
    "cm": ("length", 1e-2),
    "km": ("length", 1e3),
    "in": ("length", 0.0254),
    "ft": ("length", 0.3048),
    "yd": ("length", 0.9144),
    # Area (base: m2)
    "m2": ("area", 1.0),
    "cm2": ("area", 1e-4),
    "mm2": ("area", 1e-6),
    "ft2": ("area", 0.09290304),
    "in2": ("area", 0.00064516),
    # Volume (base: m3)
    "m3": ("volume", 1.0),
    "L": ("volume", 1e-3),
    "ft3": ("volume", 0.028316846592),
    "gal": ("volume", 0.003785411784),
    # Mass (base: kg)
    "kg": ("mass", 1.0),
    "g": ("mass", 1e-3),
    "lbm": ("mass", 0.45359237),
    "lb": ("mass", 0.45359237),
    "tonne": ("mass", 1e3),
    # Force (base: N)
    "N": ("force", 1.0),
    "kN": ("force", 1e3),
    "MN": ("force", 1e6),
    "lbf": ("force", 4.4482216152605),
    "kip": ("force", 4448.2216152605),
    # Line load (base: N/m)
    "N/m": ("line_load", 1.0),
    "kN/m": ("line_load", 1e3),
    "plf": ("line_load", 4.4482216152605 / 0.3048),
    "klf": ("line_load", 4448.2216152605 / 0.3048),
    # Pressure / Stress (base: Pa)
    "Pa": ("pressure", 1.0),
    "kPa": ("pressure", 1e3),
    "MPa": ("pressure", 1e6),
    "GPa": ("pressure", 1e9),
    "bar": ("pressure", 1e5),
    "psi": ("pressure", 6894.757293168),
    "ksi": ("pressure", 6894757.293168),
    "psf": ("pressure", 47.88025898033584),
    "ksf": ("pressure", 47880.25898033584),
    "inH2O": ("pressure", 249.08891),
    # Power / Thermal rate (base: W)
    "W": ("power", 1.0),
    "kW": ("power", 1e3),
    "MW": ("power", 1e6),
    "BTU/h": ("power", 0.2930710701722222),
    "TR": ("power", 3516.852842066667),
    "ton": ("power", 3516.852842066667),
    "hp": ("power", 745.6998715822702),
    # Apparent electrical power (base: VA)
    "VA": ("apparent_power", 1.0),
    "kVA": ("apparent_power", 1e3),
    "MVA": ("apparent_power", 1e6),
    # Volumetric flow (base: m3/s)
    "m3/s": ("flow", 1.0),
    "m3/h": ("flow", 1.0 / 3600.0),
    "L/s": ("flow", 1e-3),
    "L/min": ("flow", 1e-3 / 60.0),
    "cfm": ("flow", 0.0004719474432),
    "gpm": ("flow", 0.0000630901964),
    # Velocity (base: m/s)
    "m/s": ("velocity", 1.0),
    "ft/s": ("velocity", 0.3048),
    "fps": ("velocity", 0.3048),
    "fpm": ("velocity", 0.3048 / 60.0),
    # Energy (base: J)
    "J": ("energy", 1.0),
    "kJ": ("energy", 1e3),
    "MJ": ("energy", 1e6),
    "kWh": ("energy", 3.6e6),
    "BTU": ("energy", 1055.05585262),
    # Electrical potential (base: V)
    "mV": ("voltage", 1e-3),
    "V": ("voltage", 1.0),
    "kV": ("voltage", 1e3),
    # Electrical current (base: A)
    "mA": ("current", 1e-3),
    "A": ("current", 1.0),
    "kA": ("current", 1e3),
    # Electrical resistance / impedance (base: Ohm)
    "mOhm": ("resistance", 1e-3),
    "Ohm": ("resistance", 1.0),
    "kOhm": ("resistance", 1e3),
    # Frequency (base: Hz)
    "Hz": ("frequency", 1.0),
    "kHz": ("frequency", 1e3),
}

# Case/symbol aliases mapped to canonical unit keys
_UNIT_ALIASES: dict[str, str] = {
    "CFM": "cfm",
    "GPM": "gpm",
    "BTU/hr": "BTU/h",
    "btu/h": "BTU/h",
    "btu/hr": "BTU/h",
    "tons": "ton",
    "TON": "ton",
    "ohm": "Ohm",
    "OHM": "Ohm",
    "ohms": "Ohm",
    "Ω": "Ohm",
    "kΩ": "kOhm",
    "mΩ": "mOhm",
    "sqft": "ft2",
    "sq.ft": "ft2",
    "sqm": "m2",
    "degC": "C",
    "°C": "C",
    "degF": "F",
    "°F": "F",
    "kva": "kVA",
    "kw": "kW",
    "kpa": "kPa",
    "mpa": "MPa",
}

_TEMP_UNITS = {"C", "F", "K"}

# SI base exponent vectors (M, L, T, I, Theta) for dimensional-consistency checks
_DIMENSION_VECTORS: dict[str, tuple[int, int, int, int, int]] = {
    "length": (0, 1, 0, 0, 0),
    "area": (0, 2, 0, 0, 0),
    "volume": (0, 3, 0, 0, 0),
    "mass": (1, 0, 0, 0, 0),
    "force": (1, 1, -2, 0, 0),
    "line_load": (1, 0, -2, 0, 0),
    "pressure": (1, -1, -2, 0, 0),
    "power": (1, 2, -3, 0, 0),
    "apparent_power": (1, 2, -3, 0, 0),
    "flow": (0, 3, -1, 0, 0),
    "velocity": (0, 1, -1, 0, 0),
    "energy": (1, 2, -2, 0, 0),
    "voltage": (1, 2, -3, -1, 0),
    "current": (0, 0, 0, 1, 0),
    "resistance": (1, 2, -3, -2, 0),
    "frequency": (0, 0, -1, 0, 0),
    "temperature": (0, 0, 0, 0, 1),
}

_BASE_UNIT_FOR_DIM: dict[str, str] = {
    "length": "m",
    "area": "m2",
    "volume": "m3",
    "mass": "kg",
    "force": "N",
    "line_load": "N/m",
    "pressure": "Pa",
    "power": "W",
    "apparent_power": "VA",
    "flow": "m3/s",
    "velocity": "m/s",
    "energy": "J",
    "voltage": "V",
    "current": "A",
    "resistance": "Ohm",
    "frequency": "Hz",
    "temperature": "K",
}

_QUANTITY_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-z°Ω][A-Za-z0-9/.\-°Ω]*)\s*$"
)


def normalize_unit(unit: str) -> str:
    """Resolves common unit aliases (e.g., `GPM` -> `gpm`, `Ω` -> `Ohm`)."""
    stripped = unit.strip()
    return _UNIT_ALIASES.get(stripped, stripped)


def get_unit_dimension(unit: str) -> str:
    """Returns the physical dimension name for `unit`, or raises ValueError."""
    norm = normalize_unit(unit)
    if norm in _TEMP_UNITS:
        return "temperature"
    if norm not in _UNIT_FACTORS:
        raise ValueError(f"Unknown unit: {unit!r}")
    return _UNIT_FACTORS[norm][0]


def get_dimension_vector(unit: str) -> tuple[int, int, int, int, int]:
    """Returns the SI base exponent vector `(M, L, T, I, Theta)` for `unit`."""
    dim = get_unit_dimension(unit)
    return _DIMENSION_VECTORS[dim]


def is_compatible(unit_a: str, unit_b: str) -> bool:
    """Returns True if two units belong to the same physical dimension."""
    try:
        return get_unit_dimension(unit_a) == get_unit_dimension(unit_b)
    except ValueError:
        return False


def convert_unit(value: float, from_unit: str, to_unit: str) -> float:
    """Converts a scalar value between compatible engineering units.

    Supports SI and Imperial length, area, volume, mass, force, line load,
    pressure/stress, power/HVAC cooling, apparent power, volumetric flow,
    velocity, energy, voltage, current, resistance, frequency, and C/F/K.
    """
    src = normalize_unit(from_unit)
    dst = normalize_unit(to_unit)
    if src == dst:
        return float(value)

    if src in _TEMP_UNITS or dst in _TEMP_UNITS:
        if src not in _TEMP_UNITS or dst not in _TEMP_UNITS:
            raise ValueError(f"Incompatible units: {from_unit!r} -> {to_unit!r}")
        c = float(value)
        if src == "F":
            c = (c - 32.0) * 5.0 / 9.0
        elif src == "K":
            c = c - 273.15
        if dst == "C":
            return c
        if dst == "F":
            return c * 9.0 / 5.0 + 32.0
        return c + 273.15

    if src not in _UNIT_FACTORS:
        raise ValueError(f"Unknown source unit: {from_unit!r}")
    if dst not in _UNIT_FACTORS:
        raise ValueError(f"Unknown target unit: {to_unit!r}")

    dim_from, fac_from = _UNIT_FACTORS[src]
    dim_to, fac_to = _UNIT_FACTORS[dst]
    if dim_from != dim_to:
        raise ValueError(
            f"Dimension mismatch: {from_unit!r} ({dim_from}) -> {to_unit!r} ({dim_to})"
        )
    return float(value) * fac_from / fac_to


@dataclass(frozen=True)
class Quantity:
    """Immutable physical quantity with value and unit."""

    value: float
    unit: str

    def __post_init__(self) -> None:
        norm = normalize_unit(self.unit)
        # Validate unit on construction
        get_unit_dimension(norm)
        object.__setattr__(self, "unit", norm)
        object.__setattr__(self, "value", float(self.value))

    @property
    def dimension(self) -> str:
        return get_unit_dimension(self.unit)

    def to(self, target_unit: str) -> Quantity:
        converted = convert_unit(self.value, self.unit, target_unit)
        return Quantity(converted, normalize_unit(target_unit))

    def to_si_base(self) -> Quantity:
        base_unit = _BASE_UNIT_FOR_DIM[self.dimension]
        return self.to(base_unit)

    def __add__(self, other: Quantity) -> Quantity:
        if not isinstance(other, Quantity):
            return NotImplemented
        converted = other.to(self.unit)
        return Quantity(self.value + converted.value, self.unit)

    def __sub__(self, other: Quantity) -> Quantity:
        if not isinstance(other, Quantity):
            return NotImplemented
        converted = other.to(self.unit)
        return Quantity(self.value - converted.value, self.unit)

    def __mul__(self, scalar: float | int) -> Quantity:
        if not isinstance(scalar, (int, float)):
            return NotImplemented
        return Quantity(self.value * float(scalar), self.unit)

    def __rmul__(self, scalar: float | int) -> Quantity:
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float | int) -> Quantity:
        if not isinstance(scalar, (int, float)):
            return NotImplemented
        if scalar == 0:
            raise ZeroDivisionError("Cannot divide Quantity by zero")
        return Quantity(self.value / float(scalar), self.unit)


def parse_quantity(text: str) -> Quantity:
    """Parses strings like `'120.5 kW'`, `'480V'`, `'250 GPM'`, `'15.2 psf'`."""
    match = _QUANTITY_RE.match(text or "")
    if not match:
        raise ValueError(f"Could not parse quantity from: {text!r}")
    val = float(match.group(1))
    unit = match.group(2)
    return Quantity(val, unit)


def check_unit_consistency(
    items: Iterable[tuple[float, str]] | dict[str, tuple[float, str]],
    expected_dimension: str | None = None,
) -> dict:
    """Checks that a collection of `(value, unit)` items share a consistent dimension.

    Returns a dictionary with `passed`, `dimension`, `base_unit`,
    `normalized_values` (converted to canonical SI base), and `errors`.
    """
    if isinstance(items, dict):
        entries = list(items.items())
    else:
        entries = [(f"item_{idx}", pair) for idx, pair in enumerate(items)]

    if not entries:
        return {
            "passed": False,
            "dimension": expected_dimension,
            "base_unit": _BASE_UNIT_FOR_DIM.get(expected_dimension or "", None),
            "normalized_values": {},
            "errors": ["No items provided for unit-consistency check"],
        }

    errors: list[str] = []
    dims: list[str] = []
    parsed: list[tuple[str, Quantity]] = []

    for label, (val, unit) in entries:
        try:
            q = Quantity(val, unit)
            parsed.append((label, q))
            dims.append(q.dimension)
        except ValueError as exc:
            errors.append(f"{label}: {exc}")

    target_dim = expected_dimension or (dims[0] if dims else None)
    if expected_dimension and expected_dimension not in _BASE_UNIT_FOR_DIM:
        errors.append(f"Unknown expected_dimension: {expected_dimension!r}")

    normalized: dict[str, float] = {}
    if target_dim and target_dim in _BASE_UNIT_FOR_DIM:
        base_unit = _BASE_UNIT_FOR_DIM[target_dim]
        for label, q in parsed:
            if q.dimension != target_dim:
                errors.append(
                    f"{label}: dimension {q.dimension!r} ({q.unit}) != expected {target_dim!r}"
                )
            else:
                normalized[label] = round(q.to(base_unit).value, 9)
    else:
        base_unit = None

    return {
        "passed": len(errors) == 0,
        "dimension": target_dim,
        "base_unit": base_unit,
        "normalized_values": normalized,
        "errors": errors,
    }
