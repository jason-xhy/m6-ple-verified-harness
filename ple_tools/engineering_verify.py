"""Deterministic engineering verification helpers (units, deliverables, 3D clearances).

Designed to run with zero third-party dependencies inside both the serve
harness and task containers to prevent dropped unit conversions, missed
deliverable files, and 3D MEP/structural clashes.
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import zipfile
from dataclasses import dataclass
from typing import Iterable

# Canonical base units per physical dimension:
# length -> m, area -> m2, volume -> m3, force -> N, pressure -> Pa,
# power -> W, flow -> m3/s, energy -> J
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
    # Force (base: N)
    "N": ("force", 1.0),
    "kN": ("force", 1e3),
    "MN": ("force", 1e6),
    "lbf": ("force", 4.4482216152605),
    "kip": ("force", 4448.2216152605),
    # Pressure / Stress (base: Pa)
    "Pa": ("pressure", 1.0),
    "kPa": ("pressure", 1e3),
    "MPa": ("pressure", 1e6),
    "GPa": ("pressure", 1e9),
    "bar": ("pressure", 1e5),
    "psi": ("pressure", 6894.757293168),
    "ksi": ("pressure", 6894757.293168),
    "psf": ("pressure", 47.88025898033584),
    "inH2O": ("pressure", 249.08891),
    # Power (base: W)
    "W": ("power", 1.0),
    "kW": ("power", 1e3),
    "MW": ("power", 1e6),
    "BTU/h": ("power", 0.2930710701722222),
    "TR": ("power", 3516.852842066667),
    "hp": ("power", 745.6998715822702),
    # Volumetric flow (base: m3/s)
    "m3/s": ("flow", 1.0),
    "m3/h": ("flow", 1.0 / 3600.0),
    "L/s": ("flow", 1e-3),
    "L/min": ("flow", 1e-3 / 60.0),
    "cfm": ("flow", 0.0004719474432),
    "gpm": ("flow", 0.0000630901964),
    # Energy (base: J)
    "J": ("energy", 1.0),
    "kJ": ("energy", 1e3),
    "MJ": ("energy", 1e6),
    "kWh": ("energy", 3.6e6),
    "BTU": ("energy", 1055.05585262),
}


def convert_unit(value: float, from_unit: str, to_unit: str) -> float:
    """Converts a scalar value between compatible engineering units.

    Supports SI and Imperial length, area, volume, force, pressure/stress,
    power/HVAC cooling, volumetric flow, and energy units, plus C/F/K.
    """
    if from_unit == to_unit:
        return float(value)
    temp_units = {"C", "F", "K"}
    if from_unit in temp_units or to_unit in temp_units:
        if from_unit not in temp_units or to_unit not in temp_units:
            raise ValueError(f"Incompatible units: {from_unit!r} -> {to_unit!r}")
        c = float(value)
        if from_unit == "F":
            c = (c - 32.0) * 5.0 / 9.0
        elif from_unit == "K":
            c = c - 273.15
        if to_unit == "C":
            return c
        if to_unit == "F":
            return c * 9.0 / 5.0 + 32.0
        return c + 273.15

    if from_unit not in _UNIT_FACTORS:
        raise ValueError(f"Unknown source unit: {from_unit!r}")
    if to_unit not in _UNIT_FACTORS:
        raise ValueError(f"Unknown target unit: {to_unit!r}")
    dim_from, fac_from = _UNIT_FACTORS[from_unit]
    dim_to, fac_to = _UNIT_FACTORS[to_unit]
    if dim_from != dim_to:
        raise ValueError(
            f"Dimension mismatch: {from_unit!r} ({dim_from}) -> {to_unit!r} ({dim_to})"
        )
    return float(value) * fac_from / fac_to


_DELIVERABLE_EXTS = (
    "md", "txt", "json", "csv", "xlsx", "docx", "zip", "pdf", "ifc", "dxf", "py", "yaml", "yml"
)
_PATH_RE = re.compile(
    rf"(?<![A-Za-z0-9_])([A-Za-z0-9_./-]+\.(?:{'|'.join(_DELIVERABLE_EXTS)}))\b"
)


def extract_deliverable_targets(instruction: str) -> list[str]:
    """Extracts likely file deliverable paths referenced in a task instruction."""
    seen: set[str] = set()
    targets: list[str] = []
    for match in _PATH_RE.finditer(instruction or ""):
        cand = match.group(1).lstrip("./")
        if cand not in seen:
            seen.add(cand)
            targets.append(cand)
    return targets


def audit_deliverables(workdir: str | pathlib.Path, required_paths: Iterable[str]) -> dict:
    """Verifies that required deliverable files exist, are non-empty, and parse cleanly."""
    root = pathlib.Path(workdir)
    missing: list[str] = []
    empty: list[str] = []
    invalid: list[str] = []
    ok: list[str] = []

    for rel in required_paths:
        p = root / rel if not pathlib.Path(rel).is_absolute() else pathlib.Path(rel)
        if not p.exists() or not p.is_file():
            missing.append(str(rel))
            continue
        if p.stat().st_size == 0:
            empty.append(str(rel))
            continue
        ext = p.suffix.lower()
        try:
            if ext == ".json":
                json.loads(p.read_text(encoding="utf-8"))
            elif ext == ".csv":
                with p.open(encoding="utf-8", newline="") as fh:
                    rows = list(csv.reader(fh))
                if not rows:
                    empty.append(str(rel))
                    continue
            elif ext == ".ifc":
                head = p.read_text(encoding="utf-8", errors="ignore")[:512]
                if "ISO-10303-21;" not in head:
                    invalid.append(f"{rel}: missing ISO-10303-21 header")
                    continue
            elif ext in (".xlsx", ".docx", ".zip"):
                if not zipfile.is_zipfile(p):
                    invalid.append(f"{rel}: invalid zip/OOXML archive")
                    continue
                with zipfile.ZipFile(p, "r") as zf:
                    names = zf.namelist()
                    if not names:
                        invalid.append(f"{rel}: empty zip archive")
                        continue
                    bad_member = zf.testzip()
                    if bad_member is not None:
                        invalid.append(f"{rel}: corrupt zip member {bad_member}")
                        continue
                    if ext == ".docx":
                        if "word/document.xml" not in names or zf.getinfo("word/document.xml").file_size == 0:
                            invalid.append(f"{rel}: missing or empty word/document.xml")
                            continue
                    elif ext == ".xlsx":
                        if "[Content_Types].xml" not in names or not any(n.startswith("xl/") for n in names):
                            invalid.append(f"{rel}: missing OOXML workbook structure")
                            continue
        except Exception as exc:
            invalid.append(f"{rel}: {exc}")
            continue
        ok.append(str(rel))

    return {
        "passed": not (missing or empty or invalid),
        "ok": ok,
        "missing": missing,
        "empty": empty,
        "invalid": invalid,
    }


@dataclass(frozen=True)
class AABB:
    """Axis-aligned 3D bounding box for structural/MEP clash & clearance checks."""

    element_id: str
    discipline: str
    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float


def check_aabb_clearances(boxes: list[AABB], min_clearance: float = 0.0) -> list[dict]:
    """Finds pairs of 3D elements that clash or violate `min_clearance`."""
    violations: list[dict] = []
    for i in range(len(boxes)):
        a = boxes[i]
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            dx = max(0.0, max(a.min_x - b.max_x, b.min_x - a.max_x))
            dy = max(0.0, max(a.min_y - b.max_y, b.min_y - a.max_y))
            dz = max(0.0, max(a.min_z - b.max_z, b.min_z - a.max_z))
            dist = (dx * dx + dy * dy + dz * dz) ** 0.5
            if dist < min_clearance or (dx == 0.0 and dy == 0.0 and dz == 0.0):
                violations.append({
                    "a": a.element_id,
                    "b": b.element_id,
                    "distance": round(dist, 6),
                    "clash": dx == 0.0 and dy == 0.0 and dz == 0.0,
                })
    return violations


def build_prompt_preamble(instruction: str, workdir: str) -> str:
    """Builds a compact engineering verification checklist prepended to task stdin."""
    targets = extract_deliverable_targets(instruction)
    lines = [
        "[ENGINEERING HARNESS PROTOCOL]",
        f"Working Directory: {workdir}",
        "1. Inventory all files in workdir (drawings/CAD/IFC/DXF, specs/PDF/MD, tables/CSV/XLSX) before solving.",
        "2. Verify every unit conversion explicitly with Python (SI <-> Imperial) and cite exact code clauses/tables from the project files.",
        "3. Never leave deliverables solely in your final text reply — write every requested artifact file to disk and verify non-empty, parseable output.",
    ]
    if targets:
        lines.append(f"4. Candidate file paths detected in prompt: {', '.join(targets[:12])}")
    return "\n".join(lines) + "\n\n"
