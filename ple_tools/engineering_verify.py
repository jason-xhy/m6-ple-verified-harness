"""Deterministic engineering verification helpers and unified CLI.

Designed to run with zero third-party dependencies inside both the serve
harness and task containers to prevent dropped unit conversions, missed
deliverable files, code-clause/sizing errors, and 3D MEP/structural clashes.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass

from ple_tools import deliverable_audit, electrical, mechanical, structural, units
from ple_tools.deliverable_audit import (
    audit_deliverables,
    audit_manifest,
    check_citation_and_crossref_integrity,
    classify_task_failure,
    extract_deliverable_targets,
    validate_file_integrity,
)
from ple_tools.units import (
    _UNIT_FACTORS,
    Quantity,
    check_unit_consistency,
    convert_unit,
    get_dimension_vector,
    get_unit_dimension,
    is_compatible,
    normalize_unit,
    parse_quantity,
)

__all__ = [
    "AABB",
    "Quantity",
    "_UNIT_FACTORS",
    "audit_deliverables",
    "audit_manifest",
    "build_prompt_preamble",
    "check_aabb_clearances",
    "check_citation_and_crossref_integrity",
    "check_unit_consistency",
    "classify_task_failure",
    "convert_unit",
    "deliverable_audit",
    "electrical",
    "extract_deliverable_targets",
    "get_dimension_vector",
    "get_unit_dimension",
    "is_compatible",
    "mechanical",
    "normalize_unit",
    "parse_quantity",
    "structural",
    "units",
    "validate_file_integrity",
]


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


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ple_tools.engineering_verify",
        description="Unified multi-discipline engineering verification CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_manifest = sub.add_parser("audit-manifest", help="Audit artifacts/manifest.json and task deliverables")
    p_manifest.add_argument("manifest", help="Path to manifest.json")
    p_manifest.add_argument("--artifacts-root", default=None, help="Optional artifacts root directory")
    p_manifest.add_argument("--json", action="store_true", help="Emit full JSON report")

    p_deliv = sub.add_parser("audit-deliverables", help="Audit deliverable files in a workdir")
    p_deliv.add_argument("workdir", help="Working directory")
    p_deliv.add_argument("paths", nargs="+", help="Relative or absolute deliverable paths")

    p_conv = sub.add_parser("convert", help="Convert engineering unit value")
    p_conv.add_argument("value", type=float, help="Numeric value")
    p_conv.add_argument("from_unit", help="Source unit")
    p_conv.add_argument("to_unit", help="Target unit")

    p_vd = sub.add_parser("check-vd", help="Check NEC electrical voltage drop")
    p_vd.add_argument("--current", type=float, required=True)
    p_vd.add_argument("--voltage", type=float, required=True)
    p_vd.add_argument("--length", type=float, required=True)
    p_vd.add_argument("--resistance", type=float, required=True)
    p_vd.add_argument("--phase", type=int, default=1, choices=[1, 3])
    p_vd.add_argument("--max-pct", type=float, default=3.0)

    p_heat = sub.add_parser("check-heat-ip", help="Check Q = 500 * GPM * dT heat balance")
    p_heat.add_argument("--gpm", type=float, required=True)
    p_heat.add_argument("--dt-f", type=float, required=True)
    p_heat.add_argument("--expected-tons", type=float, default=None)

    p_load = sub.add_parser("check-load-combos", help="Evaluate ASCE-7 LRFD load combinations")
    p_load.add_argument("--dead", type=float, default=0.0)
    p_load.add_argument("--live", type=float, default=0.0)
    p_load.add_argument("--wind", type=float, default=0.0)
    p_load.add_argument("--seismic", type=float, default=0.0)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "audit-manifest":
        res = audit_manifest(args.manifest, args.artifacts_root)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"Manifest Audit: passed={res['passed']} tasks={res['task_count']} "
                f"mean_reward={res['mean_reward']:.4f}"
            )
            print(f"Taxonomy: {json.dumps(res['taxonomy_counts'])}")
            failed_files = [
                tid for tid, info in res["tasks"].items() if not info["files_valid"]
            ]
            if failed_files:
                print(f"Files failed validation: {failed_files}")
        return 0 if res["passed"] else 1

    if args.command == "audit-deliverables":
        res = audit_deliverables(args.workdir, args.paths)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    if args.command == "convert":
        out = convert_unit(args.value, args.from_unit, args.to_unit)
        print(f"{out:.6g} {normalize_unit(args.to_unit)}")
        return 0

    if args.command == "check-vd":
        res = electrical.check_voltage_drop(
            current_a=args.current,
            voltage_v=args.voltage,
            length=args.length,
            resistance_ohm_per_unit=args.resistance,
            phase=args.phase,
            max_pct_vd=args.max_pct,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    if args.command == "check-heat-ip":
        res = mechanical.check_heat_rejection_balance_ip(
            flow_gpm=args.gpm,
            delta_t_f=args.dt_f,
            expected_tons=args.expected_tons,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    if args.command == "check-load-combos":
        res = structural.asce7_lrfd_combinations(
            dead=args.dead,
            live=args.live,
            wind=args.wind,
            seismic=args.seismic,
        )
        print(json.dumps(res, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
