"""Unit tests for ple_tools.engineering_verify and harness configuration."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import yaml

from ple_tools.engineering_verify import (
    AABB,
    audit_deliverables,
    build_prompt_preamble,
    check_aabb_clearances,
    convert_unit,
    extract_deliverable_targets,
    main as cli_main,
)


def test_unit_conversions_accuracy():
    assert convert_unit(10.0, "ft", "m") == pytest.approx(3.048, rel=1e-6)
    assert convert_unit(1.0, "TR", "kW") == pytest.approx(3.5168528, rel=1e-5)
    assert convert_unit(1000.0, "psi", "MPa") == pytest.approx(6.894757, rel=1e-5)
    assert convert_unit(100.0, "C", "F") == pytest.approx(212.0, rel=1e-6)
    assert convert_unit(0.0, "C", "K") == pytest.approx(273.15, rel=1e-6)


def test_unit_conversion_rejects_dimension_mismatch():
    with pytest.raises(ValueError, match="Dimension mismatch"):
        convert_unit(5.0, "m", "psi")


def test_extract_and_audit_deliverables(tmp_path: pathlib.Path):
    instr = "Write your final design to reports/sizing.json and model/site.ifc."
    targets = extract_deliverable_targets(instr)
    assert targets == ["reports/sizing.json", "model/site.ifc"]

    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/sizing.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    (tmp_path / "model").mkdir()
    (tmp_path / "model/site.ifc").write_text("ISO-10303-21;\nHEADER;\nENDSEC;\n", encoding="utf-8")

    res = audit_deliverables(tmp_path, targets)
    assert res["passed"] is True
    assert res["missing"] == []

    # Empty or invalid should fail
    (tmp_path / "model/site.ifc").write_text("NOT_AN_IFC", encoding="utf-8")
    res_bad = audit_deliverables(tmp_path, targets)
    assert res_bad["passed"] is False
    assert len(res_bad["invalid"]) == 1


def test_aabb_clash_and_clearance():
    beam = AABB("B-1", "structural", 0.0, 0.0, 3.0, 5.0, 0.4, 3.5)
    duct_clash = AABB("D-1", "mep", 2.0, -0.5, 3.1, 2.5, 1.0, 3.4)
    duct_clear = AABB("D-2", "mep", 2.0, -0.5, 2.5, 2.5, 1.0, 2.9)

    v1 = check_aabb_clearances([beam, duct_clash], min_clearance=0.05)
    assert len(v1) == 1 and v1[0]["clash"] is True

    v2 = check_aabb_clearances([beam, duct_clear], min_clearance=0.05)
    assert v2 == []

    v3 = check_aabb_clearances([beam, duct_clear], min_clearance=0.2)
    assert len(v3) == 1 and v3[0]["clash"] is False


def test_prompt_preamble_and_submission_yaml():
    preamble = build_prompt_preamble("Deliver output to out/calc.csv", "/app")
    assert "out/calc.csv" in preamble
    assert "Working Directory: /app" in preamble

    sub = yaml.safe_load((ROOT / "submission.yaml").read_text(encoding="utf-8"))
    assert sub["model_api"].startswith("google-cloud/")
    assert "serve.py" in sub["serve"]


def test_unified_cli_subcommands(capsys):
    rc = cli_main(["convert", "1", "TR", "kW"])
    assert rc == 0
    assert "3.51685 kW" in capsys.readouterr().out

    rc_vd = cli_main([
        "check-vd", "--current", "20", "--voltage", "120",
        "--length", "0.02", "--resistance", "1.93", "--phase", "1",
    ])
    assert rc_vd == 0

    rc_heat = cli_main(["check-heat-ip", "--gpm", "240", "--dt-f", "10", "--expected-tons", "100"])
    assert rc_heat == 0

    rc_load = cli_main(["check-load-combos", "--dead", "20", "--live", "50", "--wind", "35"])
    assert rc_load == 0

    rc_man = cli_main(["audit-manifest", str(ROOT / "artifacts" / "manifest.json")])
    assert rc_man == 0
    assert "tasks=29" in capsys.readouterr().out
