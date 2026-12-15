"""Unit tests for ple_tools.engineering_verify and harness configuration."""
from __future__ import annotations

import asyncio
import json
import pathlib
import sys
import zipfile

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


def test_archive_deliverables_extraction_and_validation(tmp_path: pathlib.Path):
    instr = "Produce bundle/out.zip, docs/spec.docx, and calc/sheet.xlsx."
    targets = extract_deliverable_targets(instr)
    assert targets == ["bundle/out.zip", "docs/spec.docx", "calc/sheet.xlsx"]

    (tmp_path / "bundle").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "calc").mkdir()

    with zipfile.ZipFile(tmp_path / "bundle/out.zip", "w") as zf:
        zf.writestr("ok.txt", "hello")
    with zipfile.ZipFile(tmp_path / "docs/spec.docx", "w") as zf:
        zf.writestr("word/document.xml", "<w:document/>")
    with zipfile.ZipFile(tmp_path / "calc/sheet.xlsx", "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("xl/workbook.xml", "<workbook/>")

    assert audit_deliverables(tmp_path, targets)["passed"] is True

    # Invalid/corrupt archives must fail
    (tmp_path / "bundle/out.zip").write_bytes(b"not a zip")
    with zipfile.ZipFile(tmp_path / "docs/spec.docx", "w") as zf:
        zf.writestr("other.xml", "<x/>")
    with zipfile.ZipFile(tmp_path / "calc/sheet.xlsx", "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")

    res_bad = audit_deliverables(tmp_path, targets)
    assert res_bad["passed"] is False
    assert len(res_bad["invalid"]) == 3


def test_solve_fresh_context_verifier_pass_threshold_and_fallback(monkeypatch: pytest.MonkeyPatch):
    import harness
    import taskbridge

    class _FakeRelay:
        def __init__(self, session):
            self.session = session

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def env(self):
            return {}

    class _FakeCancelled:
        def is_set(self):
            return False

    class _FakeSession:
        def __init__(self, remaining):
            self.instruction = "Deliver reports/out.json"
            self.workdir = "/tmp"
            self.final_message = ""
            self.cancelled = _FakeCancelled()
            self._remaining = remaining

        def time_left(self):
            return self._remaining

        async def usage(self, *args, **kwargs):
            return None

        async def log(self, *args, **kwargs):
            return None

    monkeypatch.setattr(taskbridge, "Relay", _FakeRelay)
    monkeypatch.setattr(harness, "configure", lambda *args: ("anthropic", "claude-opus-5-5"))

    # Case 1: >= 210s remaining -> runs primary + verifier pass
    calls = []

    async def _run_both(argv, session, **kwargs):
        calls.append(kwargs["log_prefix"])
        on_line = kwargs["on_line"]
        if kwargs["log_prefix"] == "pi: ":
            await on_line(json.dumps({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "draft"}]}}))
        else:
            await on_line(json.dumps({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "verified"}]}}))
        return type("Done", (), {"code": 0, "stderr": ""})()

    monkeypatch.setattr(taskbridge, "run_process", _run_both)
    s1 = _FakeSession(300.0)
    assert asyncio.run(harness.solve(s1)) == "verified"
    assert calls == ["pi: ", "pi-verify: "]

    # Case 2: < 210s remaining -> skips verifier pass
    calls.clear()
    s2 = _FakeSession(120.0)
    assert asyncio.run(harness.solve(s2)) == "draft"
    assert calls == ["pi: "]

    # Case 3: verifier produces no reply -> preserves primary_final
    calls.clear()

    async def _run_empty_verify(argv, session, **kwargs):
        calls.append(kwargs["log_prefix"])
        if kwargs["log_prefix"] == "pi: ":
            await kwargs["on_line"](json.dumps({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "draft"}]}}))
        return type("Done", (), {"code": 0, "stderr": ""})()

    monkeypatch.setattr(taskbridge, "run_process", _run_empty_verify)
    s3 = _FakeSession(300.0)
    assert asyncio.run(harness.solve(s3)) == "draft"
    assert calls == ["pi: ", "pi-verify: "]
