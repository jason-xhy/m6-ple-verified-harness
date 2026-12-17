"""Tests for ple_tools.deliverable_audit and regression tests on artifacts/manifest.json."""
from __future__ import annotations

import pathlib
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ple_tools.deliverable_audit import (
    audit_deliverables,
    audit_manifest,
    check_citation_and_crossref_integrity,
    classify_task_failure,
)


def test_docx_xlsx_pdf_zip_validation(tmp_path: pathlib.Path):
    # Valid DOCX
    docx = tmp_path / "memo.docx"
    with zipfile.ZipFile(docx, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>',
        )

    # Valid XLSX
    xlsx = tmp_path / "calc.xlsx"
    with zipfile.ZipFile(xlsx, "w") as zf:
        zf.writestr("xl/workbook.xml", "<workbook/>")

    # Valid PDF
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")

    # Valid ZIP
    bundle = tmp_path / "submission.zip"
    with zipfile.ZipFile(bundle, "w") as zf:
        zf.writestr("readme.txt", "ok")

    res = audit_deliverables(tmp_path, ["memo.docx", "calc.xlsx", "report.pdf", "submission.zip"])
    assert res["passed"] is True
    assert len(res["ok"]) == 4

    # Corrupt PDF header
    pdf.write_bytes(b"NOT_A_PDF")
    res_bad = audit_deliverables(tmp_path, ["report.pdf"])
    assert res_bad["passed"] is False
    assert len(res_bad["invalid"]) == 1


def test_citation_and_crossref_integrity():
    ok = check_citation_and_crossref_integrity(
        "See out/sizing.json per NEC 210.19(A) and ASCE 7-22.",
        known_files=["out/sizing.json"],
        required_patterns=[r"NEC\s+210\.19", r"ASCE\s+7"],
    )
    assert ok["passed"] is True

    bad = check_citation_and_crossref_integrity(
        "TODO: attach missing/file.pdf",
        known_files=["out/sizing.json"],
        required_patterns=[r"NEC\s+210\.19"],
    )
    assert bad["passed"] is False
    assert len(bad["errors"]) == 3


def test_failure_taxonomy_classifier():
    assert classify_task_failure({"ended": "ok", "reward": 1.0, "files": {"a": "1"}}) == "PASS"
    assert classify_task_failure({"ended": "ok", "reward": 0.0, "files": {}}) == "ZERO_DELIVERABLES"
    assert classify_task_failure({"ended": "ok", "reward": 0.0, "files": {"a": "1"}}) == "LOW_SCORE_OR_SCHEMA_MISMATCH"
    assert classify_task_failure({"ended": "ok", "reward": 0.5, "files": {"a": "1"}}) == "PARTIAL_SPEC_OR_CALC_GAP"
    assert classify_task_failure({"ended": "timeout", "reward": 0.0, "files": {}}) == "EXECUTION_OR_TIMEOUT_ERROR"


def test_manifest_regression_audit():
    manifest_path = ROOT / "artifacts" / "manifest.json"
    report = audit_manifest(manifest_path)
    assert report["passed"] is True
    assert report["task_count"] == 29
    assert report["taxonomy_counts"]["PASS"] == 7
    assert report["taxonomy_counts"]["ZERO_DELIVERABLES"] == 2
    assert report["tasks"]["data-center-site-model"]["files_valid"] is True
    assert report["tasks"]["lv-cable-sizing"]["files_valid"] is True
