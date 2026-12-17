"""Automated submission package auditor and failure-taxonomy classifier.

Validates DOCX, XLSX, PDF, ZIP, IFC, JSON, CSV, and Python deliverables using
pure Python stdlib, checks cross-reference & citation integrity, and audits
`artifacts/manifest.json` dev-set runs.
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Iterable

_DELIVERABLE_EXTS = (
    "md", "txt", "json", "csv", "xlsx", "docx", "pdf", "ifc", "dxf", "zip", "py", "yaml", "yml"
)
_PATH_RE = re.compile(
    rf"(?<![A-Za-z0-9_])([A-Za-z0-9_./-]+\.(?:{'|'.join(_DELIVERABLE_EXTS)}))\b"
)
_PLACEHOLDER_RE = re.compile(
    r"\b(?:TODO|TBD|FIXME|PLACEHOLDER)\b|\[INSERT\b", re.IGNORECASE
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


def validate_file_integrity(path: pathlib.Path) -> tuple[bool, str, dict]:
    """Validates existence, non-emptiness, and format structure for engineering deliverables.

    Returns `(is_valid, error_or_status, metadata)`.
    """
    if not path.exists() or not path.is_file():
        return False, "missing", {}
    size = path.stat().st_size
    if size == 0:
        return False, "empty", {"size_bytes": 0}

    ext = path.suffix.lower()
    meta: dict = {"size_bytes": size, "ext": ext}

    try:
        if ext == ".json":
            json.loads(path.read_text(encoding="utf-8"))
        elif ext == ".csv":
            with path.open(encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            if not rows:
                return False, "empty", meta
            meta["rows"] = len(rows)
        elif ext == ".ifc":
            head = path.read_text(encoding="utf-8", errors="ignore")[:512]
            if "ISO-10303-21;" not in head:
                return False, "missing ISO-10303-21 header", meta
        elif ext == ".pdf":
            with path.open("rb") as fh:
                magic = fh.read(5)
            if magic != b"%PDF-":
                return False, "invalid PDF header (expected %PDF-)", meta
        elif ext == ".docx":
            with zipfile.ZipFile(path, "r") as zf:
                names = zf.namelist()
                if "word/document.xml" not in names:
                    return False, "invalid DOCX (missing word/document.xml)", meta
                ET.fromstring(zf.read("word/document.xml"))
                meta["zip_entries"] = len(names)
        elif ext == ".xlsx":
            with zipfile.ZipFile(path, "r") as zf:
                names = zf.namelist()
                if "xl/workbook.xml" not in names:
                    return False, "invalid XLSX (missing xl/workbook.xml)", meta
                ET.fromstring(zf.read("xl/workbook.xml"))
                meta["zip_entries"] = len(names)
        elif ext == ".zip":
            with zipfile.ZipFile(path, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    return False, f"corrupt ZIP member: {bad}", meta
                names = zf.namelist()
                if not names:
                    return False, "empty ZIP archive", meta
                meta["zip_entries"] = len(names)
    except Exception as exc:
        return False, str(exc), meta

    return True, "ok", meta


def audit_deliverables(workdir: str | pathlib.Path, required_paths: Iterable[str]) -> dict:
    """Verifies that required deliverable files exist, are non-empty, and parse cleanly."""
    root = pathlib.Path(workdir)
    missing: list[str] = []
    empty: list[str] = []
    invalid: list[str] = []
    ok: list[str] = []
    details: dict[str, dict] = {}

    for rel in required_paths:
        p = root / rel if not pathlib.Path(rel).is_absolute() else pathlib.Path(rel)
        valid, status, meta = validate_file_integrity(p)
        details[str(rel)] = {"status": status, **meta}
        if valid:
            ok.append(str(rel))
        elif status == "missing":
            missing.append(str(rel))
        elif status == "empty":
            empty.append(str(rel))
        else:
            invalid.append(f"{rel}: {status}")

    return {
        "passed": not (missing or empty or invalid),
        "ok": ok,
        "missing": missing,
        "empty": empty,
        "invalid": invalid,
        "details": details,
    }


def check_citation_and_crossref_integrity(
    text: str,
    known_files: Iterable[str] | None = None,
    required_patterns: Iterable[str] | None = None,
) -> dict:
    """Checks report text for placeholders, missing file cross-references, and required citations."""
    placeholders = _PLACEHOLDER_RE.findall(text or "")
    referenced_paths = extract_deliverable_targets(text or "")

    missing_refs: list[str] = []
    if known_files is not None:
        known_set = {str(f).lstrip("./") for f in known_files}
        known_basenames = {pathlib.Path(f).name for f in known_set}
        for ref in referenced_paths:
            if ref not in known_set and pathlib.Path(ref).name not in known_basenames:
                missing_refs.append(ref)

    missing_citations: list[str] = []
    if required_patterns is not None:
        for pat in required_patterns:
            if not re.search(pat, text or "", re.IGNORECASE):
                missing_citations.append(pat)

    errors: list[str] = []
    if placeholders:
        errors.append(f"Found unresolved placeholders: {placeholders[:5]}")
    if missing_refs:
        errors.append(f"Unresolved file cross-references: {missing_refs}")
    if missing_citations:
        errors.append(f"Missing required citations/patterns: {missing_citations}")

    return {
        "passed": len(errors) == 0,
        "placeholders": placeholders,
        "referenced_paths": referenced_paths,
        "missing_refs": missing_refs,
        "missing_citations": missing_citations,
        "errors": errors,
    }


def classify_task_failure(task_record: dict) -> str:
    """Classifies a PLE task outcome into a deterministic failure-taxonomy bucket."""
    ended = task_record.get("ended", "unknown")
    reward = float(task_record.get("reward", 0.0) or 0.0)
    files = task_record.get("files") or {}

    if ended != "ok":
        return "EXECUTION_OR_TIMEOUT_ERROR"
    if reward >= 0.8:
        return "PASS"
    if reward == 0.0 and not files:
        return "ZERO_DELIVERABLES"
    if reward == 0.0 and files:
        return "LOW_SCORE_OR_SCHEMA_MISMATCH"
    return "PARTIAL_SPEC_OR_CALC_GAP"


def audit_manifest(
    manifest_path: str | pathlib.Path,
    artifacts_root: str | pathlib.Path | None = None,
) -> dict:
    """Audits an `artifacts/manifest.json` file and all referenced task deliverables on disk."""
    mpath = pathlib.Path(manifest_path)
    root = pathlib.Path(artifacts_root) if artifacts_root is not None else mpath.parent
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    tasks: dict[str, dict] = manifest.get("tasks", {})

    taxonomy_counts: dict[str, int] = {}
    task_reports: dict[str, dict] = {}
    all_files_valid = True
    rewards: list[float] = []

    for task_id, rec in tasks.items():
        bucket = classify_task_failure(rec)
        taxonomy_counts[bucket] = taxonomy_counts.get(bucket, 0) + 1
        reward = float(rec.get("reward", 0.0) or 0.0)
        rewards.append(reward)

        task_dir = root / task_id
        files_dir = task_dir / "files"
        expected_files = list((rec.get("files") or {}).keys())
        file_audit = audit_deliverables(files_dir, expected_files) if expected_files else {
            "passed": True,
            "ok": [],
            "missing": [],
            "empty": [],
            "invalid": [],
            "details": {},
        }
        if not file_audit["passed"]:
            all_files_valid = False

        task_reports[task_id] = {
            "reward": reward,
            "ended": rec.get("ended"),
            "taxonomy": bucket,
            "file_count": len(expected_files),
            "files_valid": file_audit["passed"],
            "missing": file_audit["missing"],
            "empty": file_audit["empty"],
            "invalid": file_audit["invalid"],
        }

    mean_reward = round(sum(rewards) / len(rewards), 6) if rewards else 0.0
    return {
        "passed": all_files_valid and len(tasks) > 0,
        "manifest_path": str(mpath),
        "task_count": len(tasks),
        "mean_reward": mean_reward,
        "taxonomy_counts": taxonomy_counts,
        "tasks": task_reports,
    }
