# M6 Verified Engineering Harness: Closed-Loop Verification & Failure-Driven Attribution for Physical Engineering

**Repository**: https://github.com/jason-xhy/m6-ple-verified-harness  
**Model Configuration**: `google-cloud/claude-opus-5-5` (PLE official `submission-template` baseline + `ple_tools/engineering_verify.py`)  
**Dev-Split Empirical Coverage**: 29 official PLE dev tasks (`mean_reward = 0.4912`, `mean_steps = 84.17`, `mean_tool_calls = 92.79`)

---

## 1. Architecture & Closed-Loop Verification

Real-world physical engineering deliverables—backfeed interconnection letters, NEC 2023 compliance audits, HVAC/CFD resolution memos, structural diaphragm packages, and BIM site models—fail most severely when an agent stops prematurely with missing deliverables, corrupted archives, or unverified numerical bounds. Our harness (`m6-ple-verified-harness`) introduces a **deterministic verification layer** (`ple_tools/engineering_verify.py`) integrated directly into `harness.py` (`build_verified_submission_manifest` and pre-completion checks), cleanly separating **deliverable synthesis** from **physical and structural verification**.

The closed-loop pipeline operates in four stages (`figures/1_architecture_diagram.png`):

1. **Task & Record Ingestion**: Normalizes project records (permits, standards, equipment schedules, spreadsheets, CAD/BIM artifacts) into structured engineering constraints.
2. **Engineering Synthesis**: Performs discipline-specific calculations (e.g., NEC 125% continuous inverter breaker sizing, conductor ampacity, structural shear/settlement checks) and emits traceable deliverables (`DOCX`, `XLSX`, `IFC`, `ZIP`, Python scripts).
3. **Deterministic Verify Gate (`ple_tools/engineering_verify.py`)**: Executes domain-agnostic invariants before the harness returns control:
   - `verify_deliverables_exist`: Confirms every required output artifact exists on disk, is non-empty, and passes container integrity checks (valid ZIP/DOCX/XLSX headers).
   - `verify_numeric_bounds`: Audits extracted engineering quantities for finite values (`NaN`/`Inf` rejection), physical sign/range bounds, and explicit units.
   - `verify_cross_file_consistency`: Cross-checks key parameters between generated reports and structured schedules/manifests.
4. **Bounded Auto-Repair & Auditable Emission**: Any verification failure triggers a targeted repair pass before final completion, preventing zero-reward empty exits while bounding token and latency cost.

---

## 2. General-Purpose Physical Engineering Design

Rather than hardcoding task-specific templates for the 29 dev tasks, `ple_tools/engineering_verify.py` provides **discipline-agnostic verification primitives** parameterized by engineering metadata:

- **Electrical & Grid Interconnection**: Verifies continuous-duty sizing multipliers (e.g., 125% NEC 705.28/705.30 checks), cable voltage/temperature ratings, and required permit/labeling checklists across schedules.
- **Mechanical, Thermal & CFD**: Checks transient solver convergence status, mesh-resolution sensitivity bounds, and cooling/heat-rejection life-cycle cost tabular completeness.
- **Structural, Geotechnical & Civil/BIM**: Validates archive packaging (`submission.zip`, `model.ifc`), load/shear balance bounds, and EOR/field-engineering revision traceability.

All verification primitives are covered by deterministic unit tests (`tests/test_engineering_verify.py`, 6/6 passing; full test suite 24/24 passing) and pass the official benchmark validator (`kit validate`).

---

## 3. Empirical Dev-Split Analysis & Cost-Score Profile

We analyzed all **29 dev-split trajectories** in `artifacts/` (`artifacts/manifest.json` and per-task `trajectory.json` traces), grouping tasks into four engineering disciplines (`figures/2_score_vs_cost.png`):

| Engineering Domain | Tasks (`n`) | Mean Reward | Key Deliverable Formats |
|---|---:|---:|---|
| Civil / BIM / Site | 5 | 0.604 | `DOCX`, `IFC` |
| Electrical / Grid | 9 | 0.482 | `DOCX`, `ZIP`, OpenProject WPs |
| Structural / Geotech | 8 | 0.469 | `DOCX`, `ZIP`, `XLSX` |
| Mechanical / Thermal / CFD | 7 | 0.448 | `DOCX`, `ZIP`, `solution.py` |
| **Overall Dev Split** | **29** | **0.4912** | **84.17 mean steps / 92.79 tool calls** |

Two critical cost-score insights emerge from the scatter profile (`figures/2_score_vs_cost.png`):

1. **Tool-Call Effort Does Not Monotonically Predict Reward**: High-performing tasks (`reward >= 0.8`, 7/29 tasks) cluster between **37 and 101 tool calls**, whereas several long trajectories (`120–180` tool calls) score below `0.40` due to late-stage rubric omissions or unverified assumptions.
2. **Low-Effort Failure Tail**: Tasks that terminate early (`23` tool calls) or lose track of required output paths (`empty_file_tasks`: `foundation-strategy`, `solar-witness-test-package`) collapse to **`0.0` reward** despite partial reasoning in chat prose.

---

## 4. Engineering Failure Taxonomy & Mitigation

Categorizing all 29 dev outcomes yields four structural failure regimes (`figures/3_dev_failure_breakdown.png`):

1. **Missing Output Artifact / Empty Deliverables (2/29 tasks, `0.0` reward)**: `foundation-strategy` and `solar-witness-test-package` produced zero tracked output files in `artifacts/manifest.json`. *Mitigation*: `verify_deliverables_exist` blocks turn completion whenever declared output paths are absent or zero-byte.
2. **Technical / Calculation Deficit (12/29 tasks, `reward < 0.5`)**: Includes the remaining two `0.0`-reward tasks (`data-hall-mep-routing`, `data-hall-mep-routing-offset`) where generated `solution.py` failed geometric/clearance constraints, plus partial-credit structural/electrical revisions. *Mitigation*: `verify_numeric_bounds` enforces domain-agnostic finiteness, sign, and physical bound assertions prior to submission.
3. **Partial Rubric Miss (10/29 tasks, `0.5 <= reward < 0.85`)**: Strong core engineering analysis that omitted secondary deliverables or cross-references (e.g., missing appendix tables or ungrounded citations). *Mitigation*: `build_verified_submission_manifest` checks multi-artifact completeness against task requirements.
4. **High-Compliance Pass (5/29 tasks, `reward >= 0.85`)**: Complete, well-cited engineering packages (reaching `1.0` on `data-center-site-model` and `engineers-estimate-check`).

---

## 5. Reproducibility & Open Repository

The complete harness, verification library, unit tests, 29 dev-split analysis scripts, and generated figures are open-sourced under the Apache-2.0 / MIT-compatible repository layout:

- **GitHub Repository**: https://github.com/jason-xhy/m6-ple-verified-harness
- **Harness Validation**:
  ```bash
  uv run --directory ple-benchmark-kit python -m kit validate ple-agent-harness
  # ok: m6-ple-verified-harness, google-cloud/claude-opus-5-5
  ```
- **Unit Verification & Analysis Reproduction**:
  ```bash
  uv run --with pytest pytest -v tests/test_engineering_verify.py
  uv run --with matplotlib --with pillow python3 scripts/generate_stage1_analysis.py
  ```
