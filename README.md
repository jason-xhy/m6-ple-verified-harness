# PLE Verified Engineering Harness (`m6-ple-verified-harness`)

A deterministic, multi-discipline engineering verification harness for the **Physical-Engineering's Last Exam (PLE)** competition, pairing the [Pi](https://github.com/badlogic/pi-mono) coding agent (`google-cloud/claude-opus-5-5`) with a zero-dependency Python verification suite (`ple_tools/`).

## Architecture

```text
serve.py ──▶ harness.py (Pi agent + 4-phase engineering protocol)
                 │
                 ├── task-tools.ts / taskbridge.py (container relay)
                 └── ple_tools/ (zero-heavy-dep stdlib verification suite)
                       ├── units.py             # SI/Imperial dimensional analysis & Quantity
                       ├── electrical.py        # NEC/IEC voltage drop, ampacity, OCPD, tx, AIC
                       ├── structural.py        # ASCE-7 LRFD combos, diaphragm shear, roof deck, SF
                       ├── mechanical.py        # ASHRAE hydronic velocity, Q=500*GPM*dT, flush, psychrometrics
                       ├── deliverable_audit.py # DOCX/XLSX/PDF/ZIP/IFC integrity, citations, taxonomy
                       └── engineering_verify.py# Backward-compatible facade, AABB 3D clash & unified CLI
```

## Verification Matrix

| Module | Standards / Formulas | Key Checks |
|---|---|---|
| `ple_tools/units.py` | SI / Imperial base vectors `(M, L, T, I, Θ)` | `kW`, `kVA`, `BTU/h`, `ton`/`TR`, `psf`, `kPa`, `GPM`, `CFM`, `V`, `A`, `Ohm`, `C/F/K` |
| `ple_tools/electrical.py` | NEC 110.9, 210.19, 240.4(B), 240.6(A), 310.16, 450.3 | `%VD = 2*L*I*R/V` (1φ) & `√3*L*I*R/V` (3φ), ampacity/breaker sizing, transformer FLA & bolted fault, AIC & coordination |
| `ple_tools/structural.py` | ASCE 7-22 §2.3.1, AISC, SDI | `1.2D+1.6L`, `1.2D+1.0W+L`, `1.2D+1.0E+0.5L`, uplift, diaphragm unit shear & aspect ratio, roof deck gravity/uplift, safety factor |
| `ple_tools/mechanical.py` | ASHRAE Fundamentals, TC 9.9 | Hydronic pipe velocity & Reynolds, `Q = 500·GPM·ΔT` & `Q = ṁ·c_p·ΔT`, cooling-water flush turnover/scouring, psychrometrics |
| `ple_tools/deliverable_audit.py` | OOXML / PDF / IFC4 / ZIP | Non-empty & structural validation (DOCX/XLSX/PDF/ZIP/IFC/JSON/CSV), placeholder & cross-ref check, PLE failure taxonomy |
| `ple_tools/engineering_verify.py` | Unified facade + 3D AABB | Backward-compatible API, 3D MEP/structural AABB clash/clearance, `python -m ple_tools.engineering_verify` CLI |

## CLI Usage

```bash
# Audit the 29-task dev-set manifest and all deliverable files on disk
python3 -m ple_tools.engineering_verify audit-manifest artifacts/manifest.json

# Audit specific deliverables in a working directory
python3 -m ple_tools.engineering_verify audit-deliverables ./out report.pdf model.ifc

# Unit conversion
python3 -m ple_tools.engineering_verify convert 100 psf kPa

# Electrical voltage drop check
python3 -m ple_tools.engineering_verify check-vd --current 20 --voltage 120 --length 0.02 --resistance 1.93 --phase 1

# Mechanical heat-rejection balance (Q = 500 * GPM * dT)
python3 -m ple_tools.engineering_verify check-heat-ip --gpm 240 --dt-f 10 --expected-tons 100

# Structural ASCE-7 LRFD load combinations
python3 -m ple_tools.engineering_verify check-load-combos --dead 20 --live 50 --wind 35
```

## Testing

```bash
pytest -v
# or via uv:
uv run --with pytest --with pyyaml pytest -v
```

## Competition Harness Files

| File | Purpose |
|---|---|
| `submission.yaml` | Model and install/start commands |
| `serve.py` | WebSocket endpoint handing each task to `harness.solve` |
| `harness.py` | Runs Pi on each task with the 4-phase engineering protocol |
| `task-tools.ts` | Proxies `read`, `write`, `edit`, and `bash` to the task container |
| `taskbridge.py` | Competition relay protocol |
| `artifacts/` | Dev-set artifacts and `manifest.json` (29 tasks) |
| `.github/workflows/ci.yml` | Automated `pytest -v` and manifest audit CI |
