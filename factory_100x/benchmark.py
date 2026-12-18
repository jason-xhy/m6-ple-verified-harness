"""Head-to-head reproducible benchmark: Baseline PLE vs Factory Engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tracks.ple.baseline import BaselinePLEEngine
from tracks.ple.dataset import PLEDataset, generate_ple_dataset
from tracks.ple.factory_engine import FactoryPLEEngine


def run_benchmark(
    seed: int = 42,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run baseline vs factory_engine on identical dataset and emit results.json."""
    dataset: PLEDataset = generate_ple_dataset(seed=seed)

    base_res = BaselinePLEEngine(dataset).run()
    fac_res = FactoryPLEEngine(dataset).run()

    results: dict[str, Any] = {
        "track": "ple",
        "seed": seed,
        "dataset": {
            "num_nodes": dataset.num_nodes,
            "num_configs": dataset.num_configs,
            "num_scenarios": dataset.num_scenarios,
            "num_trajectories": dataset.num_trajectories,
            "trajectory_len": dataset.trajectory_len,
            "onset_step": dataset.onset_step,
        },
        "bounded_metrics": {
            "residual_tolerance_pass_rate": {
                "baseline": round(base_res.residual_tolerance_pass_rate, 6),
                "factory": round(fac_res.residual_tolerance_pass_rate, 6),
                "ratio": round(
                    fac_res.residual_tolerance_pass_rate / max(1e-12, base_res.residual_tolerance_pass_rate),
                    6,
                ),
                "unit": "pass_rate",
            },
            "max_physics_residual": {
                "baseline": round(base_res.max_physics_residual, 12),
                "factory": round(fac_res.max_physics_residual, 12),
                "ratio": 1.0,
                "unit": "max_residual",
            },
        },
        "unbounded_metrics": {
            "physics_residual_verification_rate": {
                "baseline": round(base_res.residual_rate, 2),
                "factory": round(fac_res.residual_rate, 2),
                "ratio": round(fac_res.residual_rate / max(1e-12, base_res.residual_rate), 2),
                "unit": "checks/sec",
            },
            "closed_loop_solver_sweep_throughput": {
                "baseline": round(base_res.sweep_throughput, 2),
                "factory": round(fac_res.sweep_throughput, 2),
                "ratio": round(fac_res.sweep_throughput / max(1e-12, base_res.sweep_throughput), 2),
                "unit": "configs/sec",
            },
            "l4_ipr_fault_recovery_rate": {
                "baseline": round(base_res.recovery_rate, 2),
                "factory": round(fac_res.recovery_rate, 2),
                "ratio": round(fac_res.recovery_rate / max(1e-12, base_res.recovery_rate), 2),
                "unit": "recoveries/sec",
            },
            "verification_assertions_per_run": {
                "baseline": float(base_res.assertions_count),
                "factory": float(fac_res.assertions_count),
                "ratio": round(fac_res.assertions_count / max(1, base_res.assertions_count), 2),
                "unit": "assertions/run",
            },
        },
        "governance": {
            "frozen_core_passed": fac_res.governance.frozen_core_passed,
            "finish_gate_passed": fac_res.governance.finish_gate_passed,
            "steady_state_passed": fac_res.governance.steady_state_passed,
            "ipr_succeeded": fac_res.governance.ipr_succeeded,
            "km_mttf": round(fac_res.governance.km_mttf, 4),
            "admission_verdict": fac_res.governance.admission_verdict,
            "compiled_hyperedges": fac_res.governance.compiled_hyperedges,
            "metering_allowed": fac_res.governance.metering_allowed,
            "total_assertions": fac_res.governance.total_assertions,
        },
    }

    out = output_path or (Path(__file__).resolve().parent / "results.json")
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_benchmark()
    print(json.dumps(res, indent=2))
