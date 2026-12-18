"""Pure-Python idiomatic baseline engine for the PLE track."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from tracks.ple.dataset import PLEDataset

_SQRT3 = math.sqrt(3.0)


@dataclass
class BaselinePLEResult:
    """Outputs and timings from BaselinePLEEngine."""

    nodes_checked: int
    residual_elapsed_s: float
    residual_rate: float
    max_physics_residual: float
    residual_tolerance_pass_rate: float
    configs_evaluated: int
    sweep_elapsed_s: float
    sweep_throughput: float
    sweep_min_costs: list[float]
    recoveries_count: int
    recovery_elapsed_s: float
    recovery_rate: float
    recovery_residuals: list[float]
    assertions_count: int


class BaselinePLEEngine:
    """Clean, idiomatic pure-Python implementation of PLE verification & sweeps."""

    def __init__(self, dataset: PLEDataset) -> None:
        self.dataset = dataset

    def verify_physics_residuals(self) -> tuple[float, float, float]:
        t0 = time.perf_counter()
        max_res = 0.0
        passed = 0
        tol = 1e-4
        k_rows = self.dataset.coupling_matrix.tolist()

        for n in self.dataset.nodes:
            factor = _SQRT3 if n["phase"] == 3 else 2.0
            vd_pct = (factor * n["length_kft"] * n["current"] * n["resistance"] / n["voltage"]) * 100.0
            vd_res = max(0.0, vd_pct - 3.0)
            amp_res = max(0.0, n["current"] - n["ampacity"]) / n["ampacity"]

            d = n["dead_psf"]
            l = n["live_psf"]
            w = n["wind_psf"]
            demand = max(
                1.4 * d,
                1.2 * d + 1.6 * l,
                1.2 * d + 1.0 * w + l,
                1.2 * d + 0.5 * l,
                0.9 * d + 1.0 * w,
                1.2 * d + 1.0 * l + 0.5 * w,
            )
            str_res = max(0.0, demand - n["lrfd_capacity"]) / n["lrfd_capacity"]

            q_actual = 500.0 * n["gpm"] * n["dt_f"]
            q_exp = n["expected_tons"] * 12000.0
            mech_res = abs(q_actual - q_exp) / q_exp

            # 48-DOF coupled multi-physics residual ||K x - f||_inf
            x = n["state"]
            f = n["rhs"]
            dof = len(x)
            coupled_res = 0.0
            for r_idx in range(dof):
                row = k_rows[r_idx]
                dot = 0.0
                for c_idx in range(dof):
                    dot += row[c_idx] * x[c_idx]
                diff = abs(dot - f[r_idx])
                if diff > coupled_res:
                    coupled_res = diff

            node_res = max(vd_res, amp_res, str_res, mech_res, coupled_res)
            if node_res > max_res:
                max_res = node_res
            if node_res <= tol:
                passed += 1

        elapsed = time.perf_counter() - t0
        pass_rate = passed / max(1, len(self.dataset.nodes))
        return elapsed, max_res, pass_rate

    def run_closed_loop_sweep(self) -> tuple[float, list[float]]:
        t0 = time.perf_counter()
        min_costs: list[float] = []
        configs = self.dataset.configs

        for sc in self.dataset.scenarios:
            best_cost = 1e18
            cur = sc["current"]
            length = sc["length_kft"]
            volt = sc["voltage"]
            demand = max(1.4 * sc["dead_psf"], 1.2 * sc["dead_psf"] + 1.6 * sc["live_psf"])

            for cfg in configs:
                vd_pct = (_SQRT3 * length * cur * cfg["resistance"] / volt) * 100.0
                feasible = (
                    vd_pct <= 3.0
                    and cur <= cfg["ampacity"]
                    and demand <= cfg["lrfd_capacity"]
                )
                if feasible and cfg["cost"] < best_cost:
                    best_cost = cfg["cost"]
            min_costs.append(best_cost)

        elapsed = time.perf_counter() - t0
        return elapsed, min_costs

    def run_full_restart_recovery(self) -> tuple[float, list[float]]:
        """Full-trajectory replay from step 0 on fault onset (no partial replay)."""
        t0 = time.perf_counter()
        onset = self.dataset.onset_step
        final_residuals: list[float] = []

        for traj in self.dataset.trajectories:
            acc = 0.0
            for idx, step in enumerate(traj):
                load = step["load"]
                cap = step["capacity"]
                if idx == onset:
                    # Apply corrective load-shedding intervention
                    load = cap * 0.90
                ratio = load / cap
                res = max(0.0, ratio - 1.0)
                acc = acc * 0.95 + res + 0.01 * ratio
            final_residuals.append(acc)

        elapsed = time.perf_counter() - t0
        return elapsed, final_residuals

    def run(self) -> BaselinePLEResult:
        res_t, max_res, pass_rate = self.verify_physics_residuals()
        sweep_t, min_costs = self.run_closed_loop_sweep()
        rec_t, rec_res = self.run_full_restart_recovery()

        total_configs = self.dataset.num_scenarios * self.dataset.num_configs
        return BaselinePLEResult(
            nodes_checked=self.dataset.num_nodes,
            residual_elapsed_s=res_t,
            residual_rate=self.dataset.num_nodes / max(1e-12, res_t),
            max_physics_residual=max_res,
            residual_tolerance_pass_rate=pass_rate,
            configs_evaluated=total_configs,
            sweep_elapsed_s=sweep_t,
            sweep_throughput=total_configs / max(1e-12, sweep_t),
            sweep_min_costs=min_costs,
            recoveries_count=self.dataset.num_trajectories,
            recovery_elapsed_s=rec_t,
            recovery_rate=self.dataset.num_trajectories / max(1e-12, rec_t),
            recovery_residuals=rec_res,
            assertions_count=1,
        )
