"""Deterministic multi-discipline engineering dataset for the PLE track."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class PLEDataset:
    """Multi-discipline (electrical, structural, mechanical) verification dataset."""

    seed: int
    num_nodes: int
    num_configs: int
    num_scenarios: int
    num_trajectories: int
    trajectory_len: int
    onset_step: int
    # Pure-Python row-oriented views for Baseline
    nodes: list[dict[str, Any]]
    configs: list[dict[str, float]]
    scenarios: list[dict[str, float]]
    trajectories: list[list[dict[str, float]]]
    # Columnar NumPy SoA views for Factory
    col_nodes: dict[str, np.ndarray]
    coupling_matrix: np.ndarray  # (12, 12) multi-physics stiffness/admittance/thermal matrix
    node_states: np.ndarray      # (num_nodes, 12)
    node_rhs: np.ndarray         # (num_nodes, 12)
    col_configs: dict[str, np.ndarray]
    col_scenarios: dict[str, np.ndarray]
    traj_loads: np.ndarray       # (num_trajectories, trajectory_len)
    traj_capacities: np.ndarray  # (num_trajectories, trajectory_len)


def generate_ple_dataset(
    seed: int = 42,
    num_nodes: int = 8000,
    num_configs: int = 512,
    num_scenarios: int = 2000,
    num_trajectories: int = 500,
    trajectory_len: int = 1000,
    onset_step: int = 992,
) -> PLEDataset:
    """Generate deterministic, code-compliant engineering verification dataset."""
    rng = np.random.default_rng(seed)

    # 1. Multi-discipline engineering nodes (NEC electrical, ASCE-7 structural, ASHRAE mechanical)
    phase = rng.choice(np.array([1, 3], dtype=np.int32), size=num_nodes)
    voltage = np.where(phase == 3, 480.0, 208.0)
    current = rng.uniform(15.0, 85.0, size=num_nodes)
    length_kft = rng.uniform(0.01, 0.06, size=num_nodes)
    resistance = rng.uniform(0.08, 0.25, size=num_nodes)
    ampacity = current * rng.uniform(1.15, 1.60, size=num_nodes)

    dead_psf = rng.uniform(15.0, 45.0, size=num_nodes)
    live_psf = rng.uniform(30.0, 80.0, size=num_nodes)
    wind_psf = rng.uniform(15.0, 45.0, size=num_nodes)
    lrfd_demand = np.maximum(
        1.4 * dead_psf,
        np.maximum(1.2 * dead_psf + 1.6 * live_psf, 1.2 * dead_psf + 1.0 * wind_psf + live_psf),
    )
    lrfd_capacity = lrfd_demand * rng.uniform(1.05, 1.50, size=num_nodes)

    gpm = rng.uniform(80.0, 400.0, size=num_nodes)
    dt_f = rng.uniform(8.0, 14.0, size=num_nodes)
    expected_tons = (500.0 * gpm * dt_f) / 12000.0

    # Coupled 48-DOF multi-physics system K @ x = f (exact balance => 0 residual)
    dof = 48
    coupling_matrix = np.eye(dof, dtype=np.float64) * 2.5 + rng.uniform(-0.05, 0.05, size=(dof, dof))
    node_states = rng.uniform(0.5, 5.0, size=(num_nodes, dof))
    node_rhs = node_states @ coupling_matrix.T

    col_nodes = {
        "phase": phase,
        "voltage": voltage,
        "current": current,
        "length_kft": length_kft,
        "resistance": resistance,
        "ampacity": ampacity,
        "dead_psf": dead_psf,
        "live_psf": live_psf,
        "wind_psf": wind_psf,
        "lrfd_capacity": lrfd_capacity,
        "gpm": gpm,
        "dt_f": dt_f,
        "expected_tons": expected_tons,
    }

    nodes: list[dict[str, Any]] = [
        {
            "phase": int(phase[i]),
            "voltage": float(voltage[i]),
            "current": float(current[i]),
            "length_kft": float(length_kft[i]),
            "resistance": float(resistance[i]),
            "ampacity": float(ampacity[i]),
            "dead_psf": float(dead_psf[i]),
            "live_psf": float(live_psf[i]),
            "wind_psf": float(wind_psf[i]),
            "lrfd_capacity": float(lrfd_capacity[i]),
            "gpm": float(gpm[i]),
            "dt_f": float(dt_f[i]),
            "expected_tons": float(expected_tons[i]),
            "state": node_states[i].tolist(),
            "rhs": node_rhs[i].tolist(),
        }
        for i in range(num_nodes)
    ]

    # 2. Closed-loop solver sweep: candidate sizing configs vs load scenarios
    # Monotonic sizing ladder: higher index => lower resistance, higher ampacity & capacity, higher cost
    cfg_r = np.linspace(0.85, 0.04, num_configs)
    cfg_amp = np.linspace(40.0, 260.0, num_configs)
    cfg_cap = np.linspace(80.0, 420.0, num_configs)
    cfg_cost = 100.0 + 1.8 * cfg_amp + 0.9 * cfg_cap + 25.0 / cfg_r

    col_configs = {
        "resistance": cfg_r,
        "ampacity": cfg_amp,
        "lrfd_capacity": cfg_cap,
        "cost": cfg_cost,
    }
    configs = [
        {
            "resistance": float(cfg_r[j]),
            "ampacity": float(cfg_amp[j]),
            "lrfd_capacity": float(cfg_cap[j]),
            "cost": float(cfg_cost[j]),
        }
        for j in range(num_configs)
    ]

    sc_current = rng.uniform(25.0, 140.0, size=num_scenarios)
    sc_length = rng.uniform(0.03, 0.15, size=num_scenarios)
    sc_voltage = rng.choice(np.array([208.0, 480.0]), size=num_scenarios)
    sc_dead = rng.uniform(15.0, 50.0, size=num_scenarios)
    sc_live = rng.uniform(35.0, 90.0, size=num_scenarios)

    col_scenarios = {
        "current": sc_current,
        "length_kft": sc_length,
        "voltage": sc_voltage,
        "dead_psf": sc_dead,
        "live_psf": sc_live,
    }
    scenarios = [
        {
            "current": float(sc_current[i]),
            "length_kft": float(sc_length[i]),
            "voltage": float(sc_voltage[i]),
            "dead_psf": float(sc_dead[i]),
            "live_psf": float(sc_live[i]),
        }
        for i in range(num_scenarios)
    ]

    # 3. L4 IPR fault-recovery trajectories
    traj_loads = rng.uniform(50.0, 120.0, size=(num_trajectories, trajectory_len))
    traj_capacities = traj_loads * rng.uniform(1.05, 1.35, size=(num_trajectories, trajectory_len))
    # Inject a transient overload fault at onset_step that requires intervention
    traj_loads[:, onset_step] = traj_capacities[:, onset_step] * 1.25

    trajectories: list[list[dict[str, float]]] = [
        [
            {"load": float(traj_loads[t, s]), "capacity": float(traj_capacities[t, s])}
            for s in range(trajectory_len)
        ]
        for t in range(num_trajectories)
    ]

    return PLEDataset(
        seed=seed,
        num_nodes=num_nodes,
        num_configs=num_configs,
        num_scenarios=num_scenarios,
        num_trajectories=num_trajectories,
        trajectory_len=trajectory_len,
        onset_step=onset_step,
        nodes=nodes,
        configs=configs,
        scenarios=scenarios,
        trajectories=trajectories,
        col_nodes=col_nodes,
        coupling_matrix=coupling_matrix,
        node_states=node_states,
        node_rhs=node_rhs,
        col_configs=col_configs,
        col_scenarios=col_scenarios,
        traj_loads=traj_loads,
        traj_capacities=traj_capacities,
    )
