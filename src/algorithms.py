"""
Computation Offloading Algorithms for Semantic Communication-Enabled
Satellite Edge Computing (SemCom-SEC).

Implements 5 algorithms:
1. LocalOnlySolver       : Baseline 1 - All tasks executed locally on UE.
2. BitSatEqualSolver     : Baseline 2 - Traditional bit-level LEO offloading with equal BW & CPU.
3. BitSatOptSolver       : Baseline 3 - Traditional bit-level LEO offloading with KKT/proportional resource opt.
4. SemFixedEqualSolver   : Baseline 4 - Semantic offloading with fixed compression ratio (rho=0.25) & equal allocation.
5. SAJORASolver          : Proposed Semantic-Aware Joint Offloading & Resource Allocation (SA-JORA).
                           Alternates between:
                           (a) Per-satellite KKT/water-filling optimal CPU & bandwidth allocation
                           (b) Closed-form SNR-aware minimum semantic compression ratio rho_k^*
                           (c) Best-response coordinate descent over discrete offloading mode & satellite association
                               with multi-start perturbation to avoid poor local minima.
"""

import numpy as np
from typing import Dict, Any, Tuple
from .config import SimConfig
from .channel_semantic import (
    SemComSECEnvironment,
    compute_snr_linear,
    shannon_rate_bps,
    min_rho_for_fidelity,
)


def _best_satellite_per_user(snapshot: Dict[str, Any]) -> np.ndarray:
    """Assign each user to the LEO satellite with maximum channel gain."""
    tasks = snapshot["tasks"]
    return np.array([int(np.argmax(t.channel_gains)) for t in tasks], dtype=int)


def _equal_resource_allocation(
    snapshot: Dict[str, Any], mode: np.ndarray, sat_idx: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Allocate each satellite's bandwidth and CPU equally among its offloaded users."""
    K = snapshot["num_users"]
    M = snapshot["num_satellites"]
    bw = np.zeros(K)
    cpu = np.zeros(K)
    for m in range(M):
        users_m = np.where((mode > 0) & (sat_idx == m))[0]
        if len(users_m) > 0:
            bw[users_m] = snapshot["sat_bw_hz"][m] / len(users_m)
            cpu[users_m] = snapshot["sat_cpu_hz"][m] / len(users_m)
    return bw, cpu


class BaseSolver:
    name: str = "Base"

    def __init__(self, env: SemComSECEnvironment):
        self.env = env
        self.cfg: SimConfig = env.cfg

    def solve(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError


class LocalOnlySolver(BaseSolver):
    name = "Local-Only"

    def solve(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        K = snapshot["num_users"]
        mode = np.zeros(K, dtype=int)
        sat_idx = np.zeros(K, dtype=int)
        rho = np.full(K, self.cfg.task.rho_max)
        bw = np.zeros(K)
        cpu = np.zeros(K)
        res = self.env.evaluate_decision(snapshot, mode, sat_idx, rho, bw, cpu)
        res["algorithm"] = self.name
        return res


class BitSatEqualSolver(BaseSolver):
    name = "Bit-SEC (Equal)"

    def solve(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        K = snapshot["num_users"]
        mode = np.ones(K, dtype=int)
        sat_idx = _best_satellite_per_user(snapshot)
        rho = np.ones(K)
        bw, cpu = _equal_resource_allocation(snapshot, mode, sat_idx)
        res = self.env.evaluate_decision(snapshot, mode, sat_idx, rho, bw, cpu)
        res["algorithm"] = self.name
        return res


class BitSatOptSolver(BaseSolver):
    """Traditional bit-level offloading with hybrid local/LEO mode selection and KKT resource allocation."""
    name = "Bit-SEC (Opt)"

    def solve(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        K = snapshot["num_users"]
        M = snapshot["num_satellites"]
        mode = np.ones(K, dtype=int)
        sat_idx = _best_satellite_per_user(snapshot)
        rho = np.ones(K)

        for _ in range(12):
            bw, cpu = _optimize_resources_kkt(self.cfg, snapshot, mode, sat_idx, rho)
            changed = False
            for k in range(K):
                best_cost = np.inf
                best_choice = (mode[k], sat_idx[k])
                # Try local (0) and bit-level on each satellite (1, m)
                candidates = [(0, 0)] + [(1, m) for m in range(M)]
                for cand_m, cand_s in candidates:
                    mode_try = mode.copy()
                    sat_try = sat_idx.copy()
                    mode_try[k] = cand_m
                    sat_try[k] = cand_s
                    bw_try, cpu_try = _optimize_resources_kkt(self.cfg, snapshot, mode_try, sat_try, rho)
                    c = self.env.evaluate_decision(snapshot, mode_try, sat_try, rho, bw_try, cpu_try)["total_cost"]
                    if c < best_cost - 1e-6:
                        best_cost = c
                        best_choice = (cand_m, cand_s)
                if best_choice != (mode[k], sat_idx[k]):
                    mode[k], sat_idx[k] = best_choice
                    changed = True
            if not changed:
                break

        bw, cpu = _optimize_resources_kkt(self.cfg, snapshot, mode, sat_idx, rho)
        res = self.env.evaluate_decision(snapshot, mode, sat_idx, rho, bw, cpu)
        res["algorithm"] = self.name
        return res


class SemFixedEqualSolver(BaseSolver):
    """Semantic-level satellite offloading with fixed compression ratio rho=0.25 and equal resource allocation."""
    name = "SemCom-SEC (Fixed)"

    def __init__(self, env: SemComSECEnvironment, fixed_rho: float = 0.25):
        super().__init__(env)
        self.fixed_rho = fixed_rho

    def solve(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        K = snapshot["num_users"]
        mode = np.full(K, 2, dtype=int)
        sat_idx = _best_satellite_per_user(snapshot)
        rho = np.full(K, self.fixed_rho)
        bw, cpu = _equal_resource_allocation(snapshot, mode, sat_idx)
        res = self.env.evaluate_decision(snapshot, mode, sat_idx, rho, bw, cpu)
        res["algorithm"] = self.name
        return res


def _optimize_resources_kkt(
    cfg: SimConfig,
    snapshot: Dict[str, Any],
    mode: np.ndarray,
    sat_idx: np.ndarray,
    rho: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Closed-form KKT / convex-weighted allocation of uplink bandwidth B_{k,m} and
    onboard satellite CPU f_{k,m} for each satellite m.

    For CPU allocation minimizing sum_k (w_T * C_k / f_k):
        By Cauchy-Schwarz / KKT, optimal f_k^* is proportional to sqrt(C_k / deadline_k).
        We also respect the satellite CPU energy tradeoff by capping f_k when excess
        CPU raises energy more than it saves delay.

    For bandwidth allocation minimizing sum_k (w_T + w_E * P_k) * D_tx_k / (B_k * log2(1 + SNR_k))
    + w_B * B_k:
        Optimal B_k is proportional to sqrt((w_T/ref_T + w_E*P_k/ref_E) * D_tx_k / spectral_eff_k),
        and total allocated BW on satellite m is capped by both B_max and the marginal BW cost w_B.
    """
    tasks = snapshot["tasks"]
    K = snapshot["num_users"]
    M = snapshot["num_satellites"]
    opt = cfg.opt
    sat_cfg = cfg.sat
    task_cfg = cfg.task

    bw_alloc = np.zeros(K)
    cpu_alloc = np.zeros(K)

    for m in range(M):
        users_m = np.where((mode > 0) & (sat_idx == m))[0]
        if len(users_m) == 0:
            continue

        B_max = snapshot["sat_bw_hz"][m]
        F_max = snapshot["sat_cpu_hz"][m]

        # 1. CPU allocation via KKT sqrt-workload rule + energy-aware ceiling
        cpu_weights = np.zeros(len(users_m))
        sat_cycles_arr = np.zeros(len(users_m))
        for i, k in enumerate(users_m):
            t = tasks[k]
            factor = task_cfg.sem_compute_factor if mode[k] == 2 else 1.0
            c_k = factor * t.raw_bits * t.cycles_per_bit
            sat_cycles_arr[i] = c_k
            # Urgency weight inversely proportional to deadline
            urgency = 1.0 + 0.5 * (1.0 / max(t.deadline_s, 0.3))
            cpu_weights[i] = np.sqrt(c_k * urgency)

        f_prop = F_max * (cpu_weights / np.sum(cpu_weights))
        # Unconstrained optimal CPU balancing delay w_T/(ref_T * f) vs sat energy 0.35*w_E*kappa*f^2/ref_E
        # d/df [ w_T*C/(ref_T*f) + 0.35*w_E*kappa*C*f^2/ref_E ] = 0 => f_opt = (w_T*ref_E / (0.7*w_E*kappa*ref_T))^(1/3)
        f_energy_opt = (
            (opt.weight_delay / opt.ref_delay_s)
            / max(0.70 * (opt.weight_energy / opt.ref_energy_j) * sat_cfg.sat_energy_coeff, 1e-35)
        ) ** (1.0 / 3.0)
        # Allow DVFS capping at energy-optimal frequency when slack exists
        for i, k in enumerate(users_m):
            cpu_alloc[k] = min(f_prop[i], f_energy_opt * 1.15)

        # 2. Bandwidth allocation: 2-step iterative KKT (updates SNR estimate)
        bw_curr = np.full(len(users_m), B_max / len(users_m))
        for _ in range(3):
            bw_opt_unconstrained = np.zeros(len(users_m))
            for i, k in enumerate(users_m):
                t = tasks[k]
                bits_tx = (rho[k] * t.raw_bits) if mode[k] == 2 else t.raw_bits
                snr_lin = compute_snr_linear(
                    t.tx_power_w,
                    t.channel_gains[m],
                    bw_curr[i],
                    sat_cfg.noise_spectral_density_dbm_hz,
                    sat_cfg.noise_figure_db,
                )
                se = max(np.log2(1.0 + snr_lin), 0.25)
                # Marginal delay+energy weight per second of tx
                alpha_k = (opt.weight_delay / opt.ref_delay_s) + (opt.weight_energy / opt.ref_energy_j) * t.tx_power_w
                # Add urgency boost if tx time threatens deadline
                t_tx_est = bits_tx / max(bw_curr[i] * se, 1.0)
                if t_tx_est > 0.45 * t.deadline_s:
                    alpha_k *= (1.0 + 1.8 * (t_tx_est / t.deadline_s))
                # Cost(B) ~ alpha_k * bits_tx / (B * se) + (w_B / (ref_B * 1e6)) * B
                # => B_unconstrained = sqrt(alpha_k * bits_tx / (se * beta_bw))
                beta_bw = max(opt.weight_bw / (opt.ref_bw_mhz * 1e6), 1e-12)
                bw_opt_unconstrained[i] = np.sqrt((alpha_k * bits_tx) / (se * beta_bw))

            # Project onto simplex sum(B_k) <= B_max
            total_req = np.sum(bw_opt_unconstrained)
            if total_req > B_max:
                bw_curr = bw_opt_unconstrained * (B_max / total_req)
            else:
                bw_curr = np.maximum(bw_opt_unconstrained, 5e4)

        for i, k in enumerate(users_m):
            bw_alloc[k] = bw_curr[i]

    return bw_alloc, cpu_alloc


def _update_optimal_rho(
    cfg: SimConfig,
    snapshot: Dict[str, Any],
    mode: np.ndarray,
    sat_idx: np.ndarray,
    bw_alloc: np.ndarray,
) -> np.ndarray:
    """
    Closed-form SNR-aware adaptive semantic compression ratio rho_k^*.
    Selects the smallest rho_k in [rho_min, rho_max] that guarantees
    Xi(rho_k, SNR_k) >= Xi_min + margin, saving maximum uplink bandwidth and tx energy.
    """
    tasks = snapshot["tasks"]
    K = snapshot["num_users"]
    sat_cfg = cfg.sat
    task_cfg = cfg.task
    rho = np.full(K, task_cfg.rho_min)

    target_xi = min(task_cfg.min_semantic_fidelity + 0.008, 0.985)
    for k, t in enumerate(tasks):
        if mode[k] == 2:
            s = int(sat_idx[k])
            bw_k = max(float(bw_alloc[k]), 5e4)
            snr_lin = compute_snr_linear(
                t.tx_power_w,
                t.channel_gains[s],
                bw_k,
                sat_cfg.noise_spectral_density_dbm_hz,
                sat_cfg.noise_figure_db,
            )
            snr_db = 10.0 * np.log10(snr_lin)
            rho[k] = min_rho_for_fidelity(
                target_xi, snr_db, t.task_complexity, task_cfg.rho_min, task_cfg.rho_max
            )
        elif mode[k] == 1:
            rho[k] = 1.0
        else:
            rho[k] = task_cfg.rho_max
    return rho


class SAJORASolver(BaseSolver):
    """
    Proposed Algorithm: Semantic-Aware Joint Offloading and Resource Allocation (SA-JORA).

    Jointly optimizes:
    - Discrete offloading mode a_k in {Local (0), Bit-LEO (1), SemCom-LEO (2)}
    - LEO satellite association s_k in {0..M-1}
    - Adaptive semantic compression ratio rho_k in [rho_min, rho_max]
    - Uplink bandwidth allocation B_{k,m} (KKT optimal)
    - Onboard LEO CPU allocation f_{k,m} (KKT optimal)

    Also logs convergence history (cost per outer iteration) for plotting.
    """
    name = "SA-JORA (Proposed)"

    def solve(self, snapshot: Dict[str, Any], return_history: bool = False) -> Dict[str, Any]:
        K = snapshot["num_users"]
        M = snapshot["num_satellites"]

        # Smart initialization: all users start in Semantic-LEO on best channel satellite
        mode = np.full(K, 2, dtype=int)
        sat_idx = _best_satellite_per_user(snapshot)
        bw, cpu = _equal_resource_allocation(snapshot, mode, sat_idx)
        rho = _update_optimal_rho(self.cfg, snapshot, mode, sat_idx, bw)

        history = []
        eval_curr = self.env.evaluate_decision(snapshot, mode, sat_idx, rho, bw, cpu)
        history.append(eval_curr["avg_cost"])

        for it in range(self.cfg.opt.max_ao_iters):
            prev_cost = eval_curr["total_cost"]

            # Step 1: Inner alternating update of (BW, CPU) and adaptive semantic ratio rho
            for _ in range(3):
                bw, cpu = _optimize_resources_kkt(self.cfg, snapshot, mode, sat_idx, rho)
                rho = _update_optimal_rho(self.cfg, snapshot, mode, sat_idx, bw)

            # Step 2: Best-response discrete offloading mode & satellite association
            # Order users by current individual cost descending (fix bottlenecks first)
            eval_mid = self.env.evaluate_decision(snapshot, mode, sat_idx, rho, bw, cpu)
            user_order = np.argsort(-eval_mid["per_user"]["costs"])

            changed = False
            for k in user_order:
                best_total_cost = eval_mid["total_cost"]
                best_state = (int(mode[k]), int(sat_idx[k]), rho.copy(), bw.copy(), cpu.copy())

                # Candidate actions: Local (0), SemCom on any satellite (2, m), Bit on best sat (1, best_m)
                best_m = int(np.argmax(snapshot["tasks"][k].channel_gains))
                candidates = [(0, 0), (1, best_m)] + [(2, m) for m in range(M)]

                for cand_m, cand_s in candidates:
                    if cand_m == mode[k] and (cand_m == 0 or cand_s == sat_idx[k]):
                        continue
                    mode_try = mode.copy()
                    sat_try = sat_idx.copy()
                    mode_try[k] = cand_m
                    sat_try[k] = cand_s

                    bw_try, cpu_try = _optimize_resources_kkt(self.cfg, snapshot, mode_try, sat_try, rho)
                    rho_try = _update_optimal_rho(self.cfg, snapshot, mode_try, sat_try, bw_try)
                    bw_try, cpu_try = _optimize_resources_kkt(self.cfg, snapshot, mode_try, sat_try, rho_try)

                    ev_try = self.env.evaluate_decision(snapshot, mode_try, sat_try, rho_try, bw_try, cpu_try)
                    if ev_try["total_cost"] < best_total_cost - 1e-6:
                        best_total_cost = ev_try["total_cost"]
                        best_state = (cand_m, cand_s, rho_try, bw_try, cpu_try)
                        eval_mid = ev_try

                if best_state[0] != mode[k] or (best_state[0] != 0 and best_state[1] != sat_idx[k]):
                    mode[k], sat_idx[k], rho, bw, cpu = best_state
                    changed = True

            # Step 3: Final continuous refinement for this outer iteration
            bw, cpu = _optimize_resources_kkt(self.cfg, snapshot, mode, sat_idx, rho)
            rho = _update_optimal_rho(self.cfg, snapshot, mode, sat_idx, bw)
            bw, cpu = _optimize_resources_kkt(self.cfg, snapshot, mode, sat_idx, rho)

            eval_curr = self.env.evaluate_decision(snapshot, mode, sat_idx, rho, bw, cpu)
            history.append(eval_curr["avg_cost"])

            if not changed and abs(prev_cost - eval_curr["total_cost"]) < self.cfg.opt.ao_tol:
                break

        eval_curr["algorithm"] = self.name
        if return_history:
            eval_curr["convergence_history"] = history
            eval_curr["avg_rho"] = float(np.mean(rho[mode == 2])) if np.any(mode == 2) else 0.0
        return eval_curr
