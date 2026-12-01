"""
Main Experiment Runner for Semantic Communication-Enabled Satellite Edge Computing (SemCom-SEC)
Computation Offloading Research.

Runs 4 comprehensive Monte Carlo simulation experiments:
  Exp 1: Convergence analysis of SA-JORA over alternating optimization iterations.
  Exp 2: Scalability vs. number of ground users K in {6, 9, 12, 15, 18, 21}.
  Exp 3: Bandwidth sensitivity vs. per-satellite uplink bandwidth B in {5, 10, 15, 20, 25, 30} MHz.
  Exp 4: Channel / Rain-fade robustness vs. atmospheric attenuation multiplier in {0.5, 1.0, 2.0, 3.0, 4.0}.

Saves structured JSON & CSV results into results/.
"""

import json
import os
import time
import numpy as np
import pandas as pd

from .config import SimConfig
from .channel_semantic import SemComSECEnvironment, semantic_fidelity
from .algorithms import (
    LocalOnlySolver,
    BitSatEqualSolver,
    BitSatOptSolver,
    SemFixedEqualSolver,
    SAJORASolver,
)


def build_solvers(env: SemComSECEnvironment):
    return [
        LocalOnlySolver(env),
        BitSatEqualSolver(env),
        BitSatOptSolver(env),
        SemFixedEqualSolver(env, fixed_rho=0.25),
        SAJORASolver(env),
    ]


def evaluate_monte_carlo(
    cfg: SimConfig,
    num_trials: int,
    num_users: int,
    bw_mhz: float,
    rain_scale: float = 1.0,
    seed_offset: int = 0,
):
    env = SemComSECEnvironment(cfg)
    solvers = build_solvers(env)
    agg = {s.name: [] for s in solvers}

    for trial in range(num_trials):
        env.reset_seed(cfg.seed + seed_offset + trial * 97)
        snap = env.generate_snapshot(
            num_users=num_users,
            bw_mhz=bw_mhz,
            rain_scale=rain_scale,
        )
        for s in solvers:
            res = s.solve(snap)
            agg[s.name].append({
                "avg_delay_s": res["avg_delay_s"],
                "avg_energy_j": res["avg_energy_j"],
                "total_bw_mhz": res["total_bw_mhz"],
                "avg_bw_mhz": res["avg_bw_mhz"],
                "avg_fidelity": res["avg_fidelity"],
                "deadline_rate": res["deadline_rate"],
                "fidelity_rate": res["fidelity_rate"],
                "success_rate": res["success_rate"],
                "avg_cost": res["avg_cost"],
                "tx_reduction_pct": res["tx_reduction_pct"],
                "local_cnt": res["mode_counts"]["local"],
                "bit_cnt": res["mode_counts"]["bit_sat"],
                "sem_cnt": res["mode_counts"]["sem_sat"],
            })

    summary = {}
    for name, rows in agg.items():
        df = pd.DataFrame(rows)
        summary[name] = {col: float(df[col].mean()) for col in df.columns}
    return summary


def run_all_experiments(output_dir: str = "results", num_trials: int = 20):
    os.makedirs(output_dir, exist_ok=True)
    cfg = SimConfig()
    t0 = time.time()

    # ---------------------------------------------------------
    # Exp 0: Semantic Fidelity Curve data (for theoretical plot)
    # ---------------------------------------------------------
    snr_grid = np.linspace(-5.0, 20.0, 51)
    rho_values = [0.10, 0.18, 0.25, 0.40]
    fidelity_curves = {
        f"rho={r:.2f}": [semantic_fidelity(r, float(snr), 1.0) for snr in snr_grid]
        for r in rho_values
    }
    # Traditional bit-level reference curve (cliff around 3 dB)
    fidelity_curves["Bit-Level"] = [
        0.990 if snr >= 3.0 else float(0.990 / (1.0 + np.exp(-2.5 * (snr - 2.0))))
        for snr in snr_grid
    ]

    # ---------------------------------------------------------
    # Exp 1: Convergence of SA-JORA across 3 load settings
    # ---------------------------------------------------------
    print("[1/4] Running Exp 1: SA-JORA Convergence Analysis...")
    convergence_data = {}
    for K_val in [9, 12, 18]:
        env = SemComSECEnvironment(cfg)
        solver = SAJORASolver(env)
        max_len = 10
        curves = []
        for trial in range(num_trials):
            env.reset_seed(cfg.seed + 1000 + trial * 31 + K_val)
            snap = env.generate_snapshot(num_users=K_val, bw_mhz=20.0)
            res = solver.solve(snap, return_history=True)
            hist = res["convergence_history"]
            # Pad with final converged value for averaging
            if len(hist) < max_len:
                hist = hist + [hist[-1]] * (max_len - len(hist))
            curves.append(hist[:max_len])
        convergence_data[f"K={K_val}"] = np.mean(curves, axis=0).tolist()

    # ---------------------------------------------------------
    # Exp 2: Varying Number of Ground Users K
    # ---------------------------------------------------------
    print("[2/4] Running Exp 2: Varying Number of Ground Users K...")
    user_counts = [6, 9, 12, 15, 18, 21]
    exp_users = {}
    for idx, K_val in enumerate(user_counts):
        exp_users[str(K_val)] = evaluate_monte_carlo(
            cfg, num_trials=num_trials, num_users=K_val, bw_mhz=20.0, seed_offset=2000 + idx * 500
        )

    # ---------------------------------------------------------
    # Exp 3: Varying Per-Satellite Uplink Bandwidth B (MHz)
    # ---------------------------------------------------------
    print("[3/4] Running Exp 3: Varying Satellite Uplink Bandwidth B...")
    bw_list = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    exp_bw = {}
    for idx, bw_val in enumerate(bw_list):
        exp_bw[str(int(bw_val))] = evaluate_monte_carlo(
            cfg, num_trials=num_trials, num_users=12, bw_mhz=bw_val, seed_offset=5000 + idx * 500
        )

    # ---------------------------------------------------------
    # Exp 4: Varying Rain Attenuation / Channel Harshness
    # ---------------------------------------------------------
    print("[4/4] Running Exp 4: Varying Rain Attenuation (Channel Harshness)...")
    rain_scales = [0.5, 1.0, 2.0, 3.0, 4.0]
    exp_rain = {}
    for idx, rs in enumerate(rain_scales):
        exp_rain[f"{rs:.1f}"] = evaluate_monte_carlo(
            cfg, num_trials=num_trials, num_users=12, bw_mhz=15.0, rain_scale=rs, seed_offset=8000 + idx * 500
        )

    all_results = {
        "meta": {
            "num_trials": num_trials,
            "elapsed_s": round(time.time() - t0, 2),
            "default_K": 12,
            "default_BW_MHz": 20.0,
            "num_satellites": cfg.sat.num_satellites,
            "orbit_altitude_km": cfg.sat.orbit_altitude_km,
            "carrier_freq_ghz": cfg.sat.carrier_freq_ghz,
        },
        "fidelity_curves": {
            "snr_db": snr_grid.tolist(),
            "curves": fidelity_curves,
        },
        "exp1_convergence": convergence_data,
        "exp2_users": exp_users,
        "exp3_bandwidth": exp_bw,
        "exp4_rain": exp_rain,
    }

    json_path = os.path.join(output_dir, "experiment_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Also export a clean summary CSV for the default scenario (K=12, B=20 MHz)
    default_rows = []
    for algo, metrics in exp_users["12"].items():
        row = {"Algorithm": algo}
        row.update(metrics)
        default_rows.append(row)
    csv_path = os.path.join(output_dir, "summary_default_K12_B20.csv")
    pd.DataFrame(default_rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"Done in {all_results['meta']['elapsed_s']}s. Saved to {json_path} and {csv_path}.")
    return all_results


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    run_all_experiments(output_dir=os.path.join(base_dir, "results"), num_trials=15)
