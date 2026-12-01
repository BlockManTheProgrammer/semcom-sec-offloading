"""
Physical-layer LEO Satellite Channel Model and Task-Oriented Semantic Communication Model.

Implements:
1. Slant range geometry from LEO orbit altitude & elevation angle.
2. Free-space path loss (FSPL) + atmospheric/rain attenuation + antenna gains -> SNR & Shannon rate.
3. Semantic fidelity (task accuracy) curve Xi(rho, gamma) as a function of semantic compression
   ratio rho and channel SNR gamma (following S-shaped logistic/exponential JSCC fidelity models
   in Xie et al., IEEE TSP 2021 and Zheng et al., IEEE JSAC 2024).
4. Semantic spectral efficiency & effective semantic transmission rate.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Any
from .config import SimConfig


def compute_slant_range_m(altitude_km: float, elevation_deg: float, earth_radius_km: float = 6371.0) -> float:
    """Compute slant range d (meters) between ground terminal and LEO satellite."""
    el_rad = np.deg2rad(elevation_deg)
    re = earth_radius_km
    h = altitude_km
    # Law of cosines on Earth-center triangle
    d_km = np.sqrt((re * np.sin(el_rad)) ** 2 + 2.0 * re * h + h ** 2) - re * np.sin(el_rad)
    return float(d_km * 1000.0)


def compute_propagation_delay_s(slant_range_m: float, c: float = 3.0e8) -> float:
    """One-way propagation delay (seconds)."""
    return slant_range_m / c


def compute_channel_gain_linear(
    slant_range_m: float,
    carrier_freq_ghz: float,
    tx_gain_dbi: float,
    rx_gain_dbi: float,
    rain_attenuation_db: float,
) -> float:
    """Compute uplink power channel gain |h|^2 (linear scale)."""
    f_hz = carrier_freq_ghz * 1e9
    c = 3.0e8
    fspl_db = 20.0 * np.log10(4.0 * np.pi * slant_range_m * f_hz / c)
    total_gain_db = tx_gain_dbi + rx_gain_dbi - fspl_db - rain_attenuation_db
    return float(10.0 ** (total_gain_db / 10.0))


def compute_snr_linear(
    tx_power_w: float,
    channel_gain_linear: float,
    bandwidth_hz: float,
    noise_psd_dbm_hz: float = -174.0,
    noise_figure_db: float = 5.0,
) -> float:
    """Compute received SNR (linear) for a given allocated bandwidth."""
    # Convert dBm/Hz to W/Hz: 10^((dBm - 30)/10)
    n0_w_hz = 10.0 ** ((noise_psd_dbm_hz + noise_figure_db - 30.0) / 10.0)
    noise_power_w = n0_w_hz * max(bandwidth_hz, 1.0)
    snr = (tx_power_w * channel_gain_linear) / noise_power_w
    return float(max(snr, 1e-9))


def shannon_rate_bps(bandwidth_hz: float, snr_linear: float) -> float:
    """Shannon uplink transmission rate in bits/s."""
    return float(bandwidth_hz * np.log2(1.0 + snr_linear))


def semantic_fidelity(rho: float, snr_db: float, task_complexity: float = 1.0) -> float:
    """
    Task-oriented semantic fidelity / inference accuracy Xi(rho, SNR_dB) in [0, 1].

    Captures two key properties of DeepJSCC / semantic communication:
    1. Compression-Fidelity tradeoff: Higher semantic retention ratio rho yields higher
       semantic completeness, with diminishing returns above rho ~ 0.25-0.35.
    2. Anti-noise cliff-free graceful degradation: Unlike traditional bit-level coding
       (which suffers a sharp cliff at low SNR), semantic communication degrades smoothly
       as SNR decreases, maintaining usable accuracy even at 0-5 dB.

    Analytical form:
        Xi(rho, gamma_dB) = Xi_max * (1 - exp(-a * rho / c)) * sigmoid(b * (gamma_dB - gamma_0))
    """
    xi_max = 0.992
    # Compression completeness term: approaches 1 rapidly as rho increases
    comp_term = 1.0 - np.exp(-12.5 * max(rho, 1e-4) / max(task_complexity, 0.5))
    # Channel robustness term (smooth sigmoid in dB, centered around -2.5 dB for DeepJSCC)
    snr_term = 1.0 / (1.0 + np.exp(-0.42 * (snr_db + 2.5)))
    return float(np.clip(xi_max * comp_term * snr_term, 0.0, 0.995))


def min_rho_for_fidelity(target_fidelity: float, snr_db: float, task_complexity: float = 1.0,
                         rho_min: float = 0.08, rho_max: float = 0.50) -> float:
    """Closed-form inverse of semantic_fidelity() to find minimal rho satisfying Xi >= target."""
    xi_max = 0.992
    snr_term = 1.0 / (1.0 + np.exp(-0.42 * (snr_db + 2.5)))
    denom = xi_max * snr_term
    if denom <= target_fidelity + 1e-6:
        return rho_max
    ratio = np.clip(target_fidelity / denom, 0.0, 0.9999)
    rho_req = - (max(task_complexity, 0.5) / 12.5) * np.log(1.0 - ratio)
    return float(np.clip(rho_req, rho_min, rho_max))


@dataclass
class TaskInstance:
    """Single ground user's intelligent computation task in a time slot."""
    user_id: int
    raw_bits: float               # D_k (bits)
    cycles_per_bit: float         # C_k (CPU cycles / bit)
    deadline_s: float             # T_k^max (s)
    local_cpu_hz: float           # f_k^loc (Hz)
    tx_power_w: float             # P_k (W)
    task_complexity: float        # Semantic complexity factor in [0.8, 1.25]
    # Channel metrics to each LEO satellite m = 0..M-1
    slant_ranges_m: np.ndarray
    prop_delays_s: np.ndarray
    channel_gains: np.ndarray
    elevations_deg: np.ndarray


class SemComSECEnvironment:
    """
    Satellite-Borne Edge Cloud Network environment for Semantic Computation Offloading.
    Generates realistic multi-user, multi-LEO snapshots and evaluates offloading decisions.
    """

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

    def reset_seed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def generate_snapshot(self, num_users: int = None, bw_mhz: float = None,
                          rain_scale: float = 1.0, raw_mbits_scale: float = 1.0) -> Dict[str, Any]:
        """Generate a network snapshot of K users and M LEO satellites."""
        K = num_users if num_users is not None else self.cfg.ue.num_users
        M = self.cfg.sat.num_satellites
        B_total_hz = (bw_mhz if bw_mhz is not None else self.cfg.sat.total_uplink_bw_mhz) * 1e6

        tasks = []
        for k in range(K):
            raw_mbits = self.rng.uniform(*self.cfg.task.raw_data_mbits_range) * raw_mbits_scale
            raw_bits = raw_mbits * 1e6
            cpb = self.rng.uniform(*self.cfg.task.cycles_per_bit_range)
            deadline_s = self.rng.uniform(*self.cfg.task.deadline_s_range)
            local_ghz = self.rng.uniform(*self.cfg.ue.local_compute_ghz_range)
            tx_power = self.rng.uniform(*self.cfg.ue.tx_power_w_range)
            complexity = self.rng.uniform(0.85, 1.20)

            elevations = self.rng.uniform(*self.cfg.sat.elevation_deg_range, size=M)
            # Ensure at least one satellite has a good elevation angle (>45 deg)
            elevations[self.rng.integers(0, M)] = self.rng.uniform(50.0, 85.0)
            rain_db = self.rng.uniform(*self.cfg.sat.rain_attenuation_db_range, size=M) * rain_scale

            slant_ranges = np.array([
                compute_slant_range_m(self.cfg.sat.orbit_altitude_km, el, self.cfg.sat.earth_radius_km)
                for el in elevations
            ])
            prop_delays = np.array([
                compute_propagation_delay_s(d, self.cfg.sat.speed_of_light) for d in slant_ranges
            ])
            gains = np.array([
                compute_channel_gain_linear(
                    slant_ranges[m],
                    self.cfg.sat.carrier_freq_ghz,
                    self.cfg.ue.tx_gain_dbi,
                    self.cfg.sat.sat_rx_gain_dbi,
                    rain_db[m],
                )
                for m in range(M)
            ])

            tasks.append(TaskInstance(
                user_id=k,
                raw_bits=raw_bits,
                cycles_per_bit=cpb,
                deadline_s=deadline_s,
                local_cpu_hz=local_ghz * 1e9,
                tx_power_w=tx_power,
                task_complexity=complexity,
                slant_ranges_m=slant_ranges,
                prop_delays_s=prop_delays,
                channel_gains=gains,
                elevations_deg=elevations,
            ))

        return {
            "tasks": tasks,
            "num_users": K,
            "num_satellites": M,
            "sat_bw_hz": np.full(M, B_total_hz),
            "sat_cpu_hz": np.full(M, self.cfg.sat.sat_compute_ghz * 1e9),
        }

    def evaluate_decision(
        self,
        snapshot: Dict[str, Any],
        mode: np.ndarray,
        sat_idx: np.ndarray,
        rho: np.ndarray,
        bw_alloc_hz: np.ndarray,
        cpu_alloc_hz: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Evaluate a joint offloading & resource allocation decision.

        Decision variables per user k in {0..K-1}:
        - mode[k]:
            0 = Local execution (bit-level on UE)
            1 = Bit-level Satellite Edge offloading (traditional Shannon transmission)
            2 = Semantic-level Satellite Edge offloading (SemCom encoder on UE + LEO inference)
        - sat_idx[k]: Assigned LEO satellite index m in {0..M-1} (used if mode[k] in {1, 2})
        - rho[k]: Semantic compression ratio in [rho_min, rho_max] (used if mode[k] == 2)
        - bw_alloc_hz[k]: Allocated uplink bandwidth (Hz) (used if mode[k] in {1, 2})
        - cpu_alloc_hz[k]: Allocated satellite CPU frequency (Hz) (used if mode[k] in {1, 2})
        """
        tasks = snapshot["tasks"]
        K = len(tasks)
        opt = self.cfg.opt
        ue_cfg = self.cfg.ue
        sat_cfg = self.cfg.sat
        task_cfg = self.cfg.task

        delays = np.zeros(K)
        energies = np.zeros(K)
        bws_mhz = np.zeros(K)
        fidelities = np.zeros(K)
        tx_bits = np.zeros(K)
        deadline_met = np.zeros(K, dtype=bool)
        fidelity_met = np.zeros(K, dtype=bool)
        costs = np.zeros(K)

        for k, t in enumerate(tasks):
            m_k = int(mode[k])
            if m_k == 0:
                # Local computation
                total_cycles = t.raw_bits * t.cycles_per_bit
                t_loc = total_cycles / t.local_cpu_hz
                e_loc = ue_cfg.local_energy_coeff * (t.local_cpu_hz ** 2) * total_cycles
                delays[k] = t_loc
                energies[k] = e_loc
                bws_mhz[k] = 0.0
                fidelities[k] = 0.995
                tx_bits[k] = 0.0
            else:
                s = int(sat_idx[k])
                bw_k = max(float(bw_alloc_hz[k]), 1e4)
                f_sat_k = max(float(cpu_alloc_hz[k]), 1e7)

                snr_lin = compute_snr_linear(
                    t.tx_power_w,
                    t.channel_gains[s],
                    bw_k,
                    sat_cfg.noise_spectral_density_dbm_hz,
                    sat_cfg.noise_figure_db,
                )
                snr_db = 10.0 * np.log10(snr_lin)
                rate_bps = shannon_rate_bps(bw_k, snr_lin)
                t_prop = 2.0 * t.prop_delays_s[s]  # round-trip propagation (result is small)

                if m_k == 1:
                    # Traditional Bit-Level Offloading
                    bits_sent = t.raw_bits
                    t_tx = bits_sent / rate_bps
                    sat_cycles = t.raw_bits * t.cycles_per_bit
                    t_comp = sat_cycles / f_sat_k
                    e_tx = t.tx_power_w * t_tx
                    e_sat = sat_cfg.sat_energy_coeff * (f_sat_k ** 2) * sat_cycles

                    delays[k] = t_tx + t_prop + t_comp
                    energies[k] = e_tx + 0.35 * e_sat  # weighted terminal + onboard satellite energy
                    bws_mhz[k] = bw_k / 1e6
                    # Traditional bit-level coding suffers cliff effect if SNR < 3 dB
                    fidelities[k] = 0.990 if snr_db >= 3.0 else float(0.990 * (1.0 / (1.0 + np.exp(-2.5 * (snr_db - 2.0)))))
                    tx_bits[k] = bits_sent
                else:
                    # Semantic-Level Satellite Edge Offloading (mode == 2)
                    rho_k = float(np.clip(rho[k], task_cfg.rho_min, task_cfg.rho_max))
                    # 1. Local semantic encoding
                    enc_cycles = ue_cfg.sem_enc_base_cycles + ue_cfg.sem_enc_cycles_per_bit * t.raw_bits
                    t_enc = enc_cycles / t.local_cpu_hz
                    e_enc = ue_cfg.local_energy_coeff * (t.local_cpu_hz ** 2) * enc_cycles

                    # 2. Compressed semantic feature uplink transmission
                    bits_sent = rho_k * t.raw_bits
                    t_tx = bits_sent / rate_bps
                    e_tx = t.tx_power_w * t_tx

                    # 3. Satellite-borne semantic decoding & task inference
                    sat_cycles = task_cfg.sem_compute_factor * t.raw_bits * t.cycles_per_bit
                    t_comp = sat_cycles / f_sat_k
                    e_sat = sat_cfg.sat_energy_coeff * (f_sat_k ** 2) * sat_cycles

                    delays[k] = t_enc + t_tx + t_prop + t_comp
                    energies[k] = e_enc + e_tx + 0.35 * e_sat
                    bws_mhz[k] = bw_k / 1e6
                    fidelities[k] = semantic_fidelity(rho_k, snr_db, t.task_complexity)
                    tx_bits[k] = bits_sent

            deadline_met[k] = delays[k] <= t.deadline_s
            fidelity_met[k] = fidelities[k] >= task_cfg.min_semantic_fidelity

            pen_t = opt.penalty_deadline * max(0.0, (delays[k] - t.deadline_s) / t.deadline_s)
            pen_f = opt.penalty_fidelity * max(0.0, (task_cfg.min_semantic_fidelity - fidelities[k]) / task_cfg.min_semantic_fidelity)
            costs[k] = (
                opt.weight_delay * (delays[k] / opt.ref_delay_s)
                + opt.weight_energy * (energies[k] / opt.ref_energy_j)
                + opt.weight_bw * (bws_mhz[k] / opt.ref_bw_mhz)
                + pen_t
                + pen_f
            )

        total_raw_bits = sum(t.raw_bits for t in tasks)
        return {
            "avg_delay_s": float(np.mean(delays)),
            "avg_energy_j": float(np.mean(energies)),
            "total_bw_mhz": float(np.sum(bws_mhz)),
            "avg_bw_mhz": float(np.mean(bws_mhz)),
            "avg_fidelity": float(np.mean(fidelities)),
            "deadline_rate": float(np.mean(deadline_met)),
            "fidelity_rate": float(np.mean(fidelity_met)),
            "success_rate": float(np.mean(deadline_met & fidelity_met)),
            "total_cost": float(np.sum(costs)),
            "avg_cost": float(np.mean(costs)),
            "tx_reduction_pct": float(100.0 * (1.0 - np.sum(tx_bits) / max(total_raw_bits, 1.0))),
            "mode_counts": {
                "local": int(np.sum(mode == 0)),
                "bit_sat": int(np.sum(mode == 1)),
                "sem_sat": int(np.sum(mode == 2)),
            },
            "per_user": {
                "delays": delays,
                "energies": energies,
                "bws_mhz": bws_mhz,
                "fidelities": fidelities,
                "costs": costs,
            },
        }
