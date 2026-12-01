"""
Configuration parameters for Semantic Communication-Enabled Satellite Edge Computing (SemCom-SEC)
Computation Offloading Simulation.

Parameters follow realistic Ka-band LEO satellite edge cloud network settings
(e.g., Zheng et al., IEEE JSAC 2024; Liu et al., J. Commun. 2022).
"""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class SatelliteConfig:
    """LEO Satellite constellation and onboard computing parameters."""
    num_satellites: int = 3
    orbit_altitude_km: float = 550.0          # LEO altitude (km), e.g., Starlink-like shell
    earth_radius_km: float = 6371.0
    carrier_freq_ghz: float = 20.0            # Ka-band uplink/downlink carrier frequency (GHz)
    speed_of_light: float = 3.0e8             # m/s
    sat_compute_ghz: float = 12.0             # Onboard MEC server CPU frequency per satellite (GHz)
    sat_energy_coeff: float = 1.5e-28         # Effective switched capacitance of satellite AI/MEC processor
    sat_rx_gain_dbi: float = 34.0             # Satellite spot-beam antenna receive gain (dBi)
    noise_spectral_density_dbm_hz: float = -174.0  # Thermal noise PSD (dBm/Hz)
    noise_figure_db: float = 5.0              # Receiver noise figure (dB)
    rain_attenuation_db_range: Tuple[float, float] = (0.8, 3.5)  # Dynamic atmospheric/rain fade (dB)
    elevation_deg_range: Tuple[float, float] = (25.0, 85.0)      # Ground-to-LEO elevation angle (deg)
    total_uplink_bw_mhz: float = 20.0         # Total uplink bandwidth per LEO satellite (MHz)
    cloud_rtt_ms: float = 45.0                # Backhaul RTT from LEO gateway to terrestrial cloud (ms)
    cloud_compute_ghz: float = 40.0           # Terrestrial cloud allocated CPU frequency (GHz)


@dataclass
class TerminalConfig:
    """Ground User Equipment (UE) / IoT Terminal parameters."""
    num_users: int = 12
    local_compute_ghz_range: Tuple[float, float] = (0.8, 1.8)   # Local CPU frequency (GHz)
    local_energy_coeff: float = 1.0e-27                         # Effective switched capacitance kappa_l
    tx_power_w_range: Tuple[float, float] = (0.5, 1.5)          # Uplink transmit power (W)
    tx_gain_dbi: float = 20.0                                   # Terminal phased-array antenna gain (dBi)
    sem_enc_cycles_per_bit: float = 65.0                        # Semantic encoder computational overhead (cycles/bit)
    sem_enc_base_cycles: float = 1.5e7                          # Base DNN forward pass cycles for semantic extractor


@dataclass
class TaskConfig:
    """Intelligent Task & Semantic Communication model parameters."""
    # Raw task data size D_k (Mbits), e.g., remote sensing image / UAV video frame / sensor tensor
    raw_data_mbits_range: Tuple[float, float] = (2.0, 8.0)
    # Computation intensity C_k (CPU cycles per bit for bit-level processing)
    cycles_per_bit_range: Tuple[float, float] = (400.0, 900.0)
    # Semantic processing reduction factor: task inference on extracted semantic features
    # requires fewer backend cycles than processing raw bitstreams
    sem_compute_factor: float = 0.55
    # Maximum tolerable task latency deadline T_max (seconds)
    deadline_s_range: Tuple[float, float] = (0.8, 2.2)
    # Semantic compression ratio bounds rho in [rho_min, rho_max]
    # rho = D_sem / D_raw, smaller rho = stronger semantic compression
    rho_min: float = 0.08
    rho_max: float = 0.50
    # Minimum required semantic fidelity (task accuracy / cosine similarity) Xi_min
    min_semantic_fidelity: float = 0.85


@dataclass
class OptimizationConfig:
    """Multi-objective cost weights and solver hyperparameters."""
    weight_delay: float = 0.45       # w_T: weight on normalized latency
    weight_energy: float = 0.35      # w_E: weight on normalized energy consumption
    weight_bw: float = 0.20          # w_B: weight on normalized bandwidth usage
    penalty_deadline: float = 5.0    # Penalty for violating latency deadline
    penalty_fidelity: float = 5.0    # Penalty for violating semantic fidelity constraint
    # Reference normalization constants (for dimensionless objective)
    ref_delay_s: float = 1.0
    ref_energy_j: float = 1.0
    ref_bw_mhz: float = 2.0
    # SA-JORA alternating optimization iterations
    max_ao_iters: int = 25
    ao_tol: float = 1e-4


@dataclass
class SimConfig:
    sat: SatelliteConfig = field(default_factory=SatelliteConfig)
    ue: TerminalConfig = field(default_factory=TerminalConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    opt: OptimizationConfig = field(default_factory=OptimizationConfig)
    seed: int = 42
