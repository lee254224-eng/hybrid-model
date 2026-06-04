"""
CSV-to-FlightWindow loader for the local thrust training pipeline.

Expected CSV columns include:
- `t`
- `ang vel x`, `ang vel y`, `ang vel z`
- `quat x`, `quat y`, `quat z`, `quat w`
- `vel x`, `vel y`, `vel z`
- `pos x`, `pos y`, `pos z`
- `mot 1`, `mot 2`, `mot 3`, `mot 4`
"""

from __future__ import annotations

import glob
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from hdvio2_thrust_net import FlightWindow
except ModuleNotFoundError:
    from dataclasses import dataclass

    @dataclass
    class FlightWindow:
        t: np.ndarray
        thrust_cmd: np.ndarray
        gyro: np.ndarray
        p_W: np.ndarray
        v_W: np.ndarray
        q_WB: np.ndarray


DEFAULT_MASS = 0.752
DEFAULT_CT = 1.562522e-6


def load_csv_to_flight(
    csv_path: str,
    mass: float = DEFAULT_MASS,
    c_T: float = DEFAULT_CT,
    k_f_per_mass: Optional[float] = None,
    target_hz: int = 100,
    source_hz: Optional[int] = None,
) -> FlightWindow:
    """Load one CSV, downsample it if needed, and convert it to `FlightWindow`."""
    if k_f_per_mass is None:
        k_f_per_mass = c_T / mass
    df = pd.read_csv(csv_path)

    if source_hz is None:
        dt_src = float(df["t"].iloc[1] - df["t"].iloc[0])
        source_hz = int(round(1.0 / dt_src))
    if source_hz != target_hz:
        if source_hz % target_hz != 0:
            raise ValueError(
                f"source {source_hz} Hz is not an integer multiple of target {target_hz} Hz"
            )
        step = source_hz // target_hz
        df = df.iloc[::step].reset_index(drop=True)

    t = df["t"].to_numpy(dtype=np.float64)
    gyro = df[["ang vel x", "ang vel y", "ang vel z"]].to_numpy(dtype=np.float32)

    q_xyzw = df[["quat x", "quat y", "quat z", "quat w"]].to_numpy(dtype=np.float32)
    q_wxyz = np.stack([q_xyzw[:, 3], q_xyzw[:, 0], q_xyzw[:, 1], q_xyzw[:, 2]], axis=1)
    q_wxyz = q_wxyz / np.linalg.norm(q_wxyz, axis=1, keepdims=True)

    p_w = df[["pos x", "pos y", "pos z"]].to_numpy(dtype=np.float32)
    v_w = df[["vel x", "vel y", "vel z"]].to_numpy(dtype=np.float32)

    mot = df[["mot 1", "mot 2", "mot 3", "mot 4"]].to_numpy(dtype=np.float32)
    thrust_per_mass = k_f_per_mass * (mot**2).sum(axis=1)
    thrust_cmd = np.zeros((len(df), 3), dtype=np.float32)
    thrust_cmd[:, 2] = thrust_per_mass

    return FlightWindow(
        t=t,
        thrust_cmd=thrust_cmd,
        gyro=gyro,
        p_W=p_w,
        v_W=v_w,
        q_WB=q_wxyz,
    )


def calibrate_kf_from_hover(
    csv_paths: list[str],
    vel_thresh: float = 0.1,
    gyro_thresh: float = 0.2,
) -> float:
    """
    Estimate `k_f_per_mass` from hover-like segments.

    Heuristic:
    - low velocity
    - low angular rate
    - `body-z acceleration ~= k_f * sum(omega^2)`
    """
    numer = []
    denom = []
    for path in csv_paths:
        df = pd.read_csv(path)
        v = df[["vel x", "vel y", "vel z"]].to_numpy()
        w = df[["ang vel x", "ang vel y", "ang vel z"]].to_numpy()
        mask = (np.linalg.norm(v, axis=1) < vel_thresh) & (
            np.linalg.norm(w, axis=1) < gyro_thresh
        )
        if mask.sum() < 10:
            continue
        acc_z = df.loc[mask, "acc z"].to_numpy()
        sum_w2 = (df.loc[mask, ["mot 1", "mot 2", "mot 3", "mot 4"]].to_numpy() ** 2).sum(
            axis=1
        )
        numer.append(acc_z)
        denom.append(sum_w2)
    if not numer:
        raise RuntimeError("Could not find enough hover-like samples to calibrate k_f.")
    ratios = np.concatenate(numer) / np.concatenate(denom)
    return float(np.median(ratios))


def load_multiple_csvs(
    pattern: str,
    mass: float = DEFAULT_MASS,
    c_T: float = DEFAULT_CT,
    target_hz: int = 100,
) -> list[FlightWindow]:
    """Load multiple CSV files with shared physical parameters."""
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files match: {pattern}")

    k_f_per_mass = c_T / mass
    print(f"[physics] m={mass} kg, c_T={c_T:.4e}, k_f/m={k_f_per_mass:.4e}")

    hover_bias = _hover_consistency_check(paths, k_f_per_mass)
    print(
        f"[hover check] nominal T/m is higher than measured hover acc_z by about {hover_bias:.2%}; "
        "the residual thrust model is expected to learn this offset"
    )

    flights = []
    for path in paths:
        try:
            flights.append(load_csv_to_flight(path, mass=mass, c_T=c_T, target_hz=target_hz))
        except Exception as exc:
            print(f"  skip {path}: {exc}")
    print(f"[data] loaded {len(flights)} flight segments")
    return flights


def _hover_consistency_check(csv_paths: list[str], k_f_per_mass: float) -> float:
    """Return the average relative hover mismatch for diagnostics."""
    ratios = []
    for path in csv_paths:
        df = pd.read_csv(path)
        v = df[["vel x", "vel y", "vel z"]].to_numpy()
        w = df[["ang vel x", "ang vel y", "ang vel z"]].to_numpy()
        mask = (np.linalg.norm(v, axis=1) < 0.1) & (np.linalg.norm(w, axis=1) < 0.2)
        if mask.sum() < 10:
            continue
        sum_w2 = (df.loc[mask, ["mot 1", "mot 2", "mot 3", "mot 4"]].to_numpy() ** 2).sum(
            axis=1
        )
        thrust_over_mass = k_f_per_mass * sum_w2
        acc_z = df.loc[mask, "acc z"].to_numpy()
        ratios.append(np.mean((thrust_over_mass - acc_z) / acc_z))
    return float(np.mean(ratios)) if ratios else 0.0


if __name__ == "__main__":
    path = "/mnt/user-data/uploads/merged_2021-02-03-13-43-38_seg_1.csv"
    flight = load_csv_to_flight(path)

    print("=== FlightWindow ===")
    print(f"  len         = {len(flight.t)} samples ({flight.t[-1] - flight.t[0]:.2f} s)")
    print(f"  dt          = {flight.t[1] - flight.t[0]:.4f} s")
    print(
        f"  thrust_cmd  shape={flight.thrust_cmd.shape}  "
        f"mean_z={flight.thrust_cmd[:, 2].mean():.3f}"
    )
    print(
        f"  gyro        shape={flight.gyro.shape}  "
        f"norm mean={np.linalg.norm(flight.gyro, axis=1).mean():.3f}"
    )
    print(
        f"  p_W         shape={flight.p_W.shape}  "
        f"range x=[{flight.p_W[:, 0].min():.2f},{flight.p_W[:, 0].max():.2f}]"
    )
    print(
        f"  v_W         shape={flight.v_W.shape}  "
        f"norm max={np.linalg.norm(flight.v_W, axis=1).max():.3f}"
    )
    print(
        f"  q_WB        shape={flight.q_WB.shape}  "
        f"norm mean={np.linalg.norm(flight.q_WB, axis=1).mean():.6f}"
    )

    try:
        from hdvio2_thrust_net import ThrustTrainDataset

        print("\n=== Training pipeline example ===")
        ds = ThrustTrainDataset([flight], dt=0.01, buffer_len=5, preint_len=10)
        print(f"  dataset samples: {len(ds)}")
        sample = ds[0]
        for key, value in sample.items():
            print(f"  {key:12s}  shape={tuple(value.shape)}")
    except ModuleNotFoundError:
        print("\n(skipped training pipeline test - torch not installed)")
