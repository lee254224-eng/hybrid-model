"""
Evaluate the residual torque TCN against CSV data.

Outputs:
- torque curves: ground truth vs nominal torque vs TCN prediction
- residual curves: predicted residual vs ground-truth residual
- scatter plots: ground truth torque vs predicted torque
- aggregate RMSE summary
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

DEFAULT_MASS = 0.752
DEFAULT_CT = 1.562522e-6
DEFAULT_CTAU = 1.909e-8


@dataclass
class QuadParams:
    mass: float = DEFAULT_MASS
    thrust_coeffs: np.ndarray = None
    torque_coeffs: np.ndarray = None
    inertia_diag: np.ndarray = None
    r_mot1: np.ndarray = None
    r_mot2: np.ndarray = None
    r_mot3: np.ndarray = None
    r_mot4: np.ndarray = None

    def __post_init__(self):
        if self.thrust_coeffs is None:
            self.thrust_coeffs = np.array([DEFAULT_CT] * 4, dtype=np.float32)
        if self.torque_coeffs is None:
            self.torque_coeffs = np.array([DEFAULT_CTAU] * 4, dtype=np.float32)
        if self.inertia_diag is None:
            self.inertia_diag = np.array([0.0025, 0.0021, 0.0043], dtype=np.float32)
        if self.r_mot1 is None:
            self.r_mot1 = np.array([0.078, -0.100, 0.027], dtype=np.float32)
        if self.r_mot2 is None:
            self.r_mot2 = np.array([0.078, 0.100, 0.027], dtype=np.float32)
        if self.r_mot3 is None:
            self.r_mot3 = np.array([-0.078, 0.100, 0.027], dtype=np.float32)
        if self.r_mot4 is None:
            self.r_mot4 = np.array([-0.078, -0.100, 0.027], dtype=np.float32)


def compute_nominal_torque(mot: np.ndarray, params: QuadParams) -> np.ndarray:
    t_len = len(mot)
    omega2 = mot**2

    thrust = np.zeros((t_len, 4), dtype=np.float32)
    for i in range(4):
        thrust[:, i] = params.thrust_coeffs[i] * omega2[:, i]

    tau_z = np.zeros((t_len, 4), dtype=np.float32)
    for i in range(4):
        tau_z[:, i] = params.torque_coeffs[i] * omega2[:, i]

    torque = np.zeros((t_len, 3), dtype=np.float32)
    torque[:, 2] += tau_z[:, 2] + tau_z[:, 3] - tau_z[:, 0] - tau_z[:, 1]

    for i, r in enumerate([params.r_mot1, params.r_mot2, params.r_mot3, params.r_mot4]):
        torque[:, 0] += r[1] * thrust[:, i]
        torque[:, 1] += -r[0] * thrust[:, i]

    return torque

CSV_USECOLS = [0, 4, 5, 6, 14, 15, 16, 20, 21, 22, 23, 32, 33, 34, 38, 39, 40]
CSV_HEADER = [
    "t",
    "ang vel x",
    "ang vel y",
    "ang vel z",
    "vel x",
    "vel y",
    "vel z",
    "mot 1",
    "mot 2",
    "mot 3",
    "mot 4",
    "bem_mx",
    "bem_my",
    "bem_mz",
    "res_mx",
    "res_my",
    "res_mz",
]
TORQUE_SIGNAL_COLS = [
    "t",
    "ang vel x",
    "ang vel y",
    "ang vel z",
    "vel x",
    "vel y",
    "vel z",
    "mot 1",
    "mot 2",
    "mot 3",
    "mot 4",
]
TORQUE_LABEL_COLS = ["bem_mx", "bem_my", "bem_mz", "res_mx", "res_my", "res_mz"]


def load_eval_csv(path: str, params: QuadParams, target_hz: int = 100) -> dict:
    df_named = pd.read_csv(path)
    if set(CSV_HEADER).issubset(df_named.columns):
        df = df_named[CSV_HEADER].copy()
        has_labels = True
    elif set(TORQUE_SIGNAL_COLS).issubset(df_named.columns):
        df = df_named[TORQUE_SIGNAL_COLS].copy()
        has_labels = False
    else:
        try:
            df = pd.read_csv(path, header=None, usecols=CSV_USECOLS)
            df.columns = CSV_HEADER
            has_labels = True
        except ValueError as exc:
            missing = sorted(set(TORQUE_SIGNAL_COLS) - set(df_named.columns))
            raise ValueError(
                f"{path} does not contain torque prediction columns: {missing}"
            ) from exc
    dt_src = float(df["t"].iloc[1] - df["t"].iloc[0])
    source_hz = int(round(1.0 / dt_src))
    if source_hz % target_hz != 0:
        raise ValueError(f"source {source_hz} is not an integer multiple of target {target_hz}")
    step = source_hz // target_hz
    df = df.iloc[::step].reset_index(drop=True)

    t = df["t"].to_numpy(dtype=np.float64)
    mot = df[["mot 1", "mot 2", "mot 3", "mot 4"]].to_numpy(dtype=np.float32)
    gyro = df[["ang vel x", "ang vel y", "ang vel z"]].to_numpy(dtype=np.float32)
    vel_W = df[["vel x", "vel y", "vel z"]].to_numpy(dtype=np.float32)
    vnorm = np.linalg.norm(vel_W, axis=1)

    tau_nom = compute_nominal_torque(mot, params)
    tau_true = None
    tau_res_gt = None
    if has_labels:
        tau_bem = df[["bem_mx", "bem_my", "bem_mz"]].to_numpy(dtype=np.float32)
        tau_res_bem = df[["res_mx", "res_my", "res_mz"]].to_numpy(dtype=np.float32)
        tau_true = tau_bem + tau_res_bem
        tau_res_gt = tau_true - tau_nom

    return {
        "path": path,
        "t": t,
        "mot": mot,
        "gyro": gyro,
        "vnorm": vnorm,
        "tau_true": tau_true,
        "tau_nom": tau_nom,
        "tau_res_gt": tau_res_gt,
    }


def run_tcn(
    onnx_path: str,
    mot: np.ndarray,
    gyro: np.ndarray,
    params: QuadParams,
    buffer_len: int = 10,
) -> np.ndarray:
    """Return residual torque with shape (T, 3) in Nm."""
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    in_shape = sess.get_inputs()[0].shape
    print(f"[onnx] input {in_shape}, output {sess.get_outputs()[0].shape}")

    tau_nom = compute_nominal_torque(mot, params)
    features = np.concatenate([gyro, tau_nom], axis=1).astype(np.float32)

    T = len(features)
    tau_res_pred = np.zeros((T, 3), dtype=np.float32)
    valid = [features[i - buffer_len + 1 : i + 1].T for i in range(buffer_len - 1, T)]
    if not valid:
        return tau_res_pred
    batch = np.stack(valid, axis=0)

    fixed_batch_1 = isinstance(in_shape[0], int) and in_shape[0] == 1
    if fixed_batch_1:
        outs = [sess.run(None, {in_name: batch[i : i + 1]})[0] for i in range(len(batch))]
    else:
        outs = [
            sess.run(None, {in_name: batch[i : i + 2048]})[0]
            for i in range(0, len(batch), 2048)
        ]
    tau_res_pred[buffer_len - 1 :] = np.concatenate(outs, axis=0)
    return tau_res_pred


def _load_torch_model(pt_path: str, device: torch.device):
    import torch
    from neurobem.hdvio2_torque_net_flu import TorqueResidualTCN

    ckpt = torch.load(pt_path, map_location=device)
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    channels = ckpt.get("channels") if isinstance(ckpt, dict) else None
    if channels is None:
        channels = (32, 32, 32, 64, 64) if not ckpt_args.get("full_model", False) else (
            64,
            64,
            64,
            64,
            128,
            128,
            128,
        )

    model = TorqueResidualTCN(
        in_channels=6,
        num_channels=tuple(channels),
        kernel_size=2,
        dropout=0.0,
    ).to(device)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model, ckpt_args


def run_tcn_pt(
    pt_path: str,
    mot: np.ndarray,
    gyro: np.ndarray,
    params: QuadParams,
    buffer_len: int = 10,
    device_name: str | None = None,
) -> np.ndarray:
    """Return residual torque with shape (T, 3) in Nm from a PyTorch checkpoint."""
    import torch

    device = torch.device(
        device_name if device_name else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, ckpt_args = _load_torch_model(pt_path, device)
    model_buffer_len = ckpt_args.get("buffer_len")
    if model_buffer_len is not None and int(model_buffer_len) != buffer_len:
        print(f"[pt] override buffer_len: cli={buffer_len} -> checkpoint={model_buffer_len}")
        buffer_len = int(model_buffer_len)
    print(f"[pt] loaded {pt_path} on {device}; buffer_len={buffer_len}")

    tau_nom = compute_nominal_torque(mot, params)
    features = np.concatenate([gyro, tau_nom], axis=1).astype(np.float32)

    T = len(features)
    tau_res_pred = np.zeros((T, 3), dtype=np.float32)
    valid = [features[i - buffer_len + 1 : i + 1].T for i in range(buffer_len - 1, T)]
    if not valid:
        return tau_res_pred
    batch = np.stack(valid, axis=0)

    outs = []
    with torch.no_grad():
        for start in range(0, len(batch), 2048):
            x = torch.from_numpy(batch[start : start + 2048]).to(device)
            outs.append(model(x).detach().cpu().numpy())
    tau_res_pred[buffer_len - 1 :] = np.concatenate(outs, axis=0)
    return tau_res_pred


def compute_metrics(pred: np.ndarray, true: np.ndarray, label: str) -> dict:
    err = pred - true
    rmse_ax = np.sqrt((err**2).mean(axis=0))
    return {
        "label": label,
        "rmse_x": float(rmse_ax[0]),
        "rmse_y": float(rmse_ax[1]),
        "rmse_z": float(rmse_ax[2]),
        "rmse_xy": float(np.sqrt((err[:, :2] ** 2).mean())),
        "rmse_total": float(np.sqrt((err**2).mean())),
    }


def print_table(results: list[dict]):
    print(
        f"\n{'Method':<45} {'Mx[Nm]':>10} {'My[Nm]':>10} {'Mz[Nm]':>10} "
        f"{'Mxy[Nm]':>10} {'M[Nm]':>10}"
    )
    print("-" * 100)
    for r in results:
        print(
            f"{r['label']:<45} {r['rmse_x']:>10.6f} {r['rmse_y']:>10.6f} "
            f"{r['rmse_z']:>10.6f} {r['rmse_xy']:>10.6f} {r['rmse_total']:>10.6f}"
        )


def save_total_rmse(out_dir: str, aggregate: list[dict]) -> str:
    rmse_summary = {
        "methods": [
            {
                "label": item["label"],
                "rmse_x": item["rmse_x"],
                "rmse_y": item["rmse_y"],
                "rmse_z": item["rmse_z"],
                "rmse_xy": item["rmse_xy"],
                "rmse_total": item["rmse_total"],
            }
            for item in aggregate
        ]
    }
    out_path = os.path.join(out_dir, "total_rmse.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rmse_summary, f, indent=2, ensure_ascii=False)
    return out_path


def plot_torques(data, tau_tcn, out_png):
    t = data["t"]
    tau_true = data["tau_true"]
    tau_nom = data["tau_nom"]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for k, ax_name in enumerate(["x", "y", "z"]):
        ax = axes[k]
        if tau_true is not None:
            ax.plot(t, tau_true[:, k], "k-", lw=1.5, label="Ground truth")
        ax.plot(t, tau_nom[:, k], "C7--", lw=1.0, alpha=0.7, label="Nominal")
        if tau_tcn is not None:
            ax.plot(t, tau_tcn[:, k], "C3--", lw=1.0, label="TCN")
        ax.set_ylabel(f"tau_{ax_name} [Nm]")
        ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("time [s]")
    axes[0].set_title("Torque comparison", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_png, dpi=110)
    plt.close()
    print(f"[eval-torque][plot] {out_png}")


def plot_residuals(data, tau_res_pred, out_png):
    t = data["t"]
    gt = data["tau_res_gt"]

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    for k, ax_name in enumerate(["x", "y", "z"]):
        ax = axes[k]
        if gt is not None:
            ax.plot(t, gt[:, k], "k-", lw=1.2, label="Ground-truth residual")
        if tau_res_pred is not None:
            ax.plot(t, tau_res_pred[:, k], "C3--", lw=1.0, label="Predicted residual")
        ax.axhline(0, color="gray", lw=0.3, ls=":")
        ax.set_ylabel(f"tau_res_{ax_name} [Nm]")
        ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("time [s]")
    axes[0].set_title(f"Residual comparison - {os.path.basename(data['path'])}", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_png, dpi=110)
    plt.close()
    print(f"[eval-torque][plot] {out_png}")


def plot_scatter(data, tau_tcn, out_png):
    tau_true = data["tau_true"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for k, ax_name in enumerate(["x", "y", "z"]):
        ax = axes[k]
        ax.scatter(tau_true[:, k], tau_tcn[:, k], s=3, alpha=0.3, color="C3")
        lo = min(tau_true[:, k].min(), tau_tcn[:, k].min())
        hi = max(tau_true[:, k].max(), tau_tcn[:, k].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.7, label="y=x")
        ax.set_xlabel(f"true tau_{ax_name} [Nm]")
        ax.set_ylabel(f"pred tau_{ax_name} [Nm]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle(f"Torque scatter - {os.path.basename(data['path'])}", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_png, dpi=110)
    plt.close()
    print(f"[eval-torque][plot] {out_png}")


def save_predictions(data, tau_tcn, tau_res_pred, out_csv):
    if tau_tcn is None or tau_res_pred is None:
        return None
    out = pd.DataFrame(
        {
            "t": data["t"],
            "tau_nom_x": data["tau_nom"][:, 0],
            "tau_nom_y": data["tau_nom"][:, 1],
            "tau_nom_z": data["tau_nom"][:, 2],
            "tau_res_pred_x": tau_res_pred[:, 0],
            "tau_res_pred_y": tau_res_pred[:, 1],
            "tau_res_pred_z": tau_res_pred[:, 2],
            "tau_pred_x": tau_tcn[:, 0],
            "tau_pred_y": tau_tcn[:, 1],
            "tau_pred_z": tau_tcn[:, 2],
        }
    )
    if data["tau_true"] is not None:
        out["tau_true_x"] = data["tau_true"][:, 0]
        out["tau_true_y"] = data["tau_true"][:, 1]
        out["tau_true_z"] = data["tau_true"][:, 2]
    out.to_csv(out_csv, index=False)
    print(f"[eval-torque][pred] {out_csv}")
    return out_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, default=None)
    parser.add_argument("--pt", type=str, default=None, help="PyTorch .pt checkpoint to evaluate")
    parser.add_argument("--data-glob", type=str, default=r"./datasets/test/*.csv")
    parser.add_argument("--mass", type=float, default=DEFAULT_MASS)
    parser.add_argument("--c-T", type=float, default=DEFAULT_CT)
    parser.add_argument("--c-tau", type=float, default=DEFAULT_CTAU)
    parser.add_argument("--buffer-len", type=int, default=10)
    parser.add_argument("--device", type=str, default=None, help="torch device for --pt, e.g. cpu or cuda")
    parser.add_argument("--out-dir", type=str, default="./results/eval/torque")
    args = parser.parse_args()
    if args.onnx and args.pt:
        raise ValueError("Please pass only one model format: --onnx or --pt")

    params = QuadParams(
        mass=args.mass,
        thrust_coeffs=np.array([args.c_T] * 4, dtype=np.float32),
        torque_coeffs=np.array([args.c_tau] * 4, dtype=np.float32),
    )

    os.makedirs(args.out_dir, exist_ok=True)
    paths = sorted(glob.glob(args.data_glob))
    if not paths:
        raise FileNotFoundError(f"No data matching {args.data_glob}")
    print(f"[eval-torque][data] {len(paths)} files matched")

    all_tau_true, all_tau_nom, all_tau_tcn, all_vnorm = [], [], [], []
    per_file_results = []

    for p in paths:
        print(f"\n=== {os.path.basename(p)} ===")
        data = load_eval_csv(p, params)
        print(
            f"  {data['t'][-1] - data['t'][0]:.1f}s, {len(data['t'])} samples, "
            f"vmax={data['vnorm'].max():.2f} m/s"
        )

        tau_true = data["tau_true"]
        tau_nom = data["tau_nom"]

        res_file = []
        if tau_true is not None:
            m_nom = compute_metrics(tau_nom, tau_true, "Nominal torque")
            res_file.append(m_nom)
        else:
            print("  torque labels not found; prediction-only mode")

        tau_tcn, tau_res_pred = None, None
        if args.onnx is not None:
            tau_res_pred = run_tcn(args.onnx, data["mot"], data["gyro"], params, buffer_len=args.buffer_len)
            tau_tcn = tau_nom + tau_res_pred
            if tau_true is not None:
                m_tcn = compute_metrics(tau_tcn, tau_true, "TCN prediction")
                res_file.append(m_tcn)
        elif args.pt is not None:
            tau_res_pred = run_tcn_pt(
                args.pt,
                data["mot"],
                data["gyro"],
                params,
                buffer_len=args.buffer_len,
                device_name=args.device,
            )
            tau_tcn = tau_nom + tau_res_pred
            if tau_true is not None:
                m_tcn = compute_metrics(tau_tcn, tau_true, "TCN prediction")
                res_file.append(m_tcn)

        name = os.path.splitext(os.path.basename(p))[0]
        plot_torques(data, tau_tcn, os.path.join(args.out_dir, f"{name}_torques.png"))
        plot_residuals(data, tau_res_pred, os.path.join(args.out_dir, f"{name}_residuals.png"))
        save_predictions(data, tau_tcn, tau_res_pred, os.path.join(args.out_dir, f"{name}_predictions.csv"))
        if tau_tcn is not None and tau_true is not None:
            plot_scatter(data, tau_tcn, os.path.join(args.out_dir, f"{name}_scatter.png"))

        if tau_true is not None:
            all_tau_true.append(tau_true)
            all_tau_nom.append(tau_nom)
            if tau_tcn is not None:
                all_tau_tcn.append(tau_tcn)
        all_vnorm.append(data["vnorm"])
        if res_file:
            print_table(res_file)
        per_file_results.append((p, res_file))

    print("\n" + "=" * 100)
    print("[eval-torque] Aggregate results")
    print("=" * 100)
    agg = []
    if all_tau_true:
        tau_true_all = np.concatenate(all_tau_true)
        tau_nom_all = np.concatenate(all_tau_nom)
        agg = [compute_metrics(tau_nom_all, tau_true_all, "Nominal torque")]
    if (args.onnx or args.pt) and all_tau_true:
        tau_tcn_all = np.concatenate(all_tau_tcn)
        agg.append(compute_metrics(tau_tcn_all, tau_true_all, "TCN prediction"))

        vnorm_all = np.concatenate(all_vnorm)
        print_table(agg)
        print("\nBy speed bucket:")
        print(f"{'Speed':<12} {'Samples':>6} {'Nominal[Nm]':>12} {'TCN[Nm]':>12}")
        print("-" * 44)
        for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 100)]:
            mask = (vnorm_all >= lo) & (vnorm_all < hi)
            if mask.sum() < 10:
                continue
            rn = np.sqrt(((tau_nom_all[mask] - tau_true_all[mask]) ** 2).mean())
            rt = np.sqrt(((tau_tcn_all[mask] - tau_true_all[mask]) ** 2).mean())
            print(f"{lo}-{hi} m/s{'':<4} {mask.sum():>6} {rn:>12.6f} {rt:>12.6f}")
    elif agg:
        print_table(agg)
    else:
        print("[eval-torque] prediction-only: no aggregate RMSE because torque labels are absent")

    with open(os.path.join(args.out_dir, "eval_torque_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"args": vars(args), "aggregate": agg, "per_file": [(p, r) for p, r in per_file_results]},
            f,
            indent=2,
            ensure_ascii=False,
        )
    print("[eval-torque][summary] saved")
    print(f"[eval-torque][rmse] saved -> {save_total_rmse(args.out_dir, agg)}")


if __name__ == "__main__":
    main()
