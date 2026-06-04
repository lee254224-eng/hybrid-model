"""
Evaluate the residual thrust TCN against CSV data.

Outputs:
- force curves: ground truth vs nominal thrust vs TCN prediction
- residual curves: predicted residual vs ground-truth residual
- scatter plots: ground truth force vs predicted force
- aggregate RMSE summary
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

DEFAULT_MASS = 0.752
DEFAULT_CT = 1.562522e-6

CSV_USECOLS = [0, 4, 5, 6, 11, 12, 13, 14, 15, 16, 20, 21, 22, 23]
CSV_HEADER = [
    "t",
    "ang vel x",
    "ang vel y",
    "ang vel z",
    "acc x",
    "acc y",
    "acc z",
    "vel x",
    "vel y",
    "vel z",
    "mot 1",
    "mot 2",
    "mot 3",
    "mot 4",
]


def load_eval_csv(path: str, mass: float, c_T: float, target_hz: int = 100) -> dict:
    required_cols = set(CSV_HEADER)
    df_named = pd.read_csv(path)
    if required_cols.issubset(df_named.columns):
        df = df_named[CSV_HEADER].copy()
    else:
        df = pd.read_csv(path, header=None, usecols=CSV_USECOLS)
        df.columns = CSV_HEADER
    dt_src = float(df["t"].iloc[1] - df["t"].iloc[0])
    source_hz = int(round(1.0 / dt_src))
    if source_hz % target_hz != 0:
        raise ValueError(f"source {source_hz} is not an integer multiple of target {target_hz}")
    step = source_hz // target_hz
    df = df.iloc[::step].reset_index(drop=True)

    t = df["t"].to_numpy(dtype=np.float64)
    mot = df[["mot 1", "mot 2", "mot 3", "mot 4"]].to_numpy(dtype=np.float32)
    gyro = df[["ang vel x", "ang vel y", "ang vel z"]].to_numpy(dtype=np.float32)
    acc = df[["acc x", "acc y", "acc z"]].to_numpy(dtype=np.float32)
    vel_W = df[["vel x", "vel y", "vel z"]].to_numpy(dtype=np.float32)
    vnorm = np.linalg.norm(vel_W, axis=1)

    nominal_thrust = np.zeros((len(df), 3), dtype=np.float32)
    nominal_thrust[:, 2] = c_T * (mot**2).sum(axis=1)

    force_true = mass * acc
    residual_gt = (force_true - nominal_thrust) / mass

    return {
        "path": path,
        "t": t,
        "mot": mot,
        "gyro": gyro,
        "acc_body": acc,
        "vnorm": vnorm,
        "mass": mass,
        "f_true_N": force_true,
        "T_nom_N": nominal_thrust,
        "f_res_gt_per_m": residual_gt,
    }


def run_tcn(
    onnx_path: str,
    mot: np.ndarray,
    gyro: np.ndarray,
    c_T: float,
    mass: float,
    buffer_len: int = 5,
) -> np.ndarray:
    """Return residual force with shape (T, 3) in m/s^2."""
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    in_shape = sess.get_inputs()[0].shape
    print(f"[onnx] input {in_shape}, output {sess.get_outputs()[0].shape}")

    model_buffer_len = in_shape[2] if len(in_shape) >= 3 and isinstance(in_shape[2], int) else None
    if model_buffer_len is not None and model_buffer_len != buffer_len:
        print(f"[onnx] override buffer_len: cli={buffer_len} -> model={model_buffer_len}")
        buffer_len = model_buffer_len

    thrust_per_m = np.zeros((len(mot), 3), dtype=np.float32)
    thrust_per_m[:, 2] = (c_T / mass) * (mot**2).sum(axis=1)
    features = np.concatenate([gyro, thrust_per_m], axis=1).astype(np.float32)

    T = len(features)
    residual_pred = np.zeros((T, 3), dtype=np.float32)
    valid = [features[i - buffer_len + 1 : i + 1].T for i in range(buffer_len - 1, T)]
    if not valid:
        return residual_pred
    batch = np.stack(valid, axis=0)

    fixed_batch_1 = isinstance(in_shape[0], int) and in_shape[0] == 1
    if fixed_batch_1:
        outs = [sess.run(None, {in_name: batch[i : i + 1]})[0] for i in range(len(batch))]
    else:
        outs = [
            sess.run(None, {in_name: batch[i : i + 2048]})[0]
            for i in range(0, len(batch), 2048)
        ]
    residual_pred[buffer_len - 1 :] = np.concatenate(outs, axis=0)
    return residual_pred


def _load_torch_model(pt_path: str, device: torch.device):
    import torch
    from neurobem.hdvio2_thrust_net_flu import ThrustResidualTCN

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

    model = ThrustResidualTCN(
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
    c_T: float,
    mass: float,
    buffer_len: int = 5,
    device_name: str | None = None,
) -> np.ndarray:
    """Return residual force with shape (T, 3) in m/s^2 from a PyTorch checkpoint."""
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

    thrust_per_m = np.zeros((len(mot), 3), dtype=np.float32)
    thrust_per_m[:, 2] = (c_T / mass) * (mot**2).sum(axis=1)
    features = np.concatenate([gyro, thrust_per_m], axis=1).astype(np.float32)

    T = len(features)
    residual_pred = np.zeros((T, 3), dtype=np.float32)
    valid = [features[i - buffer_len + 1 : i + 1].T for i in range(buffer_len - 1, T)]
    if not valid:
        return residual_pred
    batch = np.stack(valid, axis=0)

    outs = []
    with torch.no_grad():
        for start in range(0, len(batch), 2048):
            x = torch.from_numpy(batch[start : start + 2048]).to(device)
            outs.append(model(x).detach().cpu().numpy())
    residual_pred[buffer_len - 1 :] = np.concatenate(outs, axis=0)
    return residual_pred


def compute_force_metrics(f_pred_N: np.ndarray, f_true_N: np.ndarray, label: str) -> dict:
    err = f_pred_N - f_true_N
    rmse_ax = np.sqrt((err**2).mean(axis=0))
    return {
        "label": label,
        "rmse_x": float(rmse_ax[0]),
        "rmse_y": float(rmse_ax[1]),
        "rmse_z": float(rmse_ax[2]),
        "rmse_xy": float(np.sqrt((err[:, :2] ** 2).mean())),
        "rmse_total": float(np.sqrt((err**2).mean())),
    }


def print_force_table(results: list[dict]):
    print(
        f"\n{'Method':<45} {'Fx[N]':>8} {'Fy[N]':>8} {'Fz[N]':>8} "
        f"{'Fxy[N]':>8} {'F[N]':>8}"
    )
    print("-" * 92)
    for r in results:
        print(
            f"{r['label']:<45} {r['rmse_x']:>8.4f} {r['rmse_y']:>8.4f} "
            f"{r['rmse_z']:>8.4f} {r['rmse_xy']:>8.4f} {r['rmse_total']:>8.4f}"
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


def plot_forces(data, f_tcn_N, out_png):
    t, f_true, nominal = data["t"], data["f_true_N"], data["T_nom_N"]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for k, ax_name in enumerate(["x", "y", "z"]):
        ax = axes[k]
        ax.plot(t, f_true[:, k], "k-", lw=1.5, label="Ground truth")
        ax.plot(t, nominal[:, k], "C7--", lw=1.0, alpha=0.7, label="Nominal")
        if f_tcn_N is not None:
            ax.plot(t, f_tcn_N[:, k], "C3--", lw=1.0, label="TCN")
        ax.set_ylabel(f"f_{ax_name} [N]")
        ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("time [s]")
    axes[0].set_title("Force comparison", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_png, dpi=110)
    plt.close()
    print(f"[plot] {out_png}")


def plot_residuals(data, f_res_pred, out_png):
    t = data["t"]
    gt = data["f_res_gt_per_m"]

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    for k, ax_name in enumerate(["x", "y", "z"]):
        ax = axes[k]
        ax.plot(t, gt[:, k], "k-", lw=1.2, label="Ground-truth residual")
        if f_res_pred is not None:
            ax.plot(t, f_res_pred[:, k], "C3--", lw=1.0, label="Predicted residual")
        ax.axhline(0, color="gray", lw=0.3, ls=":")
        ax.set_ylabel(f"f_res_{ax_name} [m/s^2]")
        ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("time [s]")
    axes[0].set_title(f"Residual comparison - {os.path.basename(data['path'])}", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_png, dpi=110)
    plt.close()
    print(f"[plot] {out_png}")


def plot_force_scatter(data, f_tcn_N, out_png):
    f_true = data["f_true_N"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for k, ax_name in enumerate(["x", "y", "z"]):
        ax = axes[k]
        ax.scatter(f_true[:, k], f_tcn_N[:, k], s=3, alpha=0.3, color="C3")
        lo = min(f_true[:, k].min(), f_tcn_N[:, k].min())
        hi = max(f_true[:, k].max(), f_tcn_N[:, k].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.7, label="y=x")
        ax.set_xlabel(f"true f_{ax_name} [N]")
        ax.set_ylabel(f"pred f_{ax_name} [N]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle(f"Force scatter - {os.path.basename(data['path'])}", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_png, dpi=110)
    plt.close()
    print(f"[plot] {out_png}")


def save_predictions(data, f_tcn_N, f_res_pred, out_csv):
    if f_tcn_N is None or f_res_pred is None:
        return None
    out = pd.DataFrame(
        {
            "t": data["t"],
            "f_nom_x": data["T_nom_N"][:, 0],
            "f_nom_y": data["T_nom_N"][:, 1],
            "f_nom_z": data["T_nom_N"][:, 2],
            "f_res_pred_x": f_res_pred[:, 0],
            "f_res_pred_y": f_res_pred[:, 1],
            "f_res_pred_z": f_res_pred[:, 2],
            "f_pred_x": f_tcn_N[:, 0],
            "f_pred_y": f_tcn_N[:, 1],
            "f_pred_z": f_tcn_N[:, 2],
            "f_true_x": data["f_true_N"][:, 0],
            "f_true_y": data["f_true_N"][:, 1],
            "f_true_z": data["f_true_N"][:, 2],
        }
    )
    out.to_csv(out_csv, index=False)
    print(f"[pred] {out_csv}")
    return out_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, default=None)
    parser.add_argument("--pt", type=str, default=None, help="PyTorch .pt checkpoint to evaluate")
    parser.add_argument("--data-glob", type=str, default=r"./datasets/test/*.csv")
    parser.add_argument("--mass", type=float, default=DEFAULT_MASS)
    parser.add_argument("--c-T", type=float, default=DEFAULT_CT)
    parser.add_argument("--buffer-len", type=int, default=5)
    parser.add_argument("--device", type=str, default=None, help="torch device for --pt, e.g. cpu or cuda")
    parser.add_argument("--out-dir", type=str, default="./results/eval/thrust")
    args = parser.parse_args()
    if args.onnx and args.pt:
        raise ValueError("Please pass only one model format: --onnx or --pt")

    os.makedirs(args.out_dir, exist_ok=True)
    paths = sorted(glob.glob(args.data_glob))
    if not paths:
        raise FileNotFoundError(f"No data matching {args.data_glob}")
    print(f"[data] {len(paths)} files matched")

    all_f_true, all_nominal, all_f_tcn, all_vnorm = [], [], [], []
    per_file_results = []

    for p in paths:
        print(f"\n=== {os.path.basename(p)} ===")
        data = load_eval_csv(p, mass=args.mass, c_T=args.c_T)
        mass = data["mass"]
        print(
            f"  {data['t'][-1] - data['t'][0]:.1f}s, {len(data['t'])} samples, "
            f"vmax={data['vnorm'].max():.2f} m/s"
        )

        f_true, nominal = data["f_true_N"], data["T_nom_N"]
        m_nom = compute_force_metrics(nominal, f_true, "Nominal thrust")
        res_file = [m_nom]

        f_tcn_N, f_res_pred = None, None
        if args.onnx is not None:
            f_res_pred = run_tcn(
                args.onnx,
                data["mot"],
                data["gyro"],
                c_T=args.c_T,
                mass=mass,
                buffer_len=args.buffer_len,
            )
            f_tcn_N = nominal + mass * f_res_pred
            m_tcn = compute_force_metrics(f_tcn_N, f_true, "TCN prediction")
            res_file.append(m_tcn)
            all_f_tcn.append(f_tcn_N)
        elif args.pt is not None:
            f_res_pred = run_tcn_pt(
                args.pt,
                data["mot"],
                data["gyro"],
                c_T=args.c_T,
                mass=mass,
                buffer_len=args.buffer_len,
                device_name=args.device,
            )
            f_tcn_N = nominal + mass * f_res_pred
            m_tcn = compute_force_metrics(f_tcn_N, f_true, "TCN prediction")
            res_file.append(m_tcn)
            all_f_tcn.append(f_tcn_N)

        name = os.path.splitext(os.path.basename(p))[0]
        plot_forces(data, f_tcn_N, os.path.join(args.out_dir, f"{name}_forces.png"))
        plot_residuals(data, f_res_pred, os.path.join(args.out_dir, f"{name}_residuals.png"))
        save_predictions(data, f_tcn_N, f_res_pred, os.path.join(args.out_dir, f"{name}_predictions.csv"))
        if f_tcn_N is not None:
            plot_force_scatter(data, f_tcn_N, os.path.join(args.out_dir, f"{name}_scatter.png"))

        all_f_true.append(f_true)
        all_nominal.append(nominal)
        all_vnorm.append(data["vnorm"])
        print_force_table(res_file)
        per_file_results.append((p, res_file))

    print("\n" + "=" * 92)
    print(" Aggregate results")
    print("=" * 92)
    f_true_all = np.concatenate(all_f_true)
    nominal_all = np.concatenate(all_nominal)

    agg = [compute_force_metrics(nominal_all, f_true_all, "Nominal thrust")]
    if args.onnx or args.pt:
        f_tcn_all = np.concatenate(all_f_tcn)
        agg.append(compute_force_metrics(f_tcn_all, f_true_all, "TCN prediction"))

        vnorm_all = np.concatenate(all_vnorm)
        print_force_table(agg)
        print("\nBy speed bucket:")
        print(f"{'Speed':<12} {'Samples':>6} {'Nominal[N]':>10} {'TCN[N]':>10}")
        print("-" * 40)
        for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 100)]:
            mask = (vnorm_all >= lo) & (vnorm_all < hi)
            if mask.sum() < 10:
                continue
            rn = np.sqrt(((nominal_all[mask] - f_true_all[mask]) ** 2).mean())
            rt = np.sqrt(((f_tcn_all[mask] - f_true_all[mask]) ** 2).mean())
            print(f"{lo}-{hi} m/s{'':<4} {mask.sum():>6} {rn:>10.4f} {rt:>10.4f}")
    else:
        print_force_table(agg)

    with open(os.path.join(args.out_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"args": vars(args), "aggregate": agg, "per_file": [(p, r) for p, r in per_file_results]},
            f,
            indent=2,
            ensure_ascii=False,
        )
    print("\n[summary] saved")
    print(f"[rmse] saved -> {save_total_rmse(args.out_dir, agg)}")


if __name__ == "__main__":
    main()
