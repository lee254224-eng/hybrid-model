"""
Train the HDVIO2.0 residual torque TCN on local FLU CSV data.

This variant uses `hdvio2_torque_net_flu.py`. Unlike thrust training, torque
training does not mix world-frame position with body-frame velocity; it uses
body-frame FLU angular velocity, body-frame FLU nominal torque, and relative
attitude `q_i^{-1} * q_j` from body-to-world OptiTrack quaternions.

Data split policy:
1. collect all candidate CSV files matched by --data-glob
2. shuffle them with a fixed seed
3. use the first 70% for training
4. use the next 20% for validation
5. use the final 10% for testing

Artifacts:
- best checkpoint: .pt
- exported model: .onnx
- training summary: *_train_summary.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from neurobem.data_split_utils import (  # noqa: E402
    format_file_list,
    prepare_shared_split,
    print_shared_split_status,
)
from neurobem.hdvio2_torque_net_flu import (  # noqa: E402
    FlightWindowTorque,
    QuadParams,
    TorqueResidualTCN,
    TorqueTrainDataset,
    compute_nominal_torque,
    rotational_dynamics_integrate,
    train_epoch_torque,
    validate_torque,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-glob",
        type=str,
        default="E:/processed_data/processed_data/merged_*.csv",
    )
    parser.add_argument("--mass", type=float, default=0.752, help="kg")
    parser.add_argument(
        "--c-T",
        type=float,
        default=1.562522e-6,
        help="single-rotor thrust coefficient [N per rpm^2]",
    )
    parser.add_argument(
        "--c-tau",
        type=float,
        default=1.909e-8,
        help="single-rotor reaction torque coefficient [Nm per rpm^2]",
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--buffer-len",
        type=int,
        default=10,
        help="TCN input window length in steps",
    )
    parser.add_argument("--preint-len", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lambda-smooth", type=float, default=0.05)
    parser.add_argument(
        "--full-model",
        action="store_true",
        help="use the full 7-block model from the paper",
    )
    parser.add_argument(
        "--out-onnx",
        type=str,
        default="./results/train/torque/torque_net_flu.onnx",
    )
    parser.add_argument(
        "--out-results",
        type=str,
        default=None,
        help="training summary path; default: <out-onnx stem>_train_summary.json",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def build_results_path(out_onnx: str, out_results: str | None) -> str:
    if out_results:
        return out_results
    stem, _ = os.path.splitext(out_onnx)
    return stem + "_train_summary.json"

def load_flights_from_paths(
    paths: list[str],
    params: QuadParams,
    split_name: str,
    target_hz: int = 100,
):
    flights = []
    for path in paths:
        try:
            df = pd.read_csv(path)
            dt_src = float(df["t"].iloc[1] - df["t"].iloc[0])
            source_hz = int(round(1.0 / dt_src))
            if source_hz % target_hz != 0:
                raise ValueError(
                    f"source_hz={source_hz} is not an integer multiple of target_hz={target_hz}"
                )
            step = source_hz // target_hz
            df = df.iloc[::step].reset_index(drop=True)

            t = df["t"].to_numpy(dtype=np.float64)
            gyro = df[["ang vel x", "ang vel y", "ang vel z"]].to_numpy(dtype=np.float32)
            mot = df[["mot 1", "mot 2", "mot 3", "mot 4"]].to_numpy(dtype=np.float32)
            q_xyzw = df[["quat x", "quat y", "quat z", "quat w"]].to_numpy(dtype=np.float32)
            q_wxyz = np.stack(
                [q_xyzw[:, 3], q_xyzw[:, 0], q_xyzw[:, 1], q_xyzw[:, 2]],
                axis=1,
            )
            q_wxyz = q_wxyz / np.linalg.norm(q_wxyz, axis=1, keepdims=True)

            torque_cmd = compute_nominal_torque(mot, params)
            flights.append(
                FlightWindowTorque(
                    t=t,
                    torque_cmd=torque_cmd,
                    gyro=gyro,
                    q_WB=q_wxyz,
                )
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to load {split_name} file {path}: {exc}") from exc
    return flights

@torch.no_grad()
def run_sanity_check(model, loaders, device, j_t, j_inv_t, dt=0.01):
    summary = {}
    baseline_label = "zero_residual"
    print("\n[train-torque-flu] sanity check: zero-residual baseline vs trained model")

    for name, loader in loaders:
        mse_zero = 0.0
        mse_model = 0.0
        n = 0

        for batch in loader:
            buffers = batch["buffers"].to(device)
            torque_cmd = batch["torque_cmd"].to(device)
            omega_init = batch["omega_init"].to(device)
            gamma_gt = batch["gamma_gt"].to(device)
            batch_size, steps, channels, window = buffers.shape

            gamma_zero = rotational_dynamics_integrate(torque_cmd, omega_init, j_t, j_inv_t, dt)
            dot0 = (gamma_zero * gamma_gt).sum(-1, keepdim=True)
            gamma_gt0 = torch.where(dot0 < 0, -gamma_gt, gamma_gt)
            mse_zero += F.mse_loss(gamma_zero, gamma_gt0).item() * batch_size

            tau_res = model(buffers.reshape(batch_size * steps, channels, window))
            tau_res = tau_res.reshape(batch_size, steps, 3)
            gamma_model = rotational_dynamics_integrate(
                torque_cmd + tau_res,
                omega_init,
                j_t,
                j_inv_t,
                dt,
            )
            dot1 = (gamma_model * gamma_gt).sum(-1, keepdim=True)
            gamma_gt1 = torch.where(dot1 < 0, -gamma_gt, gamma_gt)
            mse_model += F.mse_loss(gamma_model, gamma_gt1).item() * batch_size

            n += batch_size

        zero_mse = mse_zero / max(n, 1)
        trained_mse = mse_model / max(n, 1)
        improvement = 100.0 * (1.0 - trained_mse / zero_mse) if zero_mse > 0 else 0.0
        summary[name] = {
            "samples": int(n),
            "baseline_label": baseline_label,
            "baseline_mse": float(zero_mse),
            "trained_mse": float(trained_mse),
            "improvement_percent": float(improvement),
        }
        print(
            f"[train-torque-flu] {name}: {baseline_label}={zero_mse:.6f}  "
            f"trained={trained_mse:.6f}  improvement={improvement:+.1f}%"
        )

    return summary


def plot_training_curves(history, best_epoch, out_onnx):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    ax = axes[0]
    ax.semilogy(epochs, [h["train_loss"] for h in history], "C0-", lw=1.2, label="Train")
    ax.semilogy(epochs, [h["val_loss"] for h in history], "C1-", lw=1.2, label="Val")
    ax.axvline(best_epoch, color="C2", ls="--", lw=0.8, label=f"Best ep={best_epoch}")
    ax.set_ylabel("Loss (log)")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title("Torque TCN Training", fontsize=12)

    axes[1].semilogy(epochs, [h["lr"] for h in history], "C4-", lw=1.0)
    axes[1].set_ylabel("LR")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out_png = os.path.join(
        os.path.dirname(os.path.abspath(out_onnx)) or ".",
        "torque_training_curves.png",
    )
    plt.savefig(out_png, dpi=110)
    plt.close()
    print(f"[train-torque-flu] curves -> {out_png}")


def main():
    log_prefix = "train-torque-flu"
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{log_prefix}] device: {device}")

    params = QuadParams(
        mass=args.mass,
        thrust_coeffs=np.array([args.c_T] * 4, dtype=np.float32),
        torque_coeffs=np.array([args.c_tau] * 4, dtype=np.float32),
    )

    candidate_paths = sorted(glob.glob(args.data_glob))
    if not candidate_paths:
        raise FileNotFoundError(f"No files match: {args.data_glob}")

    split_paths = prepare_shared_split(candidate_paths, args.seed)
    train_paths = split_paths["train"]
    val_paths = split_paths["val"]
    test_paths = split_paths["test"]
    print_shared_split_status(split_paths, log_prefix)
    print(f"[{log_prefix}] train files: {format_file_list(train_paths)}")
    print(f"[{log_prefix}] val files:   {format_file_list(val_paths)}")
    print(f"[{log_prefix}] test files:  {format_file_list(test_paths)}")

    train_flights = load_flights_from_paths(train_paths, params, "train")
    val_flights = load_flights_from_paths(val_paths, params, "val")
    test_flights = load_flights_from_paths(test_paths, params, "test")

    train_ds = TorqueTrainDataset(
        train_flights,
        dt=0.01,
        buffer_len=args.buffer_len,
        preint_len=args.preint_len,
        stride=1,
    )
    train_eval_ds = TorqueTrainDataset(
        train_flights,
        dt=0.01,
        buffer_len=args.buffer_len,
        preint_len=args.preint_len,
        bias_std=0.0,
        stride=1,
    )
    val_ds = TorqueTrainDataset(
        val_flights,
        dt=0.01,
        buffer_len=args.buffer_len,
        preint_len=args.preint_len,
        bias_std=0.0,
        stride=1,
    )
    test_ds = TorqueTrainDataset(
        test_flights,
        dt=0.01,
        buffer_len=args.buffer_len,
        preint_len=args.preint_len,
        bias_std=0.0,
        stride=1,
    )
    print(f"[{log_prefix}] samples: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )
    train_eval_loader = DataLoader(
        train_eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    if args.full_model:
        channels = (64, 64, 64, 64, 128, 128, 128)
        print(f"[{log_prefix}] model: full TCN")
    else:
        channels = (32, 32, 32, 64, 64)
        print(f"[{log_prefix}] model: compact TCN")

    model = TorqueResidualTCN(
        in_channels=6,
        num_channels=channels,
        kernel_size=2,
        dropout=args.dropout,
    ).to(device)
    print(f"[{log_prefix}] params: {sum(p.numel() for p in model.parameters()) / 1e3:.1f}k")

    j_t = torch.from_numpy(params.inertia_diag).float().to(device)
    j_inv_t = torch.from_numpy(1.0 / params.inertia_diag).float().to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val = float("inf")
    best_epoch = -1
    ckpt_path = args.out_onnx.replace(".onnx", ".pt")
    history = []

    print(f"\n{'ep':>5} {'train':>12} {'val':>12} {'lr':>10}")
    for ep in range(args.epochs):
        tr = train_epoch_torque(
            model,
            train_loader,
            opt,
            device,
            j_t,
            j_inv_t,
            lambda_smooth=args.lambda_smooth,
        )
        va = validate_torque(model, val_loader, device, j_t, j_inv_t)
        sched.step()
        lr = opt.param_groups[0]["lr"]
        flag = ""
        if va < best_val:
            best_val = va
            best_epoch = ep
            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "channels": list(channels),
                    "params": {
                        "mass": float(params.mass),
                        "thrust_coeffs": params.thrust_coeffs.tolist(),
                        "torque_coeffs": params.torque_coeffs.tolist(),
                        "inertia_diag": params.inertia_diag.tolist(),
                    },
                    "coordinate_convention": {
                        "gyro": "body-frame FLU",
                        "angular_acceleration": "body-frame FLU",
                        "torque_cmd": "body-frame FLU torque",
                        "q_WB": "body-to-world rotation quaternion [w, x, y, z]",
                        "gamma_gt": "relative rotation q_i^{-1} * q_j",
                    },
                },
                ckpt_path,
            )
            flag = "  *"
        history.append(
            {
                "epoch": int(ep),
                "train_loss": float(tr),
                "val_loss": float(va),
                "lr": float(lr),
                "is_best": bool(va == best_val),
            }
        )
        print(f"{ep:>5d} {tr:>12.6f} {va:>12.6f} {lr:>10.2e}{flag}")

    print(f"\n[{log_prefix}] best val: {best_val:.6f}")

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    model.eval()
    dummy = torch.zeros(1, 6, args.buffer_len, device=device)
    torch.onnx.export(
        model,
        dummy,
        args.out_onnx,
        input_names=["input"],
        output_names=["output"],
        opset_version=12,
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    print(f"[{log_prefix}] onnx -> {args.out_onnx}")

    sanity_summary = run_sanity_check(
        model,
        [("train", train_eval_loader), ("val", val_loader), ("test", test_loader)],
        device,
        j_t,
        j_inv_t,
    )

    results_path = build_results_path(args.out_onnx, args.out_results)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "data_glob": args.data_glob,
                    "mass": args.mass,
                    "c_T": args.c_T,
                    "c_tau": args.c_tau,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "buffer_len": args.buffer_len,
                    "preint_len": args.preint_len,
                    "dropout": args.dropout,
                    "lambda_smooth": args.lambda_smooth,
                    "full_model": bool(args.full_model),
                    "seed": args.seed,
                    "split_seed": int(split_paths["split_seed"]),
                    "reused_existing_split": bool(split_paths["reused_existing_split"]),
                },
                "artifacts": {
                    "checkpoint": os.path.abspath(ckpt_path),
                    "onnx": os.path.abspath(args.out_onnx),
                },
                "dataset": {
                    "all_files": split_paths["all"],
                    "train_files": train_paths,
                    "val_files": val_paths,
                    "test_files": test_paths,
                    "train_file_count": int(len(train_paths)),
                    "val_file_count": int(len(val_paths)),
                    "test_file_count": int(len(test_paths)),
                    "train_samples": int(len(train_ds)),
                    "val_samples": int(len(val_ds)),
                    "test_samples": int(len(test_ds)),
                },
                "metrics": {
                    "best_val": float(best_val),
                    "sanity_check": sanity_summary,
                },
                "history": history,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[{log_prefix}] summary -> {results_path}")
    plot_training_curves(history, best_epoch, args.out_onnx)


if __name__ == "__main__":
    main()
