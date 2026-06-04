"""
Train the HDVIO2.0 residual thrust TCN on local FLU CSV data.

This variant uses `hdvio2_thrust_net_flu.py`, where CSV `vel x/y/z` is treated
as body-frame FLU velocity while `pos x/y/z` remains OptiTrack/world position.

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

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from neurobem.csv_loader import load_csv_to_flight  # noqa: E402
from neurobem.data_split_utils import (  # noqa: E402
    format_file_list,
    prepare_shared_split,
    print_shared_split_status,
)
from neurobem.hdvio2_thrust_net_flu import (  # noqa: E402
    ThrustResidualTCN,
    ThrustTrainDataset,
    preintegrate,
    train_epoch,
    validate,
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
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--buffer-len",
        type=int,
        default=5,
        help="TCN input window length in steps",
    )
    parser.add_argument("--preint-len", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--full-model",
        action="store_true",
        help="use the full 7-block model from the paper",
    )
    parser.add_argument(
        "--out-onnx",
        type=str,
        default="./results/train/thrust/thrust_net_flu.onnx",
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

def load_flights_from_paths(paths, mass, c_t, split_name):
    flights = []
    for path in paths:
        try:
            flights.append(
                load_csv_to_flight(
                    path,
                    mass=mass,
                    c_T=c_t,
                    target_hz=100,
                )
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to load {split_name} file {path}: {exc}") from exc
    return flights

@torch.no_grad()
def run_sanity_check(model, loaders, device, dt=0.01):
    summary = {}
    baseline_label = "zero_residual"
    print("\n[train-thrust-flu] sanity check: zero-residual baseline vs trained model")

    for name, loader in loaders:
        mse_zero = 0.0
        mse_model = 0.0
        n = 0

        for batch in loader:
            buffers = batch["buffers"].to(device)
            thrust_cmd = batch["thrust_cmd"].to(device)
            omega = batch["gyro"].to(device)
            alpha_gt = batch["alpha_gt"].to(device)
            beta_gt = batch["beta_gt"].to(device)
            batch_size, steps, channels, window = buffers.shape

            alpha_zero, beta_zero, _ = preintegrate(thrust_cmd, omega, dt)
            mse_zero += (
                (
                    (alpha_zero - alpha_gt).pow(2).mean()
                    + (beta_zero - beta_gt).pow(2).mean()
                ).item()
                * batch_size
            )

            f_res = model(buffers.reshape(batch_size * steps, channels, window))
            f_res = f_res.reshape(batch_size, steps, 3)
            alpha_model, beta_model, _ = preintegrate(thrust_cmd + f_res, omega, dt)
            mse_model += (
                (
                    (alpha_model - alpha_gt).pow(2).mean()
                    + (beta_model - beta_gt).pow(2).mean()
                ).item()
                * batch_size
            )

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
            f"[train-thrust-flu] {name}: {baseline_label}={zero_mse:.6f}  "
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
    ax.set_title("Thrust TCN Training", fontsize=12)

    axes[1].semilogy(epochs, [h["lr"] for h in history], "C4-", lw=1.0)
    axes[1].set_ylabel("LR")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out_png = os.path.join(
        os.path.dirname(os.path.abspath(out_onnx)) or ".",
        "thrust_training_curves.png",
    )
    plt.savefig(out_png, dpi=110)
    plt.close()
    print(f"[train-thrust] curves -> {out_png}")


def main():
    log_prefix = "train-thrust-flu"
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{log_prefix}] device: {device}")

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

    train_flights = load_flights_from_paths(train_paths, args.mass, args.c_T, "train")
    val_flights = load_flights_from_paths(val_paths, args.mass, args.c_T, "val")
    test_flights = load_flights_from_paths(test_paths, args.mass, args.c_T, "test")

    train_ds = ThrustTrainDataset(
        train_flights,
        dt=0.01,
        buffer_len=args.buffer_len,
        preint_len=args.preint_len,
        stride=1,
    )
    train_eval_ds = ThrustTrainDataset(
        train_flights,
        dt=0.01,
        buffer_len=args.buffer_len,
        preint_len=args.preint_len,
        bias_std=0.0,
        stride=1,
    )
    val_ds = ThrustTrainDataset(
        val_flights,
        dt=0.01,
        buffer_len=args.buffer_len,
        preint_len=args.preint_len,
        bias_std=0.0,
        stride=1,
    )
    test_ds = ThrustTrainDataset(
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

    model = ThrustResidualTCN(
        in_channels=6,
        num_channels=channels,
        kernel_size=2,
        dropout=args.dropout,
    ).to(device)
    num_params = sum(param.numel() for param in model.parameters())
    print(f"[{log_prefix}] params: {num_params / 1e3:.1f}k")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_onnx)) or ".", exist_ok=True)
    ckpt_path = args.out_onnx.replace(".onnx", ".pt")
    results_path = build_results_path(args.out_onnx, args.out_results)
    os.makedirs(os.path.dirname(os.path.abspath(results_path)) or ".", exist_ok=True)

    best_val = float("inf")
    best_epoch = -1
    history = []

    print(f"\n{'epoch':>5} {'train':>12} {'val':>12} {'lr':>10}")
    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss = validate(model, val_loader, device)
        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        is_best = val_loss < best_val
        flag = ""
        if is_best:
            best_val = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "channels": list(channels),
                    "coordinate_convention": {
                        "position": "OptiTrack/world, z up",
                        "velocity": "body-frame FLU",
                        "gyro": "body-frame FLU",
                        "thrust_cmd": "body-frame FLU specific thrust",
                        "q_WB": "body-to-world rotation quaternion [w, x, y, z]",
                    },
                },
                ckpt_path,
            )
            flag = "  *"

        history.append(
            {
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "lr": float(lr_now),
                "is_best": bool(is_best),
            }
        )
        print(f"{epoch:>5d} {train_loss:>12.6f} {val_loss:>12.6f} {lr_now:>10.2e}{flag}")

    print(f"\n[{log_prefix}] best val mse: {best_val:.6f}")
    print(f"[{log_prefix}] best epoch: {best_epoch}")
    print(f"[{log_prefix}] checkpoint -> {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    model.eval()

    test_loss = validate(model, test_loader, device)
    print(f"[{log_prefix}] test mse: {test_loss:.6f}")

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

    sanity = run_sanity_check(
        model,
        [("train", train_eval_loader), ("val", val_loader), ("test", test_loader)],
        device,
    )

    result_summary = {
        "args": vars(args),
        "device": str(device),
        "model": {
            "channels": list(channels),
            "num_parameters": int(num_params),
            "checkpoint_path": ckpt_path,
            "onnx_path": args.out_onnx,
        },
        "data": {
            "split_seed": int(split_paths["split_seed"]),
            "reused_existing_split": bool(split_paths["reused_existing_split"]),
            "split_ratio": {
                "train": 0.7,
                "val": 0.2,
                "test": 0.1,
            },
            "candidate_files": split_paths["all"],
            "train_files": train_paths,
            "val_files": val_paths,
            "test_files": test_paths,
            "train_file_count": int(len(train_paths)),
            "val_file_count": int(len(val_paths)),
            "test_file_count": int(len(test_paths)),
            "train_samples": int(len(train_ds)),
            "val_samples": int(len(val_ds)),
            "test_samples": int(len(test_ds)),
            "batch_size": int(args.batch_size),
        },
        "best": {
            "epoch": int(best_epoch),
            "val_loss": float(best_val),
            "test_loss": float(test_loss),
        },
        "history": history,
        "sanity_check": sanity,
    }

    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(result_summary, file, indent=2, ensure_ascii=False)
    print(f"[{log_prefix}] summary -> {results_path}")
    plot_training_curves(history, best_epoch, args.out_onnx)


if __name__ == "__main__":
    main()
