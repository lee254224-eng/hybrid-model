"""
Residual torque TCN utilities for HDVIO2.0-style training with FLU body-frame CSV data.

This module provides:
- the torque residual TCN
- rigid-body rotational integration helpers
- nominal torque computation from rotor speeds
- dataset builders used by torque training
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


@dataclass
class QuadParams:
    """
    Quadrotor parameters used for nominal torque computation.

    This FLU variant assumes motor arm coordinates, angular rates, angular
    accelerations, and torques are all expressed in the body-frame FLU
    convention used by the CSV files.
    """

    mass: float = 0.752
    thrust_coeffs: np.ndarray = None
    torque_coeffs: np.ndarray = None
    inertia_diag: np.ndarray = None
    r_mot1: np.ndarray = None
    r_mot2: np.ndarray = None
    r_mot3: np.ndarray = None
    r_mot4: np.ndarray = None

    def __post_init__(self):
        if self.thrust_coeffs is None:
            self.thrust_coeffs = np.array([1.562522e-6] * 4, dtype=np.float32)
        if self.torque_coeffs is None:
            self.torque_coeffs = np.array([1.909e-8] * 4, dtype=np.float32)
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

    @property
    def J(self) -> np.ndarray:
        return np.diag(self.inertia_diag).astype(np.float32)

    @property
    def J_inv(self) -> np.ndarray:
        return np.diag(1.0 / self.inertia_diag).astype(np.float32)


def compute_nominal_torque(mot: np.ndarray, params: QuadParams) -> np.ndarray:
    """
    Compute nominal body-frame torque from motor speeds.

    The model includes:
    - reaction torque around z
    - moment arm torque `r_i x F_i`
    """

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

    r_list = [params.r_mot1, params.r_mot2, params.r_mot3, params.r_mot4]
    for i, r in enumerate(r_list):
        torque[:, 0] += r[1] * thrust[:, i]
        torque[:, 1] += -r[0] * thrust[:, i]

    return torque


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous() if self.chomp_size > 0 else x


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout=0.0):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.act_out = nn.GELU()

    def forward(self, x):
        out = self.drop1(self.act1(self.chomp1(self.conv1(x))))
        out = self.drop2(self.act2(self.chomp2(self.conv2(out))))
        res = x if self.downsample is None else self.downsample(x)
        return self.act_out(out + res)


class TorqueResidualTCN(nn.Module):
    """
    Residual torque network.

    Input:
    - `(B, 6, 10)` with channel order `[gyro(3), torque_cmd(3)]`

    Output:
    - residual body-frame torque `(B, 3)` in Nm
    """

    def __init__(
        self,
        in_channels=6,
        num_channels=(64, 64, 64, 64, 128, 128, 128),
        kernel_size=2,
        dropout=0.0,
    ):
        super().__init__()
        layers = []
        for i, ch in enumerate(num_channels):
            dilation = 2**i
            in_ch = in_channels if i == 0 else num_channels[i - 1]
            layers.append(TemporalBlock(in_ch, ch, kernel_size, dilation, dropout))
        self.tcn = nn.Sequential(*layers)
        self.linear = nn.Linear(num_channels[-1], 3)

    def forward(self, x):
        return self.linear(self.tcn(x)[:, :, -1])


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def rotational_dynamics_integrate(
    torque_corrected: torch.Tensor,
    omega_init: torch.Tensor,
    J: torch.Tensor,
    J_inv: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """
    Integrate relative attitude change from body-frame FLU torque.

    `omega_init`, `torque_corrected`, `J`, and `J_inv` are body-frame FLU
    quantities. The returned `gamma` is the relative body-to-body rotation
    quaternion from the initial body frame to the final body frame.
    """
    batch_size, n_steps, _ = torque_corrected.shape
    device = torque_corrected.device

    omega = omega_init.clone()
    gamma = torch.zeros(batch_size, 4, device=device)
    gamma[:, 0] = 1.0

    for k in range(n_steps):
        tau_k = torque_corrected[:, k]
        j_omega = omega * J.unsqueeze(0)
        omega_cross_j_omega = torch.cross(omega, j_omega, dim=-1)
        omega_dot = (tau_k - omega_cross_j_omega) * J_inv.unsqueeze(0)
        omega = omega + omega_dot * dt

        half_w = 0.5 * omega * dt
        dq = torch.cat([torch.ones(batch_size, 1, device=device), half_w], dim=-1)
        gamma = quat_mul(gamma, dq)
        gamma = gamma / gamma.norm(dim=-1, keepdim=True)

    return gamma


@dataclass
class FlightWindowTorque:
    """
    A single flight segment used to build torque training windows.

    Coordinate convention used by this FLU variant:
    - `torque_cmd`: body-frame FLU nominal torque, shape `(T, 3)`.
    - `gyro`: body-frame FLU angular velocity, shape `(T, 3)`.
    - `q_WB`: quaternion `[w, x, y, z]` for body-to-world rotation `R_WB`.

    Because `q_WB` maps body to world, the relative rotation over a training
    window is `q_i^{-1} * q_j`, which is what `TorqueTrainDataset` uses below.
    """

    t: np.ndarray
    torque_cmd: np.ndarray
    gyro: np.ndarray
    q_WB: np.ndarray


class TorqueTrainDataset(Dataset):
    """
    Windowed dataset for residual torque training.

    Each item returns:
    - `buffers`: `(N, 6, L)`
    - `torque_cmd`: `(N, 3)`
    - `omega_init`: `(3,)`
    - `gamma_gt`: `(4,)`
    """

    def __init__(
        self,
        flights: list[FlightWindowTorque],
        dt: float = 0.01,
        buffer_len: int = 10,
        preint_len: int = 10,
        bias_std: float = 1e-3,
        stride: int = 1,
    ):
        self.samples = []
        self.dt = dt
        self.L = buffer_len
        self.N = preint_len
        self.bias_std = bias_std

        for flight in flights:
            t_len = len(flight.t)
            for i in range(self.L, t_len - self.N, stride):
                self.samples.append((flight, i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        flight, i = self.samples[idx]
        n_steps, l_buf = self.N, self.L

        buffers = np.zeros((n_steps, 6, l_buf), dtype=np.float32)
        torque_cmd_win = np.zeros((n_steps, 3), dtype=np.float32)
        bias = np.random.randn(3).astype(np.float32) * self.bias_std

        for k_rel in range(n_steps):
            k = i + k_rel
            torque_hist = flight.torque_cmd[k - l_buf + 1 : k + 1]
            gyro_hist = flight.gyro[k - l_buf + 1 : k + 1] - bias
            buf = np.concatenate([gyro_hist, torque_hist], axis=1)
            buffers[k_rel] = buf.T
            torque_cmd_win[k_rel] = flight.torque_cmd[k]

        omega_init = (flight.gyro[i] - bias).astype(np.float32)

        q_i = flight.q_WB[i]
        q_j = flight.q_WB[i + n_steps]
        q_i_inv = np.array([q_i[0], -q_i[1], -q_i[2], -q_i[3]], dtype=np.float32)
        gamma_gt = _quat_mul_np(q_i_inv, q_j).astype(np.float32)

        return {
            "buffers": torch.from_numpy(buffers),
            "torque_cmd": torch.from_numpy(torque_cmd_win),
            "omega_init": torch.from_numpy(omega_init),
            "gamma_gt": torch.from_numpy(gamma_gt),
        }


def _quat_mul_np(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def train_epoch_torque(
    model: TorqueResidualTCN,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    device: torch.device,
    J: torch.Tensor,
    J_inv: torch.Tensor,
    dt: float = 0.01,
    lambda_smooth: float = 0.05,
    res_clamp: float = 1.0,
) -> float:
    """Train the torque model with attitude-change supervision."""
    model.train()
    total = 0.0
    n = 0
    for batch in loader:
        buffers = batch["buffers"].to(device)
        torque_cmd = batch["torque_cmd"].to(device)
        omega_init = batch["omega_init"].to(device)
        gamma_gt = batch["gamma_gt"].to(device)

        batch_size, n_steps, channels, window = buffers.shape
        tau_res = model(buffers.reshape(batch_size * n_steps, channels, window))
        tau_res = tau_res.reshape(batch_size, n_steps, 3)

        tau_norm = tau_res.norm(dim=-1, keepdim=True)
        scale = torch.where(
            tau_norm > res_clamp,
            res_clamp / (tau_norm + 1e-6),
            torch.ones_like(tau_norm),
        )
        tau_res_clamped = tau_res * scale
        torque_corrected = torque_cmd + tau_res_clamped

        gamma_hat = rotational_dynamics_integrate(torque_corrected, omega_init, J, J_inv, dt)

        dot = (gamma_hat * gamma_gt).sum(dim=-1, keepdim=True)
        gamma_gt_aligned = torch.where(dot < 0, -gamma_gt, gamma_gt)
        loss_gamma = F.mse_loss(gamma_hat, gamma_gt_aligned)

        if n_steps > 1:
            loss_smooth = (tau_res[:, 1:, :] - tau_res[:, :-1, :]).pow(2).mean()
        else:
            loss_smooth = torch.tensor(0.0, device=device)

        loss = loss_gamma + lambda_smooth * loss_smooth

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        total += loss.item() * batch_size
        n += batch_size
    return total / max(n, 1)


@torch.no_grad()
def validate_torque(model, loader, device, J, J_inv, dt=0.01):
    model.eval()
    total = 0.0
    n = 0
    for batch in loader:
        buffers = batch["buffers"].to(device)
        torque_cmd = batch["torque_cmd"].to(device)
        omega_init = batch["omega_init"].to(device)
        gamma_gt = batch["gamma_gt"].to(device)

        batch_size, n_steps, channels, window = buffers.shape
        tau_res = model(buffers.reshape(batch_size * n_steps, channels, window))
        tau_res = tau_res.reshape(batch_size, n_steps, 3)
        torque_corrected = torque_cmd + tau_res

        gamma_hat = rotational_dynamics_integrate(torque_corrected, omega_init, J, J_inv, dt)

        dot = (gamma_hat * gamma_gt).sum(dim=-1, keepdim=True)
        gamma_gt_aligned = torch.where(dot < 0, -gamma_gt, gamma_gt)
        loss = F.mse_loss(gamma_hat, gamma_gt_aligned)
        total += loss.item() * batch_size
        n += batch_size
    return total / max(n, 1)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    params = QuadParams()
    print(f"J = diag{list(params.inertia_diag)}")
    print(f"torque_coeffs = {list(params.torque_coeffs)}")

    t_len = 2000
    dt = 0.01
    t = np.arange(t_len) * dt
    gyro = 0.3 * np.stack([np.sin(t * 2), np.cos(t * 1.5), np.sin(t * 0.7)], axis=1).astype(
        np.float32
    )
    mot = 1100 + 100 * np.stack(
        [np.sin(t * 3), np.cos(t * 2.5), np.sin(t * 1.8), np.cos(t * 2.2)],
        axis=1,
    )
    mot = mot.astype(np.float32)
    torque_cmd = compute_nominal_torque(mot, params)

    q = np.zeros((t_len, 4), dtype=np.float32)
    q[0, 0] = 1.0
    for k in range(1, t_len):
        w = gyro[k - 1]
        half = 0.5 * w * dt
        dq = np.array([1.0, *half])
        q[k] = _quat_mul_np(q[k - 1], dq)
        q[k] /= np.linalg.norm(q[k])

    flight = FlightWindowTorque(t=t, torque_cmd=torque_cmd, gyro=gyro, q_WB=q)
    ds = TorqueTrainDataset([flight], buffer_len=10, preint_len=10)
    loader = DataLoader(ds, batch_size=32, shuffle=True)
    print(f"Dataset: {len(ds)} samples")

    model = TorqueResidualTCN(dropout=0.1).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()) / 1e3:.1f}k")

    j_t = torch.from_numpy(params.inertia_diag).float().to(device)
    j_inv_t = torch.from_numpy(1.0 / params.inertia_diag).float().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    for ep in range(5):
        train_loss = train_epoch_torque(model, loader, opt, device, j_t, j_inv_t)
        val_loss = validate_torque(model, loader, device, j_t, j_inv_t)
        print(f"[ep {ep}]  train={train_loss:.6f}  val={val_loss:.6f}")

    print("Torque TCN smoke test passed.")
