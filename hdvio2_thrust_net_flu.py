"""
Residual thrust TCN utilities for HDVIO2.0-style training with FLU body-frame CSV data.

This module provides:
- the thrust residual TCN
- quaternion helpers
- thrust preintegration
- dataset builders used by training scripts
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class Chomp1d(nn.Module):
    """Remove the extra right padding introduced by causal convolution."""

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, :-self.chomp_size].contiguous() if self.chomp_size > 0 else x


class TemporalBlock(nn.Module):
    """Two-layer causal TCN block with a residual connection."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(
            in_ch,
            out_ch,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.chomp1 = Chomp1d(padding)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_ch,
            out_ch,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.chomp2 = Chomp1d(padding)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.act_out = nn.GELU()

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity="relu")
        if self.downsample is not None:
            nn.init.kaiming_normal_(self.downsample.weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop1(self.act1(self.chomp1(self.conv1(x))))
        out = self.drop2(self.act2(self.chomp2(self.conv2(out))))
        res = x if self.downsample is None else self.downsample(x)
        return self.act_out(out + res)


class ThrustResidualTCN(nn.Module):
    """
    Residual thrust network.

    Input:
    - `x`: `(B, 6, T)` with channel order `[gyro(3), thrust_cmd(3)]`

    Output:
    - residual body-frame thrust `(B, 3)`
    """

    def __init__(
        self,
        in_channels: int = 6,
        num_channels: Tuple[int, ...] = (64, 64, 64, 64, 128, 128, 128),
        kernel_size: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        layers = []
        for i, ch in enumerate(num_channels):
            dilation = 2**i
            in_ch = in_channels if i == 0 else num_channels[i - 1]
            layers.append(TemporalBlock(in_ch, ch, kernel_size, dilation, dropout))
        self.tcn = nn.Sequential(*layers)
        self.linear = nn.Linear(num_channels[-1], 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tcn(x)[:, :, -1]
        return self.linear(h)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product for quaternions in `[w, x, y, z]` order."""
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


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert quaternions `(..., 4)` to rotation matrices `(..., 3, 3)`."""
    w, x, y, z = q.unbind(-1)
    batch_shape = q.shape[:-1]
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(*batch_shape, 3, 3)


def preintegrate(
    thrust_corrected: torch.Tensor,
    omega: torch.Tensor,
    dt: float,
) -> tuple:
    """
    Discrete preintegration for alpha, beta, gamma over a fixed window.

    `thrust_corrected` and `omega` are body-frame FLU quantities. The returned
    `alpha` and `beta` are expressed in the initial body frame.
    """
    batch_size, n_steps, _ = thrust_corrected.shape
    device = thrust_corrected.device

    alpha = torch.zeros(batch_size, 3, device=device)
    beta = torch.zeros(batch_size, 3, device=device)
    gamma = torch.zeros(batch_size, 4, device=device)
    gamma[:, 0] = 1.0

    for k in range(n_steps):
        r_k = quat_to_rotmat(gamma)
        f_k = thrust_corrected[:, k]
        r_f = torch.einsum("bij,bj->bi", r_k, f_k)

        alpha = alpha + beta * dt + 0.5 * r_f * dt**2
        beta = beta + r_f * dt

        half_w = 0.5 * omega[:, k] * dt
        dq = torch.cat([torch.ones(batch_size, 1, device=device), half_w], dim=-1)
        gamma = quat_mul(gamma, dq)
        gamma = gamma / gamma.norm(dim=-1, keepdim=True)

    return alpha, beta, gamma


@dataclass
class FlightWindow:
    """
    A single flight segment used to build thrust training windows.

    Coordinate convention used by this FLU variant:
    - `thrust_cmd`: body-frame FLU specific thrust, shape `(T, 3)`.
    - `gyro`: body-frame FLU angular velocity, shape `(T, 3)`.
    - `p_W`: OptiTrack/world-frame position, z up, shape `(T, 3)`.
    - `v_W`: legacy field name; contains body-frame FLU linear velocity, shape `(T, 3)`.
    - `q_WB`: quaternion `[w, x, y, z]` for body-to-world rotation `R_WB`.
    """

    t: np.ndarray
    thrust_cmd: np.ndarray
    gyro: np.ndarray
    p_W: np.ndarray
    v_W: np.ndarray
    q_WB: np.ndarray


class ThrustTrainDataset(Dataset):
    """
    Windowed dataset for residual thrust training.

    Each item returns:
    - `buffers`: `(N, 6, L)`
    - `thrust_cmd`: `(N, 3)`
    - `gyro`: `(N, 3)`
    - `alpha_gt`: `(3,)`
    - `beta_gt`: `(3,)`
    """

    def __init__(
        self,
        flights: list[FlightWindow],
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
        thrust_cmd_win = np.zeros((n_steps, 3), dtype=np.float32)

        bias = np.random.randn(3).astype(np.float32) * self.bias_std

        for k_rel in range(n_steps):
            k = i + k_rel
            thrust_hist = flight.thrust_cmd[k - l_buf + 1 : k + 1]
            gyro_hist = flight.gyro[k - l_buf + 1 : k + 1] - bias
            buf = np.concatenate([gyro_hist, thrust_hist], axis=1)
            buffers[k_rel] = buf.T
            thrust_cmd_win[k_rel] = flight.thrust_cmd[k]

        p_i = flight.p_W[i]
        v_i_B = flight.v_W[i]
        q_i = flight.q_WB[i]
        r_i = _q_to_R(q_i)

        p_j = flight.p_W[i + n_steps]
        v_j_B = flight.v_W[i + n_steps]
        q_j = flight.q_WB[i + n_steps]
        r_j = _q_to_R(q_j)
        g_w = np.array([0.0, 0.0, -9.81], dtype=np.float32)
        delta_t = n_steps * self.dt

        v_i_W = r_i @ v_i_B
        v_j_W = r_j @ v_j_B

        alpha_gt = r_i.T @ (p_j - p_i - v_i_W * delta_t - 0.5 * g_w * delta_t**2)
        beta_gt = r_i.T @ (v_j_W - v_i_W - g_w * delta_t)
        gyro_win = flight.gyro[i : i + n_steps] - bias

        return {
            "buffers": torch.from_numpy(buffers),
            "thrust_cmd": torch.from_numpy(thrust_cmd_win),
            "gyro": torch.from_numpy(gyro_win.astype(np.float32)),
            "alpha_gt": torch.from_numpy(alpha_gt.astype(np.float32)),
            "beta_gt": torch.from_numpy(beta_gt.astype(np.float32)),
        }


def _q_to_R(q: np.ndarray) -> np.ndarray:
    """Quaternion to rotation matrix for a numpy quaternion in `[w, x, y, z]`."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def train_epoch(
    model: ThrustResidualTCN,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    device: torch.device,
    dt: float = 0.01,
) -> float:
    model.train()
    total = 0.0
    n = 0
    for batch in loader:
        buffers = batch["buffers"].to(device)
        thrust_cmd = batch["thrust_cmd"].to(device)
        omega = batch["gyro"].to(device)
        alpha_gt = batch["alpha_gt"].to(device)
        beta_gt = batch["beta_gt"].to(device)

        batch_size, n_steps, channels, window = buffers.shape
        f_res = model(buffers.reshape(batch_size * n_steps, channels, window))
        f_res = f_res.reshape(batch_size, n_steps, 3)
        thrust_corrected = thrust_cmd + f_res

        alpha_hat, beta_hat, _ = preintegrate(thrust_corrected, omega, dt)
        loss = F.mse_loss(alpha_hat, alpha_gt) + F.mse_loss(beta_hat, beta_gt)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        total += loss.item() * batch_size
        n += batch_size
    return total / max(n, 1)


@torch.no_grad()
def validate(model, loader, device, dt=0.01):
    model.eval()
    total = 0.0
    n = 0
    for batch in loader:
        buffers = batch["buffers"].to(device)
        thrust_cmd = batch["thrust_cmd"].to(device)
        omega = batch["gyro"].to(device)
        alpha_gt = batch["alpha_gt"].to(device)
        beta_gt = batch["beta_gt"].to(device)

        batch_size, n_steps, channels, window = buffers.shape
        f_res = model(buffers.reshape(batch_size * n_steps, channels, window))
        f_res = f_res.reshape(batch_size, n_steps, 3)
        alpha_hat, beta_hat, _ = preintegrate(thrust_cmd + f_res, omega, dt)
        loss = F.mse_loss(alpha_hat, alpha_gt) + F.mse_loss(beta_hat, beta_gt)
        total += loss.item() * batch_size
        n += batch_size
    return total / max(n, 1)
