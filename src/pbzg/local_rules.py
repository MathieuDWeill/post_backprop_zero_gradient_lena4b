"""Alternative local rules included for ablation, not as hidden trainers."""
from __future__ import annotations

import numpy as np


def saturating_add_i8(values: np.ndarray, delta: int) -> np.ndarray:
    return np.clip(values.astype(np.int16) + int(delta), -127, 127).astype(np.int8)


def hebbian_binary_update(table: np.ndarray, pos_idx: np.ndarray, neg_idx: np.ndarray, step: int) -> None:
    table[pos_idx] = saturating_add_i8(table[pos_idx], step)
    table[neg_idx] = saturating_add_i8(table[neg_idx], -step)


def oja_like_local_update(table: np.ndarray, idx: np.ndarray, activation: int, rate: int = 1) -> None:
    # Integer Oja-style stabilizer: increase active cells then shrink touched cells
    # very slightly when they saturate. It is local because it only sees touched
    # cells and the current scalar activation.
    vals = table[idx].astype(np.int16)
    vals = vals + int(rate) * int(np.sign(activation) or 1)
    vals = np.where(np.abs(vals) > 96, vals * 127 // 128, vals)
    table[idx] = np.clip(vals, -127, 127).astype(np.int8)


def local_margin_loss(pos: int, neg: int, channels: int) -> float:
    import math
    return float(math.log1p(math.exp(-(int(pos) - int(neg)) / max(1, int(channels)))))
