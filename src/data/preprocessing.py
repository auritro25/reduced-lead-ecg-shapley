from typing import Sequence
import numpy as np
from scipy.signal import resample_poly
from math import gcd


def resample_signal(x: np.ndarray, original_fs: int, target_fs: int) -> np.ndarray:
    if original_fs == target_fs:
        return x.astype(np.float32, copy=False)
    g = gcd(int(original_fs), int(target_fs))
    up = target_fs // g
    down = original_fs // g
    y = resample_poly(x, up=up, down=down, axis=-1)
    return y.astype(np.float32)


def fix_length(x: np.ndarray, target_length: int) -> np.ndarray:
    if x.shape[-1] == target_length:
        return x
    if x.shape[-1] > target_length:
        return x[..., :target_length]
    pad = target_length - x.shape[-1]
    return np.pad(x, ((0, 0), (0, pad)), mode="constant")


def robust_normalize(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    median = np.median(x, axis=-1, keepdims=True)
    mad = np.median(np.abs(x - median), axis=-1, keepdims=True)
    scale = 1.4826 * mad + eps
    return ((x - median) / scale).astype(np.float32)
