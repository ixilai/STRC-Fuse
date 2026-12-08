"""Fusion evaluation metrics (no-reference) and temporal consistency metric.

All functions accept numpy arrays in [0,1] unless noted.
"""
import numpy as np


def _to_uint8(img):
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def entropy(img):
    u = _to_uint8(img)
    hist, _ = np.histogram(u, bins=256, range=(0, 255))
    p = hist.astype(np.float64) / max(u.size, 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def std_dev(img):
    return float(np.std(img * 255.0))


def spatial_frequency(img):
    x = img * 255.0
    rf = np.diff(x, axis=1)
    cf = np.diff(x, axis=0)
    return float(np.sqrt((rf ** 2).mean() + (cf ** 2).mean()))


def avg_gradient(img):
    x = img * 255.0
    gx = np.diff(x, axis=1)
    gy = np.diff(x, axis=0)
    g = np.sqrt((gx[:-1, :] ** 2 + gy[:, :-1] ** 2) / 2.0)
    return float(g.mean())


def mutual_information(a, b, bins=256):
    a_u = _to_uint8(a).ravel()
    b_u = _to_uint8(b).ravel()
    hist, _, _ = np.histogram2d(a_u, b_u, bins=bins, range=[[0, 255], [0, 255]])
    p = hist / max(hist.sum(), 1)
    px = p.sum(axis=1, keepdims=True)
    py = p.sum(axis=0, keepdims=True)
    mask = p > 0
    return float((p[mask] * np.log(p[mask] / (px @ py)[mask] + 1e-12)).sum())


def temporal_l1(frames):
    # frames: [T, H, W] in [0,1]
    if frames.shape[0] < 2:
        return 0.0
    return float(np.mean(np.abs(frames[1:] - frames[:-1])))
