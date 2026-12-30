"""Automatic focal-length estimation for EXIF-less photos via GeoCalib (ONNX FP16).

Used only when a photo lacks camera EXIF metadata (WhatsApp, screenshots, crops, scans).
Runs geocalib_fp16.onnx (~60 MB, Apache-2.0 / CC-BY-4.0) on CPU with ONNX Runtime (~0.7 s,
0 VRAM) paired with a 3-parameter Levenberg-Marquardt pinhole solver in pure NumPy.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
from PIL import Image

LOG = logging.getLogger("sharp_splat_studio")
GEOCALIB_ONNX_NAME = "geocalib_fp16.onnx"

_SESSION = None
_SESSION_PATH: Path | None = None


def is_available(models_dir: Path) -> bool:
    return (models_dir / GEOCALIB_ONNX_NAME).exists()


def _get_session(models_dir: Path):
    global _SESSION, _SESSION_PATH
    path = models_dir / GEOCALIB_ONNX_NAME
    if not path.exists():
        return None
    if _SESSION is not None and _SESSION_PATH == path:
        return _SESSION
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    _SESSION = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    _SESSION_PATH = path
    return _SESSION


def prepare_image(im: Image.Image, short_side: int = 320, max_long: int = 640) -> tuple[np.ndarray, float, float]:
    """Resize preserving aspect ratio (short side 320, multiples of 32) -> float32 [1,3,H,W] in [0,1]."""
    w, h = im.size
    scale = short_side / float(max(1, min(w, h)))
    nw = max(32, int(round(w * scale)))
    nh = max(32, int(round(h * scale)))
    if max(nw, nh) > max_long:
        k = max_long / float(max(nw, nh))
        nw = max(32, int(round(nw * k)))
        nh = max(32, int(round(nh * k)))
    im_r = im.resize((nw, nh), Image.Resampling.BILINEAR)
    sx, sy = nw / float(w), nh / float(h)
    cw, ch = max(32, (nw // 32) * 32), max(32, (nh // 32) * 32)
    x0, y0 = (nw - cw) // 2, (nh - ch) // 2
    if cw != nw or ch != nh:
        im_r = im_r.crop((x0, y0, x0 + cw, y0 + ch))
    arr = np.asarray(im_r, dtype=np.float32) / 255.0
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None]), sx, sy


def solve_focal_lm(up_field: np.ndarray, lat_field: np.ndarray,
                   up_conf: np.ndarray, lat_conf: np.ndarray,
                   stride: int = 4, iters: int = 18) -> tuple[float, float, float]:
    """Optimize (roll, pitch, f_px) over GeoCalib perspective fields (3x3 LM in NumPy)."""
    h, w = lat_field.shape
    ys = np.arange(0, h, stride, dtype=np.float64)
    xs = np.arange(0, w, stride, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    dx = (gx - w * 0.5).ravel()
    dy = (gy - h * 0.5).ravel()

    up_obs = up_field[:, ::stride, ::stride].reshape(2, -1).T.astype(np.float64)  # (N, 2)
    lat_obs = lat_field[::stride, ::stride].ravel().astype(np.float64)            # (N,)
    wu = np.clip(up_conf[::stride, ::stride].ravel().astype(np.float64), 0.0, 1.0)
    wl = np.clip(lat_conf[::stride, ::stride].ravel().astype(np.float64), 0.0, 1.0)
    w_tot = np.concatenate([wu, wu, wl])

    # Reasonable focal bounds (vfov between 12 and 145 degrees)
    lf_min = math.log(h / (2.0 * math.tan(math.radians(145.0) * 0.5)))
    lf_max = math.log(h / (2.0 * math.tan(math.radians(12.0) * 0.5)))
    p = np.array([0.0, 0.0, float(np.clip(math.log(0.7 * max(h, w)), lf_min, lf_max))], dtype=np.float64)
    a2 = 0.1 * 0.1  # Huber threshold

    def residuals(vec: np.ndarray) -> np.ndarray:
        roll, pitch, lf = vec
        f = math.exp(lf)
        sr, cr = math.sin(roll), math.cos(roll)
        sp, cp = math.sin(pitch), math.cos(pitch)
        g0, g1, g2 = -sr * cp, -cr * cp, sp
        u, v = dx / f, dy / f
        ux, uy = g0 - g2 * u, g1 - g2 * v
        un = np.sqrt(ux * ux + uy * uy) + 1e-8
        ru_x = ux / un - up_obs[:, 0]
        ru_y = uy / un - up_obs[:, 1]
        dot = (u * g0 + v * g1 + g2) / np.sqrt(u * u + v * v + 1.0)
        lat_hat = np.arcsin(np.clip(dot, -1.0 + 1e-6, 1.0 - 1e-6))
        rl = lat_hat - lat_obs
        return np.concatenate([ru_x, ru_y, rl])

    def cost(r_vec: np.ndarray) -> float:
        e2 = r_vec * r_vec
        huber = np.where(e2 <= a2, e2, 2.0 * 0.1 * np.sqrt(e2 + 1e-12) - a2)
        return float((w_tot * huber).sum())

    r0 = residuals(p)
    c0 = cost(r0)
    lam = 1e-2
    eps = 1e-4

    for _ in range(iters):
        J = np.empty((len(r0), 3), dtype=np.float64)
        for k in range(3):
            dp = p.copy()
            dp[k] += eps
            J[:, k] = (residuals(dp) - r0) / eps
        e2 = r0 * r0
        wh = w_tot * np.where(e2 <= a2, 1.0, 0.1 / np.sqrt(e2 + 1e-12))
        Jw = J * wh[:, None]
        H = J.T @ Jw
        grad = Jw.T @ r0
        H_d = H + np.diag(np.maximum(np.diag(H) * lam, 1e-6))
        try:
            delta = -np.linalg.solve(H_d, grad)
        except np.linalg.LinAlgError:
            break
        p_new = p + delta
        p_new[0] = float(np.clip(p_new[0], -math.pi * 0.5, math.pi * 0.5))
        p_new[1] = float(np.clip(p_new[1], -math.pi * 0.45, math.pi * 0.45))
        p_new[2] = float(np.clip(p_new[2], lf_min, lf_max))
        r_new = residuals(p_new)
        c_new = cost(r_new)
        if c_new < c0:
            improv = abs(c0 - c_new) / max(c0, 1e-9)
            p, r0, c0 = p_new, r_new, c_new
            lam = max(1e-6, lam * 0.25)
            if improv < 1e-5:
                break
        else:
            lam = min(1e4, lam * 10.0)
            if lam >= 1e4:
                break

    return float(math.exp(p[2])), float(math.degrees(p[0])), float(math.degrees(p[1]))


def estimate_focal_35mm(im: Image.Image, models_dir: Path) -> float | None:
    """Estimate 35mm-equivalent focal length for an EXIF-less photo using geocalib_fp16.onnx."""
    ses = _get_session(models_dir)
    if ses is None:
        return None
    try:
        w_orig, h_orig = im.size
        x, sx, sy = prepare_image(im)
        up, lat, uc, lc = ses.run(["up_field", "latitude_field", "up_confidence", "latitude_confidence"], {"image": x})
        f_resized, _roll, _pitch = solve_focal_lm(up[0], np.squeeze(lat), np.squeeze(uc), np.squeeze(lc))
        f_orig = f_resized / max(1e-6, 0.5 * (sx + sy))
        f35 = f_orig * math.hypot(36.0, 24.0) / math.hypot(w_orig, h_orig)
        if not math.isfinite(f35):
            return None
        return round(float(np.clip(f35, 14.0, 150.0)), 1)
    except Exception:  # noqa: BLE001
        LOG.exception("Failed to estimate focal length with GeoCalib")
        return None
