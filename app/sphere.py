"""360-degree equirectangular panorama and PhotoSphere pipeline for SharpSplatStudio.

Converts an equirectangular image (full 360x180 with or without GPano metadata, or partial
with GPano) into configurable pinhole views (4/6/8 horizontal sides, optional zenith/nadir
and symmetric pole cutoff), optionally applies in-memory tonal/sharpening enhancement and
Richardson-Lucy motion deblur in pure NumPy, aligns depth scales via DA360 (spatial grid +
detail blend) or overlap constraints (bilinear field + depth-layer curve), clips by spherical
Voronoi, and prunes by projected visual contribution.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image, ImageFilter, ImageOps

MAX_SPLATS = 2_800_000

DEFAULT_360_SETTINGS: dict = {
    "alignment": "da360",     # "da360" | "overlap" | "none"
    "sides": 6,               # 4 | 6 | 8 horizontal faces
    "poles": True,            # True = include zenith and nadir; False = horizontal ring only
    "overlap": 10.0,          # horizontal overlap degrees in ring mode (2..35)
    "pole_cutoff": 0.0,       # 0..40 % symmetric top/bottom crop (removes tripod / selfie stick)
    "grid": 8,                # 1..64 horizontal cells for DA360 scale grid
    "detail": 0,              # 0..100 % blend with per-point raw scale in DA360
    "enhance": "none",        # "none" | "soft" | "classic"
    "deblur": "none",         # "none" | "low" | "medium" | "high"
    "clean_edges": False,     # remove depth-discontinuity flying pixels and ray-aligned needles
}

_DEBLUR_PROFILES = {
    "low": (7, 5, 0.35, 2),
    "medium": (11, 7, 0.50, 3),
    "high": (15, 9, 0.65, 4),
}
_DEBLUR_ANGLES = (0.0, 30.0, 45.0, 60.0, 90.0, 120.0, 135.0, 150.0)


def normalize_360_settings(raw: Mapping | None = None) -> dict:
    """Return a validated, clamped 360 settings dictionary."""
    d = dict(DEFAULT_360_SETTINGS)
    if isinstance(raw, Mapping):
        d.update({k: v for k, v in raw.items() if k in d})
    al = str(d["alignment"]).strip().lower()
    d["alignment"] = al if al in ("da360", "overlap", "none") else "da360"
    try:
        sides = int(d["sides"])
    except (TypeError, ValueError):
        sides = 6
    d["sides"] = sides if sides in (4, 6, 8) else 6
    d["poles"] = bool(d["poles"])
    try:
        d["overlap"] = round(float(np.clip(float(d["overlap"]), 2.0, 35.0)), 1)
    except (TypeError, ValueError):
        d["overlap"] = 10.0
    try:
        d["pole_cutoff"] = round(float(np.clip(float(d["pole_cutoff"]), 0.0, 40.0)), 1)
    except (TypeError, ValueError):
        d["pole_cutoff"] = 0.0
    try:
        d["grid"] = int(np.clip(int(round(float(d["grid"]))), 1, 64))
    except (TypeError, ValueError):
        d["grid"] = 8
    try:
        d["detail"] = int(np.clip(int(round(float(d["detail"]))), 0, 100))
    except (TypeError, ValueError):
        d["detail"] = 0
    enh = str(d["enhance"]).strip().lower()
    d["enhance"] = enh if enh in ("none", "soft", "classic") else "none"
    deb = str(d["deblur"]).strip().lower()
    d["deblur"] = deb if deb in ("none", "low", "medium", "high") else "none"
    d["clean_edges"] = bool(d["clean_edges"])
    return d


@dataclass(frozen=True)
class SphereInfo:
    full_w: int
    full_h: int
    crop_w: int
    crop_h: int
    crop_left: int
    crop_top: int

    @property
    def full_360(self) -> bool:
        return self.crop_w >= self.full_w - 2


_PILLOW_XMP_EXTS = {".png", ".webp", ".avif", ".heic", ".heif", ".hif", ".tif", ".tiff"}


def is_2to1_aspect(width: int, height: int) -> bool:
    """Return True if dimensions match a 2:1 equirectangular panorama aspect ratio."""
    return width > 0 and height > 0 and abs(width / height - 2.0) <= 0.04


def detect_sphere(path: Path, size: tuple[int, int] | None = None, allow_2to1: bool = False) -> SphereInfo | None:
    """Detect an equirectangular PhotoSphere/panorama via GPano XMP (or 2:1 aspect when allow_2to1=True)."""
    xmp = ""
    try:
        with open(path, "rb") as f:
            header = f.read(131_072)
    except OSError:
        return None
    m = re.search(rb"<x:xmpmeta.*?</x:xmpmeta>", header, re.S)
    if m:
        xmp = m.group(0).decode("utf-8", errors="ignore")
    w, h = size or (0, 0)
    # Only open with Pillow when XMP exists without size, format exposes XMP metadata, or 2:1 check is needed.
    if (not xmp and (path.suffix.lower() in _PILLOW_XMP_EXTS or allow_2to1)) or (xmp and not (w and h)):
        try:
            with Image.open(path) as im:
                if not xmp:
                    raw_xmp = im.info.get("xmp")
                    if isinstance(raw_xmp, bytes):
                        xmp = raw_xmp.decode("utf-8", errors="ignore")
                    elif isinstance(raw_xmp, str):
                        xmp = raw_xmp
                if not (w and h):
                    w, h = im.size
        except Exception:  # e.g. RAW files Pillow cannot decode
            if not (w and h):
                return None
    has_gpano = bool(xmp and re.search(
        r"GPano:ProjectionType\s*=\s*[\"']equirectangular[\"']|<GPano:ProjectionType>\s*equirectangular", xmp, re.I
    ))
    if not has_gpano:
        if allow_2to1 and is_2to1_aspect(w, h):
            return SphereInfo(w, h, w, h, 0, 0)
        return None

    def field(name: str) -> int | None:
        hit = re.search(rf"GPano:{name}\s*=\s*[\"'](\d+)[\"']|<GPano:{name}>\s*(\d+)", xmp)
        return int(hit.group(1) or hit.group(2)) if hit else None

    full_w = field("FullPanoWidthPixels") or w
    full_h = field("FullPanoHeightPixels") or (full_w // 2)
    crop_w = field("CroppedAreaImageWidthPixels") or w
    crop_h = field("CroppedAreaImageHeightPixels") or h
    crop_left = field("CroppedAreaLeftPixels") or 0
    crop_top = field("CroppedAreaTopPixels") or 0
    # Require genuinely wide panoramas (>= 120 deg horizontal) to avoid mis-tagged regular photos.
    if full_w <= 0 or full_h <= 0 or crop_w <= 0 or crop_h <= 0 or crop_w / full_w < 1 / 3:
        return None
    if crop_w < full_w - 2:  # partial panorama: center horizontally since viewer starts facing forward
        crop_left = (full_w - crop_w) // 2
    return SphereInfo(full_w, full_h, crop_w, crop_h, crop_left, crop_top)


@dataclass(frozen=True)
class Face:
    name: str
    R: np.ndarray     # (3, 3) float64: columns = [right, down, forward] in OpenCV world (+X right, +Y down, +Z forward)
    width: int
    height: int
    f_px: float


def build_sphere_faces(sides: int = 6, poles: bool = True, overlap: float = 10.0,
                       pole_cutoff: float = 0.0) -> list[Face]:
    """Build pinhole faces around the horizon (4/6/8) plus optional zenith and nadir."""
    sides = sides if sides in (4, 6, 8) else 6
    pole_cutoff = float(np.clip(pole_cutoff, 0.0, 40.0))
    use_poles = bool(poles) and pole_cutoff <= 0.01
    faces: list[Face] = []

    if use_poles:
        # Horizon ring + zenith/nadir covering all spherical Voronoi corners with generous overlap.
        if sides == 6:
            width, height, f_h, f_p = 1280, 1536, 690.0, 560.0
        elif sides == 4:
            width, height, f_h, f_p = 1536, 1536, 560.0, 560.0
        else:  # 8
            width, height, f_h, f_p = 1088, 1536, 760.0, 560.0
        for i in range(sides):
            yaw = math.radians(i * (360.0 / sides))
            s, c = math.sin(yaw), math.cos(yaw)
            R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
            faces.append(Face(f"h{int(round(i * 360.0 / sides))}", R, width, height, f_h))
        R_zenith = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        R_nadir = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
        faces.append(Face("zenith", R_zenith, 1536, 1536, f_p))
        faces.append(Face("nadir", R_nadir, 1536, 1536, f_p))
        return faces

    # Horizontal ring only: FOV = 360/N + overlap, symmetric vertical trim by pole_cutoff.
    span = 360.0 / sides
    fov_h = min(168.0, span + max(2.0, float(overlap)))
    width = 1536
    f_h = (width * 0.5) / math.tan(math.radians(fov_h) * 0.5)
    lat_max = math.radians(60.0 * (1.0 - 2.0 * pole_cutoff / 100.0))
    height = int(np.clip(round(2.0 * f_h * math.tan(max(math.radians(12.0), lat_max))), 384, 2048))
    height += height % 2
    for i in range(sides):
        yaw = math.radians(i * span)
        s, c = math.sin(yaw), math.cos(yaw)
        R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
        faces.append(Face(f"h{int(round(i * span))}", R, width, height, f_h))
    return faces


# ----------------------------------------------------------------------------
# Lightweight in-memory enhancement and Richardson-Lucy motion deblur
# ----------------------------------------------------------------------------

def enhance_image(img: np.ndarray, mode: str = "none") -> np.ndarray:
    """In-memory tonal and sharpening enhancement ('none' | 'soft' | 'classic')."""
    if mode not in ("soft", "classic"):
        return img
    im = Image.fromarray(img)
    im = ImageOps.autocontrast(im, cutoff=0.4 if mode == "soft" else 0.8)
    arr = np.asarray(im, dtype=np.uint8)
    mean_luma = float((0.299 * arr[::4, ::4, 0] + 0.587 * arr[::4, ::4, 1] + 0.114 * arr[::4, ::4, 2]).mean()) / 255.0
    if 0.05 < mean_luma < 0.95:
        gamma = float(np.clip(math.log(0.5) / math.log(mean_luma), 0.6, 1.7))
        lut = np.clip(np.rint(np.power(np.linspace(0.0, 1.0, 256), gamma) * 255.0), 0, 255).astype(np.uint8)
        im = Image.fromarray(lut[arr])
    if mode == "classic":
        smooth = im.filter(ImageFilter.MedianFilter(size=3))
        im = Image.blend(im, smooth, 0.35)
        im = im.filter(ImageFilter.UnsharpMask(radius=1.2, percent=90, threshold=4))
    else:
        im = im.filter(ImageFilter.UnsharpMask(radius=1.6, percent=120, threshold=4))
    return np.asarray(im, dtype=np.uint8)


def _motion_psf(length: int, angle_deg: float) -> np.ndarray:
    """Anti-aliased rotated linear motion PSF kernel in pure NumPy (sums to 1)."""
    size = max(3, int(length) | 1)
    c = size // 2
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx, dy = xx - c, yy - c
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    along = dx * ca + dy * sa
    perp = np.abs(-dx * sa + dy * ca)
    half = length * 0.5
    k = np.clip(1.0 - perp, 0.0, 1.0) * np.clip(half + 0.5 - np.abs(along), 0.0, 1.0)
    s = float(k.sum())
    if s <= 1e-8:
        k[c, c] = 1.0
        s = 1.0
    return (k / s).astype(np.float32)


def _conv2d_fft(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2D 'same' convolution with edge padding via rfft2 (no wrap-around artifacts)."""
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="edge")
    fh = (padded.shape[0] + kh - 1 + 7) & ~7
    fw = (padded.shape[1] + kw - 1 + 7) & ~7
    out = np.fft.irfft2(np.fft.rfft2(padded, s=(fh, fw)) * np.fft.rfft2(kernel, s=(fh, fw)), s=(fh, fw))
    return out[kh - 1:kh - 1 + img.shape[0], kw - 1:kw - 1 + img.shape[1]].astype(np.float32)


def _rl_deblur(luma: np.ndarray, psf: np.ndarray, iterations: int) -> np.ndarray:
    obs = np.clip(luma, 0.0, 1.0).astype(np.float32, copy=False)
    est = obs.copy()
    psf_inv = psf[::-1, ::-1].copy()
    for _ in range(max(1, iterations)):
        conv = _conv2d_fft(est, psf)
        rel = obs / np.maximum(conv, 1e-5)
        est = np.clip(est * _conv2d_fft(rel, psf_inv), 0.0, 1.0)
    return est


def _laplacian_variance(img: np.ndarray) -> float:
    lap = -4.0 * img[1:-1, 1:-1] + img[:-2, 1:-1] + img[2:, 1:-1] + img[1:-1, :-2] + img[1:-1, 2:]
    return float(lap.var())


def deblur_image(img: np.ndarray, strength: str = "none") -> np.ndarray:
    """Richardson-Lucy motion deconvolution on luminance with automatic angle selection."""
    profile = _DEBLUR_PROFILES.get(strength)
    if profile is None:
        return img
    length, iters, blend, prev_iters = profile
    rgb = img.astype(np.float32) / 255.0
    # RGB -> YCbCr (BT.601)
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    cb = -0.168736 * rgb[..., 0] - 0.331264 * rgb[..., 1] + 0.5 * rgb[..., 2]
    cr = 0.5 * rgb[..., 0] - 0.418688 * rgb[..., 1] - 0.081312 * rgb[..., 2]

    # Estimate dominant motion angle on a downsampled preview (longest side <= 512).
    step = max(1, max(y.shape) // 512)
    preview = y[::step, ::step]
    best_ang, best_score = 0.0, -1.0
    for ang in _DEBLUR_ANGLES:
        score = _laplacian_variance(_rl_deblur(preview, _motion_psf(length, ang), prev_iters))
        if score > best_score:
            best_score, best_ang = score, ang

    y_restored = _rl_deblur(y, _motion_psf(length, best_ang), iters)
    y_out = np.clip((1.0 - blend) * y + blend * y_restored, 0.0, 1.0)
    r = y_out + 1.402 * cr
    g = y_out - 0.344136 * cb - 0.714136 * cr
    b = y_out + 1.772 * cb
    return np.clip(np.rint(np.stack([r, g, b], axis=-1) * 255.0), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# Equirectangular <-> pinhole projection
# ----------------------------------------------------------------------------

def _to_equirect(dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, info: SphereInfo) -> tuple[np.ndarray, np.ndarray]:
    """Unit OpenCV world directions -> full (uncropped) equirectangular pixel coordinates."""
    lon = np.arctan2(dx, dz)  # [-pi, pi]
    lat = np.arcsin(np.clip(-dy, -1.0, 1.0))  # [-pi/2, pi/2]
    px = (lon / np.float32(2.0 * math.pi) + np.float32(0.5)) * np.float32(info.full_w) - np.float32(0.5)
    py = (np.float32(0.5) - lat / np.float32(math.pi)) * np.float32(info.full_h) - np.float32(0.5)
    return px, py


def _face_sample_coords(face: Face, info: SphereInfo, w_in: int, h_in: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = (np.arange(face.width, dtype=np.float32) + 0.5 - face.width * 0.5) / np.float32(face.f_px)
    ys = (np.arange(face.height, dtype=np.float32) + 0.5 - face.height * 0.5) / np.float32(face.f_px)
    gx, gy = np.meshgrid(xs, ys)
    inv = np.float32(1.0) / np.sqrt(gx * gx + gy * gy + np.float32(1.0))
    R = face.R.astype(np.float32)
    dx = (gx * R[0, 0] + gy * R[0, 1] + R[0, 2]) * inv
    dy = (gx * R[1, 0] + gy * R[1, 1] + R[1, 2]) * inv
    dz = (gx * R[2, 0] + gy * R[2, 1] + R[2, 2]) * inv
    px, py = _to_equirect(dx, dy, dz, info)

    sx = np.float32(w_in / max(1, info.crop_w))
    sy = np.float32(h_in / max(1, info.crop_h))
    ix = (px - np.float32(info.crop_left)) * sx
    iy = (py - np.float32(info.crop_top)) * sy
    if info.full_360:
        ix = np.mod(ix, np.float32(w_in))
        valid = (iy >= 0) & (iy <= h_in - 1)
    else:
        valid = (ix >= 0) & (ix <= w_in - 1) & (iy >= 0) & (iy <= h_in - 1)
    return ix, iy, valid


def project_face(pano: np.ndarray, info: SphereInfo, face: Face) -> tuple[np.ndarray, float]:
    """Project an equirectangular panorama to a pinhole face. Returns (uint8 image, valid fraction)."""
    h_in, w_in = pano.shape[:2]
    ix, iy, valid = _face_sample_coords(face, info, w_in, h_in)
    coverage = float(valid.mean())
    if coverage < 0.05:
        return np.empty((0, 0, 3), np.uint8), coverage

    x0 = np.floor(ix).astype(np.int32)
    y0 = np.floor(iy).astype(np.int32)
    fx = (ix - x0)[..., None]
    fy = (iy - y0)[..., None]
    if info.full_360:
        x0 = np.mod(x0, w_in)
        x1 = np.mod(x0 + 1, w_in)
    else:
        x0 = np.clip(x0, 0, w_in - 1)
        x1 = np.clip(x0 + 1, 0, w_in - 1)
    y0 = np.clip(y0, 0, h_in - 1)
    y1 = np.clip(y0 + 1, 0, h_in - 1)

    c00 = pano[y0, x0].astype(np.float32)
    c10 = pano[y0, x1].astype(np.float32)
    c01 = pano[y1, x0].astype(np.float32)
    c11 = pano[y1, x1].astype(np.float32)
    out = (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy
    if not info.full_360:
        out *= valid[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), coverage


def project_scalar_map(pano_map: np.ndarray, info: SphereInfo, face: Face) -> np.ndarray:
    """Project an equirectangular scalar map (e.g. DA360 disparity) onto a pinhole face."""
    h_in, w_in = pano_map.shape[:2]
    ix, iy, _ = _face_sample_coords(face, info, w_in, h_in)
    x0 = np.floor(ix).astype(np.int32)
    y0 = np.floor(iy).astype(np.int32)
    fx = ix - x0
    fy = iy - y0
    if info.full_360:
        x0 = np.mod(x0, w_in)
        x1 = np.mod(x0 + 1, w_in)
    else:
        x0 = np.clip(x0, 0, w_in - 1)
        x1 = np.clip(x0 + 1, 0, w_in - 1)
    y0 = np.clip(y0, 0, h_in - 1)
    y1 = np.clip(y0 + 1, 0, h_in - 1)
    c00, c10 = pano_map[y0, x0], pano_map[y0, x1]
    c01, c11 = pano_map[y1, x0], pano_map[y1, x1]
    return ((c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy).astype(np.float32)


def save_depth_map(disp: np.ndarray, path: Path) -> None:
    """Save a false-color visualization of DA360 disparity (near=warm, far=cool)."""
    valid = disp[np.isfinite(disp) & (disp > 0)]
    if valid.size == 0:
        norm = np.zeros_like(disp, dtype=np.float32)
    else:
        lo, hi = np.quantile(valid, [0.02, 0.98])
        norm = np.clip((disp - lo) / max(float(hi - lo), 1e-8), 0.0, 1.0).astype(np.float32)
    hue = ((1.0 - norm) * 170.0).astype(np.uint8)
    hsv = np.stack([hue, np.full_like(hue, 220), np.full_like(hue, 230)], axis=-1)
    Image.fromarray(hsv, mode="HSV").convert("RGB").save(path, "JPEG", quality=88)


# ----------------------------------------------------------------------------
# Scale alignment: DA360 (spatial grid + detail) and Overlap (bilinear + depth layers)
# ----------------------------------------------------------------------------

def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply wxyz quaternions: q1 (4,) by q2 (N, 4)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1).astype(np.float32)


def _bilinear_sample(grid: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    h, w = grid.shape
    x0 = np.clip(np.floor(px).astype(np.int32), 0, w - 1)
    y0 = np.clip(np.floor(py).astype(np.int32), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    wx = np.clip(px - x0, 0.0, 1.0).astype(np.float32)
    wy = np.clip(py - y0, 0.0, 1.0).astype(np.float32)
    return (
        grid[y0, x0] * (1 - wx) * (1 - wy) + grid[y0, x1] * wx * (1 - wy)
        + grid[y1, x0] * (1 - wx) * wy + grid[y1, x1] * wx * wy
    ).astype(np.float32)


def _da360_face_scale(pos_l: np.ndarray, disp_face: np.ndarray, face: Face,
                      grid_res: int = 8, detail: int = 0) -> np.ndarray:
    """Compute per-Gaussian scale aligning SHARP radii to DA360 disparity (NxN grid + detail blend)."""
    n = len(pos_l)
    gx_n = max(1, int(grid_res))
    gy_n = max(1, int(round(gx_n * (face.height / max(1, face.width)))))
    z = pos_l[:, 2]
    r = np.linalg.norm(pos_l, axis=1)
    px = (pos_l[:, 0] / np.clip(z, 1e-6, None)) * np.float32(face.f_px) + np.float32(face.width * 0.5 - 0.5)
    py = (pos_l[:, 1] / np.clip(z, 1e-6, None)) * np.float32(face.f_px) + np.float32(face.height * 0.5 - 0.5)
    valid = (z > 1e-6) & (px >= 0) & (px <= face.width - 1) & (py >= 0) & (py <= face.height - 1)
    if int(valid.sum()) < 64:
        return np.ones(n, dtype=np.float32)

    ref_disp = _bilinear_sample(disp_face, px[valid], py[valid])
    ok = np.isfinite(ref_disp) & (ref_disp > 1e-6) & (r[valid] > 1e-6)
    if int(ok.sum()) < 64:
        return np.ones(n, dtype=np.float32)

    raw_s = (1.0 / ref_disp[ok]) / r[valid][ok]
    lo, hi = np.quantile(raw_s, [0.05, 0.95])
    trimmed = raw_s[(raw_s >= lo) & (raw_s <= hi)]
    med = float(np.median(trimmed)) if trimmed.size else float(np.median(raw_s))

    px_ok, py_ok = px[valid][ok], py[valid][ok]
    cw, ch = face.width / gx_n, face.height / gy_n
    bx = np.clip((px_ok / cw).astype(np.int32), 0, gx_n - 1)
    by = np.clip((py_ok / ch).astype(np.int32), 0, gy_n - 1)
    cell = by * gx_n + bx
    order = np.argsort(cell)
    cell_sorted, val_sorted = cell[order], raw_s[order]
    uniq, starts, counts = np.unique(cell_sorted, return_index=True, return_counts=True)
    grid = np.full((gy_n, gx_n), med, dtype=np.float32)
    for c_id, start, cnt in zip(uniq, starts, counts):
        if cnt < 8:
            continue
        sub = val_sorted[start:start + cnt]
        cl, ch_ = np.quantile(sub, [0.1, 0.9])
        st = sub[(sub >= cl) & (sub <= ch_)]
        if st.size:
            grid[c_id // gx_n, c_id % gx_n] = float(np.median(st))
    grid = np.clip(grid, med * 0.1, med * 10.0)

    gx_c = np.clip(px, 0, face.width - 1) / cw - 0.5
    gy_c = np.clip(py, 0, face.height - 1) / ch - 0.5
    smooth = _bilinear_sample(grid, gx_c, gy_c)
    dw = float(np.clip(detail / 100.0, 0.0, 1.0))
    if dw > 0.0:
        per_point = np.full(n, med, dtype=np.float32)
        valid_idx = np.flatnonzero(valid)
        per_point[valid_idx[ok]] = np.clip(raw_s, med * 0.1, med * 10.0)
        scale = smooth * (1.0 - dw) + per_point * dw
    else:
        scale = smooth
    scale[~valid] = med
    return scale.astype(np.float32)


def _depth_grid(pos_local: np.ndarray, op: np.ndarray, face: Face, side: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Compact (side x side) opacity-weighted log(radius) grid for overlap alignment."""
    z = pos_local[:, 2]
    r = np.linalg.norm(pos_local, axis=1)
    tx = (face.width * 0.5) / face.f_px
    ty = (face.height * 0.5) / face.f_px
    m = (z > 0.2) & (r > 0.3) & (r < 30.0) & (op > 0.35)
    if not np.any(m):
        return np.zeros((side, side), np.float64), np.zeros((side, side), np.float64)
    u = (pos_local[m, 0] / z[m]) / tx
    v = (pos_local[m, 1] / z[m]) / ty
    inside = (np.abs(u) <= 1.0) & (np.abs(v) <= 1.0)
    u, v, rm, om = u[inside], v[inside], r[m][inside], op[m][inside]
    bx = np.clip(((u + 1.0) * 0.5 * side).astype(np.int32), 0, side - 1)
    by = np.clip(((v + 1.0) * 0.5 * side).astype(np.int32), 0, side - 1)
    idx = by * side + bx
    weights = np.bincount(idx, weights=om, minlength=side * side).reshape(side, side)
    sums = np.bincount(idx, weights=om * np.log(rm), minlength=side * side).reshape(side, side)
    valid = weights > 0.5
    log_r = np.zeros_like(sums)
    log_r[valid] = sums[valid] / weights[valid]
    return log_r, valid


def _align_overlap_scales(faces: list[Face], gaussians: list[dict[str, np.ndarray]],
                          side: int = 48) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray] | None]]:
    """Solve per-face bilinear log_s(u, v) field and depth-layer standardization curves from overlaps."""
    m = len(faces)
    if m <= 1:
        return np.zeros((m, 4), np.float64), [None] * m
    grids = [_depth_grid(g["mean_vectors"], g["opacities"], f, side) for f, g in zip(faces, gaussians)]
    coords = (np.arange(side, dtype=np.float64) + 0.5) / side * 2.0 - 1.0
    gu, gv = np.meshgrid(coords, coords)

    rows_A, rows_b, overlap_pairs = [], [], []
    for i in range(m):
        fi = faces[i]
        txi, tyi = (fi.width * 0.5) / fi.f_px, (fi.height * 0.5) / fi.f_px
        log_ri, vali = grids[i]
        if not np.any(vali):
            continue
        ui, vi = gu[vali], gv[vali]
        ray_i = np.stack([ui * txi, vi * tyi, np.ones_like(ui)], axis=-1)
        ray_w = ray_i @ fi.R.T
        ri_vals = log_ri[vali]

        for j in range(i + 1, m):
            fj = faces[j]
            txj, tyj = (fj.width * 0.5) / fj.f_px, (fj.height * 0.5) / fj.f_px
            log_rj, valj = grids[j]
            if not np.any(valj):
                continue
            ray_j = ray_w @ fj.R
            front = ray_j[:, 2] > 0.1
            if not np.any(front):
                continue
            uj = (ray_j[front, 0] / ray_j[front, 2]) / txj
            vj = (ray_j[front, 1] / ray_j[front, 2]) / tyj
            in_j = (np.abs(uj) < 0.96) & (np.abs(vj) < 0.96)
            if in_j.sum() < 12:
                continue
            bx = np.clip(((uj[in_j] + 1.0) * 0.5 * side).astype(np.int32), 0, side - 1)
            by = np.clip(((vj[in_j] + 1.0) * 0.5 * side).astype(np.int32), 0, side - 1)
            ok = valj[by, bx]
            if ok.sum() < 12:
                continue
            u1, v1 = ui[front][in_j][ok], vi[front][in_j][ok]
            u2, v2 = uj[in_j][ok], vj[in_j][ok]
            lr1, lr2 = ri_vals[front][in_j][ok], log_rj[by[ok], bx[ok]]
            diff = lr2 - lr1
            med = float(np.median(diff))
            mad = float(np.median(np.abs(diff - med))) + 1e-3
            inliers = np.abs(diff - med) <= max(0.15, 2.5 * mad)
            if inliers.sum() < 8:
                continue
            u1, v1, u2, v2, diff = u1[inliers], v1[inliers], u2[inliers], v2[inliers], diff[inliers]
            overlap_pairs.append((i, j, u1, v1, u2, v2, lr1[inliers], lr2[inliers]))
            block = np.zeros((len(diff), 4 * m), np.float64)
            block[:, 4 * i:4 * i + 4] = np.stack([np.ones_like(u1), u1, v1, u1 * v1], axis=-1)
            block[:, 4 * j:4 * j + 4] = -np.stack([np.ones_like(u2), u2, v2, u2 * v2], axis=-1)
            w_pair = 1.0 / math.sqrt(len(diff))
            rows_A.append(block * w_pair)
            rows_b.append(diff * w_pair)

    if not rows_A:
        return np.zeros((m, 4), np.float64), [None] * m

    A = np.vstack(rows_A)
    b = np.concatenate(rows_b)
    reg_rows = []
    anchor = np.zeros(4 * m, np.float64)
    anchor[0::4] = 1.0
    reg_rows.append(anchor * 2.0)
    for k in range(m):
        for p, weight in ((0, 0.05), (1, 0.35), (2, 0.35), (3, 0.55)):
            row = np.zeros(4 * m, np.float64)
            row[4 * k + p] = weight
            reg_rows.append(row)
    c, *_ = np.linalg.lstsq(np.vstack([A, np.array(reg_rows)]), np.concatenate([b, np.zeros(len(reg_rows))]), rcond=None)
    coefs = c.reshape(m, 4)

    # Second pass: smooth depth-layer standardization curve on residuals after bilinear alignment.
    lr_samples: list[list[np.ndarray]] = [[] for _ in range(m)]
    ds_samples: list[list[np.ndarray]] = [[] for _ in range(m)]
    for i, j, u1, v1, u2, v2, lr1, lr2 in overlap_pairs:
        ci, cj = coefs[i], coefs[j]
        s1 = np.clip(ci[0] + ci[1] * u1 + ci[2] * v1 + ci[3] * u1 * v1, -0.5, 0.5)
        s2 = np.clip(cj[0] + cj[1] * u2 + cj[2] * v2 + cj[3] * u2 * v2, -0.5, 0.5)
        res = (lr2 + s2) - (lr1 + s1)
        lr_samples[i].append(lr1 + s1)
        ds_samples[i].append(0.5 * res)
        lr_samples[j].append(lr2 + s2)
        ds_samples[j].append(-0.5 * res)

    curves: list[tuple[np.ndarray, np.ndarray] | None] = [None] * m
    for k in range(m):
        if not lr_samples[k]:
            continue
        lr = np.concatenate(lr_samples[k])
        ds = np.concatenate(ds_samples[k])
        if lr.size < 24:
            continue
        lo, hi = np.quantile(lr, [0.05, 0.95])
        if hi - lo < 0.1:
            continue
        edges = np.linspace(lo, hi, 7)
        centers = 0.5 * (edges[:-1] + edges[1:])
        knots = np.full(6, np.nan, dtype=np.float64)
        base = float(np.median(ds))
        for bi in range(6):
            sel = (lr >= edges[bi]) & (lr <= edges[bi + 1] if bi == 5 else lr < edges[bi + 1])
            if int(sel.sum()) >= 6:
                knots[bi] = float(np.median(ds[sel])) - base
        ok_k = np.isfinite(knots)
        if int(ok_k.sum()) < 2:
            continue
        knots = np.interp(centers, centers[ok_k], knots[ok_k])
        p = np.pad(knots, 1, mode="edge")
        knots = np.clip((p[:-2] + 2.0 * p[1:-1] + p[2:]) * 0.25, -0.35, 0.35)
        curves[k] = (centers.astype(np.float32), knots.astype(np.float32))
    return coefs, curves


def _keep_covered_photo(face: Face, g: dict[str, np.ndarray], info: SphereInfo) -> dict[str, np.ndarray]:
    """Drop splats outside the actual photo coverage (uncovered ceiling, floor, or sides on partial panos)."""
    if info.full_360 and info.crop_h >= info.full_h - 2:
        return g
    d = g["mean_vectors"] @ face.R.T.astype(np.float32)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
    px, py = _to_equirect(d[:, 0], d[:, 1], d[:, 2], info)
    inside = (py >= info.crop_top - 0.5) & (py <= info.crop_top + info.crop_h - 0.5)
    if not info.full_360:
        inside &= (px >= info.crop_left - 0.5) & (px <= info.crop_left + info.crop_w - 0.5)
    return {k: v[inside] for k, v in g.items()}


def merge_sphere(faces: list[Face], gaussians: list[dict[str, np.ndarray]], info: SphereInfo | None,
                 quat_from_rot, max_splats: int = MAX_SPLATS, *,
                 alignment: str = "overlap", disp_pano: np.ndarray | None = None,
                 grid_res: int = 8, detail: int = 0) -> dict[str, np.ndarray]:
    """Align per-face scales (DA360, overlap, or none), rotate to world, clip by Voronoi, and prune."""
    # Remove hallucinated out-of-coverage splats before alignment and pruning (equirectangular only).
    if info is not None:
        gaussians = [_keep_covered_photo(f, g, info) for f, g in zip(faces, gaussians)]
    use_da360 = alignment == "da360" and disp_pano is not None
    use_overlap = alignment == "overlap" or (alignment == "da360" and disp_pano is None)

    orig_medians = [
        float(np.median(np.linalg.norm(g["mean_vectors"], axis=1)))
        for g in gaussians if len(g["mean_vectors"])
    ]
    orig_scene_med = float(np.median(orig_medians)) if orig_medians else 0.0

    coefs = np.zeros((len(faces), 4), np.float64)
    curves: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(faces)
    if use_overlap:
        coefs, curves = _align_overlap_scales(faces, gaussians)

    axes = np.stack([f.R[:, 2] for f in faces], axis=0)  # (M, 3) optical axes in world frame
    parts = {k: [] for k in ("mean_vectors", "singular_values", "quaternions", "colors", "opacities")}

    for idx, (face, g, coef, curve) in enumerate(zip(faces, gaussians, coefs, curves)):
        pos_l = g["mean_vectors"]
        z = pos_l[:, 2]
        val = z > 0.05
        if not np.any(val):
            continue
        pos_l = pos_l[val]
        sv = g["singular_values"][val]
        q_l = g["quaternions"][val]
        col = g["colors"][val]
        op = g["opacities"][val]

        if use_da360:
            disp_face = project_scalar_map(disp_pano, info, face)
            s = _da360_face_scale(pos_l, disp_face, face, grid_res=grid_res, detail=detail)
        elif use_overlap:
            tx, ty = (face.width * 0.5) / face.f_px, (face.height * 0.5) / face.f_px
            u = np.clip((pos_l[:, 0] / pos_l[:, 2]) / tx, -1.2, 1.2)
            v = np.clip((pos_l[:, 1] / pos_l[:, 2]) / ty, -1.2, 1.2)
            log_s = np.clip(coef[0] + coef[1] * u + coef[2] * v + coef[3] * u * v, -0.5, 0.5)
            if curve is not None:
                lr = np.log(np.maximum(np.linalg.norm(pos_l, axis=1), 1e-3)) + log_s
                log_s = np.clip(log_s + np.interp(lr, curve[0], curve[1]), -0.6, 0.6)
            s = np.exp(log_s).astype(np.float32)
        else:
            s = np.ones(len(pos_l), dtype=np.float32)

        pos_w = (pos_l * s[:, None]) @ face.R.T.astype(np.float32)
        # Spherical Voronoi partition: each splat belongs exclusively to the face with nearest optical axis.
        owned = np.argmax(pos_w @ axes.T.astype(np.float32), axis=1) == idx
        if not np.any(owned):
            continue
        q_face = quat_from_rot(face.R[None])[0].astype(np.float32)
        parts["mean_vectors"].append(pos_w[owned])
        parts["singular_values"].append(sv[owned] * s[owned, None])
        parts["quaternions"].append(_quat_mul(q_face, q_l[owned]))
        parts["colors"].append(col[owned])
        parts["opacities"].append(op[owned])

    merged = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    # Restore global SHARP metric median scale (essential after DA360 disparity alignment).
    if (use_da360 or use_overlap) and orig_scene_med > 1e-6 and len(merged["mean_vectors"]):
        cur_med = float(np.median(np.linalg.norm(merged["mean_vectors"], axis=1)))
        if cur_med > 1e-6:
            k_glob = np.float32(orig_scene_med / cur_med)
            merged["mean_vectors"] = merged["mean_vectors"] * k_glob
            merged["singular_values"] = merged["singular_values"] * k_glob

    n = len(merged["mean_vectors"])
    if max_splats and n > max_splats:
        r = np.maximum(np.linalg.norm(merged["mean_vectors"], axis=1), 0.1)
        # Projected screen contribution preserves foreground detail and horizon structure.
        score = merged["opacities"] * np.power(merged["singular_values"].mean(axis=1) / r, 1.5)
        keep = np.argpartition(score, -max_splats)[-max_splats:]
        merged = {k: v[keep] for k, v in merged.items()}
    return merged
