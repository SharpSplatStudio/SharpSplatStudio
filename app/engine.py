"""SharpSplatStudio inference engine: loads Apple's SHARP ONNX FP16 model once and converts photos to 3D splats.

Inference runs via ONNX Runtime (TensorRT RTX, DirectML, or CPU) on sharp_fp16.onnx exported by
tools/convert_sharp.py. Pre/post-processing is a pure-NumPy port of apple/ml-sharp (without PyTorch).
Setting SHARP_SPLAT_STUDIO_MOCK=1 generates synthetic test splats without loading any model.
"""

from __future__ import annotations

import gc
import gzip
import io
import json
import logging
import math
import os
import pickle
import queue
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps

import focal
import sphere
import stitch

LOG = logging.getLogger("sharp_splat_studio")
Image.MAX_IMAGE_PIXELS = 200_000_000  # Pillow warns here and rejects above 2x (400 MP)

SHARP_ONNX_NAME = "sharp_fp16.onnx"
DA360_ONNX_NAME = "da360_fp16.onnx"
DA360_HEIGHT, DA360_WIDTH = 518, 1036
HF_MODELS_REPO = "SharpSplatStudio/onnx-fp16"
HF_MODELS_BASE_URL = f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main"
MODEL_FILES = (
    SHARP_ONNX_NAME, "sharp_fp16.json",
    DA360_ONNX_NAME, "da360_fp16.json",
    focal.GEOCALIB_ONNX_NAME, "geocalib_fp16.json",
)
INTERNAL_SIZE = 1536  # SHARP internal input resolution
RAW_EXTS = {
    ".dng", ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".raf", ".orf", ".rw2", ".rwl",
    ".pef", ".srw", ".3fr", ".fff", ".iiq", ".erf", ".kdc", ".dcr", ".mrw", ".mos", ".x3f",
}
EXTENSIONS = {
    ".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".heic", ".heif", ".hif",
    ".avif", ".jxl", ".webp", ".jp2", ".j2k", ".tif", ".tiff", ".bmp", *RAW_EXTS,
}
MOCK_MODE = os.environ.get("SHARP_SPLAT_STUDIO_MOCK") == "1"


def models_dir(base: Path) -> Path:
    return Path(os.environ.get("SHARP_SPLAT_STUDIO_MODELS") or base / "models")


def resolve_library_dir(base: Path) -> Path:
    """Resolve active library folder: env var > settings.json library_dir > base/library."""
    env_lib = os.environ.get("SHARP_SPLAT_STUDIO_LIBRARY")
    if env_lib:
        return Path(env_lib)
    try:
        cfg = json.loads((base / "settings.json").read_text(encoding="utf-8-sig"))
        raw = str(cfg.get("library_dir") or "").strip()
        if raw:
            p = Path(raw)
            if p.is_absolute():
                return p
    except Exception:
        pass
    return base / "library"


def missing_models(models: Path) -> list[str]:
    """Return model/metadata filenames not yet present (or empty) in models/."""
    return [name for name in MODEL_FILES if not ((p := models / name).is_file() and p.stat().st_size > 0)]


def download_models(models: Path, on_progress=None, base_url: str = HF_MODELS_BASE_URL) -> list[str]:
    """Download any missing ONNX models and JSON metadata atomically from Hugging Face."""
    missing = missing_models(models)
    if not missing:
        return []
    models.mkdir(parents=True, exist_ok=True)
    downloaded: list[str] = []
    for idx, name in enumerate(missing, 1):
        dst = models / name
        tmp = dst.with_name(dst.name + ".part")
        req = urllib.request.Request(f"{base_url.rstrip('/')}/{name}", headers={"User-Agent": "SharpSplatStudio"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                last_cb = 0.0
                if on_progress:
                    on_progress(name, 0, total, idx, len(missing))
                while chunk := resp.read(2 * 1024 * 1024):
                    out.write(chunk)
                    done += len(chunk)
                    now = time.monotonic()
                    if on_progress and (now - last_cb >= 0.25 or (total and done >= total)):
                        on_progress(name, done, total, idx, len(missing))
                        last_cb = now
            if total and tmp.stat().st_size != total:
                raise OSError(f"Incomplete download for {name} ({tmp.stat().st_size} / {total} bytes)")
            _atomic_replace(tmp, dst)
            downloaded.append(name)
        except Exception:
            with suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise
    return downloaded


def da360_available(models: Path) -> bool:
    return (models / DA360_ONNX_NAME).exists()


def da360_size(models: Path) -> tuple[int, int]:
    """Input resolution (height, width) expected by da360_fp16.onnx (from its .json or 518x1036)."""
    with suppress(Exception):
        info = json.loads((models / DA360_ONNX_NAME).with_suffix(".json").read_text(encoding="utf-8"))
        return int(info.get("height", info.get("alto", DA360_HEIGHT))), int(info.get("width", info.get("ancho", DA360_WIDTH)))
    return DA360_HEIGHT, DA360_WIDTH


def find_gsbox(base: Path) -> Path | None:
    """Locate optional gsbox.exe next to the app or on PATH (for .spx / .sog export)."""
    for candidate in (base / "gsbox.exe", base / "tools" / "gsbox.exe"):
        if candidate.exists():
            return candidate
    on_path = shutil.which("gsbox") or shutil.which("gsbox.exe")
    return Path(on_path) if on_path else None


# ----------------------------------------------------------------------------
# Image utilities
# ----------------------------------------------------------------------------

def _register_image_plugins() -> None:
    try:
        import pillow_heif  # noqa: WPS433

        pillow_heif.register_heif_opener()
    except Exception:  # pragma: no cover - optional
        pass
    try:
        import pillow_jxl  # noqa: F401, WPS433
    except Exception:  # pragma: no cover - optional
        pass


_register_image_plugins()


def _raw_preview(raw) -> Image.Image | None:
    """Embedded RAW preview image, unrotated (matching raw orientation), or None."""
    import rawpy  # noqa: WPS433

    try:
        thumb = raw.extract_thumb()
    except rawpy.LibRawError:
        return None
    im = Image.open(io.BytesIO(thumb.data)) if thumb.format == rawpy.ThumbFormat.JPEG else Image.fromarray(thumb.data)
    return im.convert("RGB")


_LAST_EXIF = threading.local()


def _read_exif(path: Path) -> dict:
    """EXIF IFD from the image file or, for RAW files Pillow cannot open, from its embedded JPEG preview."""
    cached = getattr(_LAST_EXIF, "data", None)
    if cached and cached[0] == path:
        _LAST_EXIF.data = None
        return cached[1]
    try:
        with Image.open(path) as im:
            return dict(im.getexif().get_ifd(0x8769))
    except Exception:
        pass
    if path.suffix.lower() in RAW_EXTS:
        try:
            import rawpy  # noqa: WPS433

            with rawpy.imread(str(path)) as raw:
                thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                with Image.open(io.BytesIO(thumb.data)) as im:
                    return dict(im.getexif().get_ifd(0x8769))
        except Exception:
            pass
    return {}


def _focal_from_exif(exif: dict) -> tuple[float | None, str]:
    """Compute (35mm-equivalent focal length, source) from an already-read EXIF IFD."""
    def num(tag: int) -> float:  # 0 if missing or invalid (some cameras store 0/0 -> NaN)
        try:
            v = float(exif.get(tag) or 0)
        except (TypeError, ValueError):
            return 0.0
        return v if math.isfinite(v) and v > 0 else 0.0

    f35 = num(0xA405)  # FocalLengthIn35mmFilm
    if f35 >= 1:
        return f35, "exif_35mm"
    f = num(0x920A)  # FocalLength
    if not f:
        return None, "no_exif"
    # Cameras omitting 35mm equivalent (Canon, Fuji...): sensor size = pixels / FocalPlaneResolution.
    w, h, rx, ry = (num(k) for k in (0xA002, 0xA003, 0xA20E, 0xA20F))
    mm = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}.get(int(num(0xA210) or 2))
    if w and h and rx and ry and mm:
        return f * np.hypot(36, 24) / (np.hypot(w / rx, h / ry) * mm), "exif_sensor"
    return (f * 8.4 if f < 10 else f), "exif_approx"


def read_exif_focal(path: Path) -> tuple[float | None, str]:
    """Return (35mm-equivalent focal length, source) from EXIF metadata."""
    return _focal_from_exif(_read_exif(path))


def _exif_float(val) -> float | None:
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _decode_gps(gps_ifd: dict) -> dict | None:
    """Decode EXIF GPS IFD (0x8825) into decimal degrees {lat, lon, alt}."""
    if not gps_ifd:
        return None

    def dms(vals) -> float | None:
        if not vals or len(vals) < 3:
            return None
        parts = [_exif_float(x) for x in vals[:3]]
        if any(p is None for p in parts):
            return None
        return parts[0] + parts[1] / 60.0 + parts[2] / 3600.0

    lat = dms(gps_ifd.get(2))
    lon = dms(gps_ifd.get(4))
    if lat is None or lon is None:
        return None
    if str(gps_ifd.get(1, "N")).upper().startswith("S"):
        lat = -lat
    if str(gps_ifd.get(3, "E")).upper().startswith("W"):
        lon = -lon
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    alt = _exif_float(gps_ifd.get(6))
    if alt is not None and gps_ifd.get(5) in (1, b"\x01"):
        alt = -alt
    out = {"lat": round(lat, 6), "lon": round(lon, 6)}
    if alt is not None:
        out["alt"] = round(alt, 1)
    return out


def read_photo_info(path: Path) -> dict:
    """Extract camera EXIF, shooting parameters, file stats, and GPS coordinates locally."""
    info: dict = {"format": path.suffix.lstrip(".").upper()}
    with suppress(OSError):
        info["size_bytes"] = path.stat().st_size

    base_exif = None
    try:
        with Image.open(path) as im:
            base_exif = im.getexif()
    except Exception:
        pass
    if (base_exif is None or not len(base_exif)) and path.suffix.lower() in RAW_EXTS:
        with suppress(Exception):
            import rawpy  # noqa: WPS433

            with rawpy.imread(str(path)) as raw:
                thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                with Image.open(io.BytesIO(thumb.data)) as im:
                    base_exif = im.getexif()

    if base_exif is None:
        return info

    exif = {}
    with suppress(Exception):
        exif = dict(base_exif.get_ifd(0x8769))
    gps_ifd = {}
    with suppress(Exception):
        gps_ifd = dict(base_exif.get_ifd(0x8825))

    make = str(base_exif.get(0x010F) or "").strip()
    model = str(base_exif.get(0x0110) or "").strip()
    if make and model:
        info["camera"] = model if model.lower().startswith(make.lower()) else f"{make} {model}"
    elif model or make:
        info["camera"] = model or make

    lens = str(exif.get(0xA434) or "").strip()
    if lens:
        info["lens"] = lens

    f_mm = _exif_float(exif.get(0x920A))
    if f_mm and f_mm > 0:
        info["focal_mm"] = round(f_mm, 1)
    f35 = _exif_float(exif.get(0xA405))
    if f35 and f35 >= 1:
        info["focal_35mm"] = round(f35, 1)

    ap = _exif_float(exif.get(0x829D))
    if ap and ap > 0:
        info["aperture"] = f"f/{ap:g}"

    exp = _exif_float(exif.get(0x829A))
    if exp and exp > 0:
        info["shutter"] = f"1/{round(1 / exp)} s" if exp < 0.5 else f"{exp:g} s"

    iso = exif.get(0x8827)
    if isinstance(iso, (tuple, list)):
        iso = iso[0] if iso else None
    iso_n = _exif_float(iso)
    if iso_n and iso_n > 0:
        info["iso"] = int(iso_n)

    taken = str(exif.get(0x9003) or base_exif.get(0x0132) or "").strip()
    if taken:
        info["taken"] = taken

    gps = _decode_gps(gps_ifd)
    if gps:
        info["gps"] = gps
    return info


def _develop_raw(raw) -> Image.Image:
    """RAW -> unrotated RGB. Uses the embedded preview directly if it covers INTERNAL_SIZE;
    otherwise develops full-res RAW while matching its per-channel histogram to the camera preview."""
    preview = _raw_preview(raw)
    if preview and min(preview.size) >= INTERNAL_SIZE:
        return preview
    w, h = raw.sizes.width, raw.sizes.height
    if preview is None or abs(preview.width / preview.height / (w / h) - 1) > 0.03:
        return Image.fromarray(raw.postprocess(use_camera_wb=True, output_bps=8, user_flip=0))
    lin = raw.postprocess(use_camera_wb=True, gamma=(1, 1), no_auto_bright=True, output_bps=16, user_flip=0)
    ref = np.asarray(preview)
    step = max(1, int(np.sqrt(lin.shape[0] * lin.shape[1] / (ref.shape[0] * ref.shape[1]))))
    q = np.linspace(0, 1, 1025)
    out = np.empty(lin.shape, np.uint8)
    for c in range(3):
        xp, idx = np.unique(np.quantile(lin[::step, ::step, c], q), return_index=True)
        lut = np.interp(np.arange(65536), xp, np.quantile(ref[..., c], q)[idx])
        out[..., c] = np.rint(lut).astype(np.uint8)[lin[..., c]]
    return Image.fromarray(out)


_SRGB = ImageCms.createProfile("sRGB")


def _is_srgb(profile: ImageCms.ImageCmsProfile) -> bool:
    """Skip ICC transform when the embedded profile is already standard sRGB (saves ~1 s on 48 MP)."""
    with suppress(Exception):
        desc = (ImageCms.getProfileDescription(profile) or "").lower()
        if "srgb" in desc and not any(k in desc for k in ("linear", "scrgb", "p3", "2020", "adobe", "prophoto")):
            return True
    return False


def _to_srgb_rgb(im: Image.Image) -> Image.Image:
    """Apply EXIF orientation, normalize 16-bit/float, convert ICC profile to sRGB, and composite alpha over white."""
    icc = im.info.get("icc_profile")
    im = ImageOps.exif_transpose(im)
    if im.mode == "P":
        im = im.convert("RGBA" if "transparency" in im.info else "RGB")
    elif im.mode.startswith("I;16"):
        im = Image.fromarray((np.asarray(im, dtype=np.uint16) >> 8).astype(np.uint8), mode="L")
    elif im.mode == "I":
        arr = np.asarray(im, dtype=np.int64)
        if arr.max(initial=0) > 255:
            arr = np.clip(arr, 0, 65535) >> 8
        im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    elif im.mode == "F":
        arr = np.nan_to_num(np.asarray(im, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        if arr.max(initial=0.0) <= 1.0:
            arr = arr * 255.0
        im = Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="L")
    if icc and im.mode in ("RGB", "RGBA", "CMYK", "L"):
        with suppress(Exception):
            profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            if not (im.mode in ("RGB", "RGBA") and _is_srgb(profile)):
                out_mode = "RGBA" if im.mode == "RGBA" else "RGB"
                im = ImageCms.profileToProfile(im, profile, _SRGB, outputMode=out_mode)
    if im.mode in ("RGBA", "LA", "RGBa", "La", "PA"):
        rgba = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
    return im.convert("RGB")


def open_rgb(path: Path) -> Image.Image:
    """Open an image as EXIF-oriented sRGB RGB (including camera RAW formats)."""
    if path.suffix.lower() in RAW_EXTS:
        import rawpy  # noqa: WPS433

        try:
            with rawpy.imread(str(path)) as raw:
                rot = {3: Image.Transpose.ROTATE_180, 5: Image.Transpose.ROTATE_90, 6: Image.Transpose.ROTATE_270}
                flip = raw.sizes.flip  # read before postprocess(user_flip=0) resets it
                im = _develop_raw(raw)
                return im.transpose(rot[flip]) if flip in rot else im
        except rawpy.LibRawError:
            pass  # e.g. iPhone JXL-compressed ProRAW DNG: Pillow opens its full-res embedded preview
    with Image.open(path) as im:
        with suppress(Exception):
            _LAST_EXIF.data = (path, dict(im.getexif().get_ifd(0x8769)))
        return _to_srgb_rgb(im)


DEFAULT_PHOTO_SETTINGS: dict = {
    "enhance": "none",        # "none" | "soft" | "classic"
    "deblur": "none",         # "none" | "low" | "medium" | "high"
    "clean_edges": False,     # remove flying depth-discontinuity pixels and ray-aligned needles
}


def normalize_photo_settings(raw: dict | None = None) -> dict:
    d = dict(DEFAULT_PHOTO_SETTINGS)
    if isinstance(raw, dict):
        d.update({k: v for k, v in raw.items() if k in d})
    d["enhance"] = d["enhance"] if d["enhance"] in ("none", "soft", "classic") else "none"
    d["deblur"] = d["deblur"] if d["deblur"] in ("none", "low", "medium", "high") else "none"
    d["clean_edges"] = bool(d["clean_edges"])
    return d


def clean_stretched_edges(g: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Remove mid-air flying pixels at depth discontinuities and ray-aligned needle artifacts.

    On SHARP's native 2x768x768 grid, drops only intermediate floating splats suspended between
    foreground and background (preserving crisp foreground/background edges and transverse wires).
    """
    pos = g["mean_vectors"]
    n = len(pos)
    if n < 100:
        return g
    sv = g["singular_values"]
    q = g["quaternions"]
    qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    w, x, y, zq = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    # First column of R(q): principal axis associated with sv[:, 0] (largest semi-axis).
    u0 = np.stack([1.0 - 2.0 * (y * y + zq * zq), 2.0 * (x * y + w * zq), 2.0 * (x * zq - w * y)], axis=-1)
    r = np.maximum(np.linalg.norm(pos, axis=1), 1e-4)
    cos_a = np.abs((u0 * (pos / r[:, None])).sum(axis=1))
    elong = sv[:, 0] / np.maximum(sv[:, 1], 1e-6)
    rel_len = sv[:, 0] / r
    drop = ((elong > 5.0) & (cos_a > 0.65) & (rel_len > 0.005)) | ((elong > 10.0) & (cos_a > 0.55) & (rel_len > 0.003))

    # Native SHARP 2x768x768 depth grid: identify flying pixels suspended mid-jump in log-depth.
    if n == 2 * 768 * 768:
        lz = np.log(np.maximum(pos[:, 2], 1e-4)).reshape(2, 768, 768)
        p = np.pad(lz, ((0, 0), (1, 1), (1, 1)), mode="edge")
        v0, v1, v2, v3 = p[:, :-2, 1:-1], p[:, 2:, 1:-1], p[:, 1:-1, :-2], p[:, 1:-1, 2:]
        v_min = np.minimum(np.minimum(v0, v1), np.minimum(v2, v3))
        v_max = np.maximum(np.maximum(v0, v1), np.maximum(v2, v3))
        jump = np.maximum(np.abs(lz - v_min), np.abs(v_max - lz))
        mid_air = ((lz - v_min) > 0.045) & ((v_max - lz) > 0.045) & (jump > 0.11)
        stretched = (jump > 0.10) & (elong.reshape(2, 768, 768) > 2.4) & (cos_a.reshape(2, 768, 768) > 0.35)
        drop |= (mid_air | stretched).ravel()

    if not np.any(drop) or int((~drop).sum()) < 64:
        return g
    return {k: v[~drop] for k, v in g.items()}


def create_thumbnail(src: Path, dst: Path, side: int = 480) -> tuple[int, int]:
    im = open_rgb(src)
    size = im.size
    im.thumbnail((side, side))
    im.save(dst, "JPEG", quality=85)
    return size


# ----------------------------------------------------------------------------
# Library
# ----------------------------------------------------------------------------

@dataclass
class Entry:
    id: str
    name: str
    file: str
    created: float
    status: str = "queued"  # queued | processing | ready | error
    error: str = ""
    width: int = 0
    height: int = 0
    focal_px: float = 0.0
    focal_35mm: float = 0.0
    focal_source: str = ""
    n_gaussians: int = 0
    seconds: float = 0.0
    depth_min: float = 0.0
    depth_focus: float = 0.0
    depth_max: float = 0.0
    videos: list[str] = field(default_factory=list)
    folder: str = ""  # collection folder name ("" = root); derived from disk location
    splat: str = "splat.ply"  # new scenes store splat.spz (~10x smaller)
    original_name: str = ""
    depth: float = 1.0  # viewer depth stretch factor; original splat file is untouched
    is_sphere: bool = False  # 360 equirectangular panorama / PhotoSphere
    settings_360: dict = field(default_factory=dict)
    settings_photo: dict = field(default_factory=dict)
    has_da360_map: bool = False
    stitch_files: list[str] = field(default_factory=list)


_FORBIDDEN = set('<>:"/\\|?*')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(10)), *(f"LPT{i}" for i in range(10))}
DEPTH_MIN, DEPTH_MAX = 0.4, 2.5  # must match slider bounds in app.js
_ID_RE = re.compile(r"^[\w-]+$")
_SCENE_ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")
_DELETING_PREFIX = "_deleting-"


def _retry_fs(action):
    """Short retry loop for Windows Defender / search indexer transient file locks."""
    for i in range(6):
        try:
            return action()
        except PermissionError:
            if i == 5:
                raise
            time.sleep(0.02 * (i + 1))


def _atomic_replace(tmp: Path, dst: Path) -> None:
    _retry_fs(lambda: os.replace(tmp, dst))


def validate_folder_name(name: str) -> str:
    """Clean and validate a collection folder name (mapped to a real Windows directory)."""
    n = " ".join(str(name).split())
    if (not n or len(n) > 60 or n.startswith((".", "_")) or n.endswith(".")
            or any(c in _FORBIDDEN or ord(c) < 32 for c in n) or n.split(".")[0].upper() in _RESERVED
            or _SCENE_ID_RE.match(n)):
        raise ValueError(f"Nombre de carpeta no válido: «{n}». Sin \\ / : * ? \" < > | y sin empezar por punto.")
    return n


class Library:
    """Each scene is a folder with meta.json. Collections are one-level subfolders without meta.json."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._version = 0
        for d in self.root.glob(f"{_DELETING_PREFIX}*"):  # finish interrupted deletes
            if _SCENE_ID_RE.match(d.name.removeprefix(_DELETING_PREFIX)):
                shutil.rmtree(d, ignore_errors=True)

    def signature(self) -> str:
        """Changes when library is modified via app or manually on disk."""
        try:
            mtime = self.root.stat().st_mtime_ns
        except OSError:
            mtime = 0
        return f"{self._version}:{mtime}"

    def _collections(self) -> list[Path]:
        # In-flight uploads lack meta.json temporarily: exclude them via scene ID regex.
        return [d for d in self.root.iterdir()
                if d.is_dir() and not (d / "meta.json").exists() and not d.name.startswith((".", "_"))
                and not _SCENE_ID_RE.match(d.name)]

    def scene_dir(self, scene_id: str) -> Path:
        if not _ID_RE.match(scene_id):
            raise ValueError(f"Invalid scene ID: {scene_id}")
        d = self.root / scene_id
        if (d / "meta.json").exists():
            return d
        for col in self._collections():
            if (col / scene_id / "meta.json").exists():
                return col / scene_id
        return d

    def save(self, entry: Entry, folder: Path | None = None) -> None:
        with self._lock:
            p = (folder or self.scene_dir(entry.id)) / "meta.json"
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(entry), ensure_ascii=False, indent=1), encoding="utf-8")
            _atomic_replace(tmp, p)
            self._version += 1

    def get(self, scene_id: str) -> Entry | None:
        try:
            return self._read_dir(self.scene_dir(scene_id))
        except ValueError:
            return None

    def _read_dir(self, d: Path) -> Entry | None:
        p = d / "meta.json"
        if not p.exists():
            return None
        try:
            with self._lock:
                text = _retry_fs(lambda: p.read_text(encoding="utf-8"))
            data = json.loads(text, parse_constant=lambda _: 0.0)
            fields = Entry.__dataclass_fields__
            e = Entry(**{k: v for k, v in data.items() if k in fields})
            e.folder = "" if d.parent == self.root else d.parent.name
            return e
        except Exception:
            LOG.exception("Corrupted meta.json in %s", d.name)
            return None

    def list_all(self) -> list[Entry]:
        res = []
        for d in self.root.iterdir():
            if not d.is_dir():
                continue
            if (d / "meta.json").exists():
                res.append(self._read_dir(d))
            elif not d.name.startswith((".", "_")):
                res += [self._read_dir(x) for x in d.iterdir() if x.is_dir() and (x / "meta.json").exists()]
        res = [e for e in res if e]
        res.sort(key=lambda e: e.created, reverse=True)
        return res

    # -- Collections -----------------------------------------------------------
    def folders(self) -> list[str]:
        return sorted((c.name for c in self._collections()), key=str.casefold)

    def _collection(self, name: str) -> Path:
        c = self.root / validate_folder_name(name)
        if c not in self._collections():
            raise KeyError(f"No existe la carpeta «{name}»")
        return c

    def create_folder(self, name: str) -> str:
        n = validate_folder_name(name)
        if (self.root / n).exists():
            raise FileExistsError(f"Ya existe «{n}»")
        (self.root / n).mkdir()
        self._version += 1
        return n

    def rename_folder(self, old: str, new: str) -> str:
        c, n = self._collection(old), validate_folder_name(new)
        dst = self.root / n
        if dst.exists() and dst.name.casefold() != c.name.casefold():
            raise FileExistsError(f"Ya existe «{n}»")
        c.rename(dst)
        self._version += 1
        return n

    def delete_folder(self, name: str) -> None:
        c = self._collection(name)
        if any(c.iterdir()):
            raise FileExistsError(f"«{c.name}» no está vacía: mueve o elimina antes sus escenas")
        c.rmdir()
        self._version += 1

    def move(self, scene_id: str, folder: str) -> None:
        """Move a scene into a collection folder ("" = library root)."""
        src = self.scene_dir(scene_id)
        if not (src / "meta.json").exists():
            raise KeyError("No existe")
        dst = (self._collection(folder) if folder else self.root) / scene_id
        if dst != src:
            with self._lock:
                src.rename(dst)
                self._version += 1

    def rename(self, scene_id: str, name: str) -> Entry:
        """Change display name in meta.json while preserving original_name and files."""
        n = " ".join(str(name).split())
        if not n or len(n) > 120 or not n.isprintable():
            raise ValueError("Nombre no válido: escribe entre 1 y 120 caracteres")
        with self._lock:
            e = self.get(scene_id)
            if e is None:
                raise KeyError("No existe")
            e.original_name = e.original_name or e.name
            e.name = n
            self.save(e)
        return e

    def set_depth(self, scene_id: str, value) -> Entry:
        k = float(str(value))
        if not DEPTH_MIN <= k <= DEPTH_MAX:
            raise ValueError("Profundidad fuera de rango")
        with self._lock:
            e = self.get(scene_id)
            if e is None:
                raise KeyError("No existe")
            if e.is_sphere:
                raise ValueError("Una PhotoSphere no tiene ajuste de profundidad")
            e.depth = k
            self.save(e)
        return e

    def add(self, source: Path | object, name: str, folder: str = "", ext: str = "",
            force_360: bool = False, settings_360: dict | None = None) -> Entry:
        scene_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        d = (self._collection(folder) if folder else self.root) / scene_id
        d.mkdir(parents=True)
        try:
            if isinstance(source, Path):
                ext = (ext or source.suffix).lower() or ".jpg"
                dst = d / f"original{ext}"
                shutil.copyfile(source, dst)
            else:
                ext = ext.lower() or ".jpg"
                dst = d / f"original{ext}"
                with open(dst, "wb") as f:
                    shutil.copyfileobj(source, f)
            e = Entry(id=scene_id, name=name, original_name=name, file=dst.name,
                      created=time.time(), folder=d.parent.name if folder else "")
            try:
                e.width, e.height = create_thumbnail(dst, d / "thumb.jpg")
                e.is_sphere = sphere.detect_sphere(dst, size=(e.width, e.height), allow_2to1=force_360) is not None
            except Exception as exc:
                e.status, e.error = "error", f"No se pudo leer la imagen: {exc}"
            if force_360 and e.status != "error" and not e.is_sphere:
                raise ValueError("No es una panorámica 360° (necesita proporción 2:1 o metadatos GPano)")
            if e.is_sphere:
                e.focal_35mm = 24.0
                e.focal_source = "sphere"
                e.settings_360 = sphere.normalize_360_settings(settings_360)
            else:
                f35, src_f = read_exif_focal(dst)
                e.focal_35mm = f35 or 30.0
                e.focal_source = src_f
            self.save(e, d)
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        return e

    def add_stitch(self, items: list[tuple[BinaryIO, str, str]], name: str = "", folder: str = "") -> Entry:
        """Create a multi-photo panorama scene (2-8 overlapping photos rotated from the same spot)."""
        if len(items) < stitch.MIN_STITCH_PHOTOS:
            raise ValueError("Se necesitan al menos 2 fotos para unir")
        if len(items) > stitch.MAX_STITCH_PHOTOS:
            raise ValueError(f"Se pueden unir como máximo {stitch.MAX_STITCH_PHOTOS} fotos")
        scene_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        parent = self._collection(folder) if folder else self.root
        d = parent / f"{_DELETING_PREFIX}{scene_id}"
        d.mkdir(parents=True)
        try:
            saved: list[str] = []
            for idx, (stream, _, ext) in enumerate(items):
                ext = (ext or ".jpg").lower()
                fname = f"part_{idx:02d}{ext}"
                with open(d / fname, "wb") as out:
                    shutil.copyfileobj(stream, out, length=1024 * 1024)
                saved.append(fname)
            first = d / saved[0]
            w = h = 0
            try:
                w, h = create_thumbnail(first, d / "thumb.jpg")
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"No se pudo leer la primera foto: {exc}") from exc
            clean_name = " ".join((name or "").split()) or f"{items[0][1]} (+{len(items) - 1})"
            e = Entry(
                id=scene_id, name=clean_name, file=saved[0], created=time.time(),
                width=w, height=h, folder=folder, original_name=clean_name,
                stitch_files=saved,
            )
            self.save(e, d)
            with self._lock:
                _retry_fs(lambda: d.rename(parent / scene_id))
                self._version += 1
            return e
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise

    def delete(self, scene_id: str) -> None:
        """Stage rename before rmtree so locked files on Windows abort cleanly without partial deletion."""
        with self._lock:
            staged = self.root / f"{_DELETING_PREFIX}{scene_id}"
            _atomic_replace(self.scene_dir(scene_id), staged)
            self._version += 1
        shutil.rmtree(staged, ignore_errors=True)


# ----------------------------------------------------------------------------
# Depth quantiles
# ----------------------------------------------------------------------------

def depth_stats(z: np.ndarray) -> tuple[int, float, float, float]:
    n = len(z)
    pos = z[z > 0]
    if len(pos) == 0:
        return n, 1.0, 2.0, 10.0
    q = np.quantile(pos[:: max(1, len(pos) // 400000)], [0.001, 0.1, 0.999])
    return n, float(q[0]), float(q[1]), float(q[2])


# ----------------------------------------------------------------------------
# SHARP pre/post-processing in pure NumPy (port of apple/ml-sharp, no PyTorch)
# ----------------------------------------------------------------------------

def convert_focallength(width: float, height: float, f_mm: float = 30.0) -> float:
    """Convert 35mm-equivalent focal length to pixels via diagonal (sharp/utils/io.py)."""
    return float(f_mm * np.sqrt(width**2.0 + height**2.0) / np.sqrt(36**2 + 24**2))


def _bilinear_axes(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Matches PyTorch F.interpolate(..., mode="bilinear", align_corners=True) in float32.
    scale = np.float32(n_in - 1) / np.float32(n_out - 1) if n_out > 1 else np.float32(0)
    pos = np.arange(n_out, dtype=np.float32) * scale
    i0 = np.minimum(pos.astype(np.int64), n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    return i0, i1, (pos - i0).astype(np.float32)


def resize_input(image: np.ndarray, side: int = INTERNAL_SIZE) -> np.ndarray:
    """uint8 HxWx3 -> float32 [1,3,side,side] in [0,1], matching PyTorch bilinear align_corners=True."""
    h, w = image.shape[:2]
    y0, y1, fy = _bilinear_axes(h, side)
    x0, x1, fx = _bilinear_axes(w, side)
    fy = fy[:, None, None]
    rows = image[y0] * (np.float32(1) - fy) + image[y1] * fy
    fx = fx[None, :, None]
    res = rows[:, x0] * (np.float32(1) - fx) + rows[:, x1] * fx
    res /= np.float32(255.0)
    return np.ascontiguousarray(res.transpose(2, 0, 1)[None])


def _rot_from_quat(q: np.ndarray) -> np.ndarray:
    """Unnormalized wxyz quaternions -> (N,3,3) rotation matrices."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def _quat_from_rot(m: np.ndarray) -> np.ndarray:
    """(N,3,3) rotation matrices -> wxyz quaternions (Shepperd's method, matching scipy)."""
    n = len(m)
    d = np.empty((n, 4))
    d[:, :3] = np.diagonal(m, axis1=1, axis2=2)
    d[:, 3] = d[:, :3].sum(1)
    case = d.argmax(1)
    q = np.empty((n, 4))  # xyzw
    q[:, 0] = m[:, 2, 1] - m[:, 1, 2]
    q[:, 1] = m[:, 0, 2] - m[:, 2, 0]
    q[:, 2] = m[:, 1, 0] - m[:, 0, 1]
    q[:, 3] = 1 + d[:, 3]
    for i in range(3):
        sel = case == i
        j, k = (i + 1) % 3, (i + 2) % 3
        mi = m[sel]
        q[sel, i] = 1 - d[sel, 3] + 2 * mi[:, i, i]
        q[sel, j] = mi[:, j, i] + mi[:, i, j]
        q[sel, k] = mi[:, k, i] + mi[:, i, k]
        q[sel, 3] = mi[:, k, j] - mi[:, j, k]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q[:, [3, 0, 1, 2]]


def unproject_gaussians(ndc: dict[str, np.ndarray], f_px: float, width: int, height: int,
                        batch: int = 200_000) -> dict[str, np.ndarray]:
    """Convert NDC Gaussians (ONNX model output) to metric camera space."""
    K = np.array([[f_px, 0, width / 2, 0], [0, f_px, height / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    K[0] *= INTERNAL_SIZE / width
    K[1] *= INTERNAL_SIZE / height
    to_ndc = np.array([[2 / INTERNAL_SIZE, 0, -1, 0], [0, 2 / INTERNAL_SIZE, -1, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    M = np.linalg.inv(to_ndc @ K)  # identity extrinsics
    L, t = M[:3, :3], M[:3, 3]

    means = ndc["mean_vectors"][0].astype(np.float64) @ L.T + t
    sv, q = _deform_covariances(L, ndc["singular_values"][0], ndc["quaternions"][0], batch)
    return {
        "mean_vectors": means.astype(np.float32),
        "singular_values": sv,
        "quaternions": q,
        "colors": ndc["colors"][0].astype(np.float32),
        "opacities": ndc["opacities"][0].astype(np.float32),
    }


def _deform_covariances(L: np.ndarray, sv_in: np.ndarray, q_in: np.ndarray,
                        batch: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    """Compute Gaussian scales and rotations after applying linear transform L."""
    n = len(sv_in)
    sv = np.empty((n, 3), np.float32)
    q = np.empty((n, 4), np.float32)

    def chunk(start: int) -> None:
        end = min(start + batch, n)
        A = L @ _rot_from_quat(q_in[start:end].astype(np.float64)) * sv_in[start:end, None, :].astype(np.float64)
        # L Sigma L^T is symmetric PSD: eigh gives identical axes/values to SVD at ~2x speed.
        S2, U = np.linalg.eigh(A @ A.transpose(0, 2, 1))
        S2 = np.maximum(S2[:, ::-1], 0.0)
        U = U[:, :, ::-1]
        U[np.linalg.det(U) < 0, :, -1] *= -1  # reflection -> proper rotation
        sv[start:end] = np.sqrt(S2)
        q[start:end] = _quat_from_rot(U)

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        list(pool.map(chunk, range(0, n, batch)))
    return sv, q


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    thresh = 0.0031308
    return np.where(c <= thresh, c * 12.92, 1.055 * np.maximum(c, thresh) ** (1 / 2.4) - 0.055)


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def save_ply(g: dict[str, np.ndarray], f_px: float, width: int, height: int, path: Path,
             with_extras: bool = True) -> None:
    """Write binary PLY matching ml-sharp save_ply (with optional metadata elements)."""
    n = len(g["mean_vectors"])
    sh = (_linear_to_srgb(g["colors"]) - 0.5) / np.sqrt(1.0 / (4.0 * np.pi))
    op = np.clip(g["opacities"], 1e-6, 1.0 - 1e-6) if not with_extras else g["opacities"]
    with np.errstate(divide="ignore"):
        logit_op = np.log(op / (1.0 - op))
    cols = {
        "x": g["mean_vectors"][:, 0], "y": g["mean_vectors"][:, 1], "z": g["mean_vectors"][:, 2],
        "f_dc_0": sh[:, 0], "f_dc_1": sh[:, 1], "f_dc_2": sh[:, 2],
        "opacity": logit_op,
        "scale_0": np.log(np.maximum(g["singular_values"][:, 0], 1e-12)),
        "scale_1": np.log(np.maximum(g["singular_values"][:, 1], 1e-12)),
        "scale_2": np.log(np.maximum(g["singular_values"][:, 2], 1e-12)),
        "rot_0": g["quaternions"][:, 0], "rot_1": g["quaternions"][:, 1],
        "rot_2": g["quaternions"][:, 2], "rot_3": g["quaternions"][:, 3],
    }
    verts = np.empty(n, dtype=[(k, "<f4") for k in cols])
    for k, v in cols.items():
        verts[k] = v
    extras = []
    if with_extras:
        z = g["mean_vectors"][:, 2]
        z_pos = z[z > 0]
        disparity = (np.quantile(1.0 / z_pos[:: max(1, len(z_pos) // 400000)], [0.1, 0.9]).astype("<f4")
                     if len(z_pos) else np.array([0.1, 1.0], dtype="<f4"))
        extras = [
            ("extrinsic", "float", np.eye(4, dtype="<f4").ravel()),
            ("intrinsic", "float", np.array([f_px, 0, width * 0.5, 0, f_px, height * 0.5, 0, 0, 1], dtype="<f4")),
            ("image_size", "uint", np.array([width, height], dtype="<u4")),
            ("frame", "int", np.array([1, n], dtype="<i4")),
            ("disparity", "float", disparity),
            ("color_space", "uchar", np.array([0], dtype="u1")),  # sRGB
            ("version", "uchar", np.array([1, 5, 0], dtype="u1")),
        ]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header += [f"property float {k}" for k in cols]
    for name, dtype, arr in extras:
        header += [f"element {name} {len(arr)}", f"property {dtype} {name}"]
    header.append("end_header\n")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write("\n".join(header).encode("ascii"))
        verts.tofile(f)
        for _, _, arr in extras:
            arr.tofile(f)
    _atomic_replace(tmp, path)


def read_spz(path: Path) -> dict[str, np.ndarray]:
    """Read a Niantic SPZ v2 file produced by save_spz() into the standard Gaussian dict."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic, ver, n, _sh, frac, _flags, _res = struct.unpack_from("<IIIBBBB", raw, 0)
    if magic != 0x5053474E or ver != 2:
        raise ValueError("Unsupported SPZ format")
    a = np.frombuffer(raw, np.uint8, 19 * n, 16)
    p = np.zeros((n * 3, 4), np.uint8)
    p[:, 1:] = a[:9 * n].reshape(n * 3, 3)
    pos = ((p.view("<i4") >> 8).reshape(n, 3) / float(1 << frac)).astype(np.float32)
    op = a[9 * n:10 * n].astype(np.float32) / 255.0
    sh0 = (a[10 * n:13 * n].reshape(n, 3).astype(np.float32) - 127.5) / np.float32(0.15 * 255.0)
    srgb = sh0 * np.float32(np.sqrt(1.0 / (4.0 * np.pi))) + 0.5
    col = _srgb_to_linear(srgb).astype(np.float32)
    sv = np.exp(a[13 * n:16 * n].reshape(n, 3).astype(np.float32) / 16.0 - 10.0).astype(np.float32)
    xyz = a[16 * n:].reshape(n, 3).astype(np.float32) / 127.5 - 1.0
    w = np.sqrt(np.maximum(0.0, 1.0 - (xyz ** 2).sum(1, keepdims=True)))
    q = np.hstack([w, xyz]).astype(np.float32)
    return {"mean_vectors": pos, "singular_values": sv, "quaternions": q, "colors": col, "opacities": op}


def export_splat(src: Path, dst: Path, fmt: str, f_px: float, width: int, height: int,
                 k: float = 1.0, gsbox: Path | None = None, quality: int = 9) -> None:
    """Export a splat (.spz or .ply) to .ply, .spx, or .sog, applying depth stretch k if needed."""
    fmt = fmt.lower().lstrip(".")
    if fmt not in ("ply", "spx", "sog"):
        raise ValueError(f"Unsupported splat format: {fmt}")
    if fmt in ("spx", "sog") and (gsbox is None or not gsbox.exists()):
        raise FileNotFoundError(f"Exportar a .{fmt} requiere gsbox.exe junto a la app")

    if src.suffix.lower() == ".ply":
        b = src.read_bytes()
        start = b.index(b"end_header\n") + 11
        n = int(re.search(rb"element vertex (\d+)", b[:start])[1])
        v = np.frombuffer(b, "<f4", n * 14, start).reshape(n, 14).copy()
        sh0 = v[:, 3:6]
        col = _srgb_to_linear(sh0 * np.float32(np.sqrt(1.0 / (4.0 * np.pi))) + 0.5).astype(np.float32)
        op = (1.0 / (1.0 + np.exp(-np.clip(v[:, 6], -30.0, 30.0)))).astype(np.float32)
        g = {"mean_vectors": v[:, :3], "singular_values": np.exp(v[:, 7:10]).astype(np.float32),
             "quaternions": v[:, 10:14], "colors": col, "opacities": op}
    else:
        g = read_spz(src)

    if abs(k - 1.0) > 1e-4:
        L = np.diag([1.0, 1.0, k])
        g["mean_vectors"] = g["mean_vectors"].copy()
        g["mean_vectors"][:, 2] *= np.float32(k)
        g["singular_values"], g["quaternions"] = _deform_covariances(L, g["singular_values"], g["quaternions"])

    if fmt == "ply":
        save_ply(g, f_px or float(width or 1536), width or 1536, height or 1536, dst, with_extras=True)
        return

    # gsbox rejects SHARP extra metadata elements: write a temporary vertex-only PLY.
    tmp_ply = dst.with_name(f".{dst.stem}_gsbox_{uuid.uuid4().hex[:6]}.ply")
    try:
        save_ply(g, f_px or 1536.0, width or 1536, height or 1536, tmp_ply, with_extras=False)
        cmd = [str(gsbox), f"ply2{fmt}", "-i", str(tmp_ply), "-o", str(dst), "-sh", "0", "-q", str(int(quality))]
        r = subprocess.run(cmd, capture_output=True, text=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode != 0:
            detail = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
            raise RuntimeError(f"gsbox failed ({r.returncode}): {detail or 'no output'}")
    finally:
        with suppress(OSError):
            tmp_ply.unlink(missing_ok=True)


def _pack_spz_shapes(sv: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scales = np.clip(np.rint((np.log(np.maximum(sv, 1e-12)) + np.float32(10.0)) * np.float32(16.0)), 0, 255).astype(np.uint8)
    q = q.astype(np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    q = np.where(q[:, :1] < 0, -q, q)  # SPZ v2 reconstructs w >= 0 from (x, y, z)
    rots = np.clip(np.rint(q[:, 1:4] * np.float32(127.5) + np.float32(127.5)), 0, 255).astype(np.uint8)
    return scales, rots


def stretch_splat(src: Path, dst: Path, k: float) -> None:
    """Write a copy of a scene splat with Z depth multiplied by k, for external viewers."""
    L = np.diag([1.0, 1.0, k])
    if src.suffix == ".ply":
        b = bytearray(src.read_bytes())
        start = b.index(b"end_header\n") + 11
        n = int(re.search(rb"element vertex (\d+)", b[:start])[1])
        v = np.frombuffer(b, "<f4", n * 14, start).reshape(n, 14)
        v[:, 2] *= k
        sv, v[:, 10:] = _deform_covariances(L, np.exp(v[:, 7:10]), v[:, 10:].copy())
        v[:, 7:10] = np.log(np.maximum(sv, 1e-12))
    else:
        with gzip.open(src, "rb") as f:
            b = bytearray(f.read())
        n = struct.unpack_from("<I", b, 8)[0]
        a = np.frombuffer(b, np.uint8, 19 * n, 16)
        zb, scales, rots = a[:9 * n].reshape(n, 3, 3)[:, 2], a[13 * n:16 * n].reshape(n, 3), a[16 * n:].reshape(n, 3)
        z = np.zeros((n, 4), np.uint8)
        z[:, 1:] = zb
        z = np.clip(np.rint((z.view("<i4") >> 8) * k), -8_388_608, 8_388_607).astype("<i4")
        zb[:] = z.view(np.uint8)[:, :3]
        xyz = rots / 127.5 - 1.0
        w = np.sqrt(np.maximum(0.0, 1.0 - (xyz ** 2).sum(1, keepdims=True)))
        scales[:], rots[:] = _pack_spz_shapes(*_deform_covariances(L, np.exp(scales / 16.0 - 10.0), np.hstack([w, xyz])))
        b = gzip.compress(b, 1)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_bytes(b)
    _atomic_replace(tmp, dst)


def save_spz(g: dict[str, np.ndarray], path: Path) -> None:
    """Save Gaussians in Niantic SPZ v2 format (gzip): ~7-10x smaller than PLY, native in Spark."""
    pos = g["mean_vectors"]
    n = len(pos)
    max_abs = float(np.abs(pos).max()) if n else 0.0
    frac = 12
    while frac > 4 and max_abs * (1 << frac) >= 8_388_000:
        frac -= 1
    p_i32 = np.clip(np.rint(pos.astype(np.float64) * (1 << frac)), -8_388_608, 8_388_607).astype("<i4")
    pos_bytes = p_i32.view(np.uint8).reshape(n, 3, 4)[..., :3].tobytes()

    alphas = np.clip(np.rint(g["opacities"] * np.float32(255.0)), 0, 255).astype(np.uint8)
    sh0 = (_linear_to_srgb(g["colors"]) - np.float32(0.5)) / np.float32(np.sqrt(1.0 / (4.0 * np.pi)))
    colors = np.clip(np.rint(sh0 * np.float32(0.15 * 255.0) + np.float32(127.5)), 0, 255).astype(np.uint8)
    scales, rots = _pack_spz_shapes(g["singular_values"], g["quaternions"])

    header = struct.pack("<IIIBBBB", 0x5053474E, 2, n, 0, frac, 0, 0)
    tmp = path.with_suffix(".spz.tmp")
    with gzip.open(tmp, "wb", compresslevel=1) as f:
        f.write(header)
        f.write(pos_bytes)
        f.write(alphas.tobytes())
        f.write(colors.tobytes())
        f.write(scales.tobytes())
        f.write(rots.tobytes())
    _atomic_replace(tmp, path)


# ----------------------------------------------------------------------------
# Compute devices and ONNX Runtime sessions
# ----------------------------------------------------------------------------

EP_TRT, EP_DML, EP_CPU = "NvTensorRTRTXExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"
_trt_registered = ""


def _register_trt(ort) -> None:
    global _trt_registered
    if not _trt_registered:
        import onnxruntime_ep_nv_tensorrt_rtx as trt_ep

        ort.register_execution_provider_library(trt_ep.get_ep_name(), trt_ep.get_library_path())
        _trt_registered = trt_ep.get_ep_name()


def release_trt() -> None:
    global _trt_registered
    if _trt_registered:
        import onnxruntime as ort

        try:
            ort.unregister_execution_provider_library(_trt_registered)
        except Exception:  # noqa: BLE001
            LOG.exception("Failed to unregister TensorRT RTX plugin")
        _trt_registered = ""


def compute_options() -> list[dict]:
    """List available compute backends sorted by preference: TensorRT RTX, discrete DirectML, CPU, integrated."""
    import onnxruntime as ort

    ort.disable_telemetry_events()
    try:
        _register_trt(ort)
    except Exception as exc:  # noqa: BLE001
        LOG.info("TensorRT RTX unavailable: %s", exc)
    opts: dict[str, dict] = {}
    for d in ort.get_ep_devices():
        meta = d.device.metadata
        desc = meta.get("Description", "").strip()
        discrete = meta.get("Discrete") == "1"
        if d.ep_name == EP_TRT:
            op = {"id": "tensorrt", "name": f"TensorRT · {desc}", "order": 0}
        elif d.ep_name == EP_DML and "Basic Render" not in desc:
            op = {"id": f"directml:{meta.get('DxgiAdapterNumber', d.device.device_id)}",
                  "name": f"DirectML · {desc}", "order": 1 if discrete else 3}
        elif d.ep_name == EP_CPU:
            op = {"id": "cpu", "name": f"CPU · {desc}", "order": 2}
        else:
            continue
        opts.setdefault(op["id"], {**op, "device": d})
    return sorted(opts.values(), key=lambda o: o["order"])


@dataclass
class Session:
    session: object
    option: str  # tensorrt | directml:N | cpu
    name: str
    notice: str = ""

    def infer(self, image: np.ndarray, factor: float) -> dict[str, np.ndarray]:
        """image float32 [1,3,1536,1536] -> 5 NDC output arrays in float32."""
        names = [o.name for o in self.session.get_outputs()]
        outputs = self.session.run(names, {"image": image, "disparity_factor": np.array([factor], np.float32)})
        return {k: np.asarray(v, dtype=np.float32) for k, v in zip(names, outputs)}

    def close(self) -> None:
        self.session = None
        gc.collect()


def _session_for(op: dict, path: Path, models: Path, on_prepare) -> Session:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    if op["id"] == "cpu":
        return Session(ort.InferenceSession(str(path), so, providers=[EP_CPU]), "cpu", op["name"])
    if op["id"].startswith("directml"):
        so.enable_mem_pattern = False  # required by DirectML
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.add_provider_for_devices([op["device"]], {})
        return Session(ort.InferenceSession(str(path), so), op["id"], op["name"])
    cache = models / "trt_cache"
    cache.mkdir(exist_ok=True)
    first_time = not any(cache.iterdir())
    on_prepare(first_time)
    so.add_provider_for_devices([op["device"]], {"nv_runtime_cache_path": str(cache)})
    dummy = np.zeros((1, 3, INTERNAL_SIZE, INTERNAL_SIZE), np.float32)
    s = Session(ort.InferenceSession(str(path), so), "tensorrt", op["name"])
    s.infer(dummy, 1.0)
    if first_time:
        # Flush TensorRT engine cache immediately on first build so an abrupt exit does not lose it.
        s.session = None
        gc.collect()
        s.session = ort.InferenceSession(str(path), so)
        s.infer(dummy, 1.0)
    return s


def create_session(models: Path, option: str = "auto", on_prepare=lambda first: None,
                   fallback: bool = True) -> Session:
    """Create an inference session for the requested option ('auto' = best available), with optional fallback."""
    path = models / SHARP_ONNX_NAME
    if not path.exists():
        raise RuntimeError(f"Falta el modelo convertido ({path}).")
    available = compute_options()
    op = next((o for o in available if o["id"] == option), None)
    if op is None:
        if option != "auto":
            LOG.warning("Compute option %s not found on this PC; falling back to auto", option)
        op = available[0]
    candidates = [op]
    if fallback:
        ids = [o["id"] for o in available]
        cpu_idx = ids.index("cpu")
        candidates += [o for o in available[min(ids.index(op["id"]) + 1, cpu_idx):cpu_idx + 1] if o is not op]
    for c in candidates:
        try:
            s = _session_for(c, path, models, on_prepare)
        except Exception as exc:  # noqa: BLE001
            if c is candidates[-1]:
                raise
            LOG.warning("Failed to initialize %s; trying next option: %s", c["name"], exc, exc_info=True)
            continue
        if c is not op:
            s.notice = f"No se pudo usar {op['name']}: se usa {c['name']}" + (", mucho más lenta" if c["id"] == "cpu" else "")
        return s


def _create_da360_session(models: Path, option: str) -> object:
    """Load da360_fp16.onnx on the active device option (falling back to CPU if GPU memory is tight)."""
    import onnxruntime as ort

    path = models / DA360_ONNX_NAME
    if not path.exists():
        raise RuntimeError(f"Missing {path}. Download da360_fp16.onnx or run tools/convert_da360.py.")
    h, w = da360_size(models)
    available = compute_options()
    op = next((o for o in available if o["id"] == option), available[-1])
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if op["id"] == "cpu":
        return ort.InferenceSession(str(path), so, providers=[EP_CPU])
    try:
        if op["id"].startswith("directml"):
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.add_provider_for_devices([op["device"]], {})
            return ort.InferenceSession(str(path), so)
        cache = models / "trt_cache_da360"
        cache.mkdir(exist_ok=True)
        first_time = not any(cache.iterdir())
        so.add_provider_for_devices([op["device"]], {"nv_runtime_cache_path": str(cache)})
        dummy = np.zeros((1, 3, h, w), np.float32)
        s = ort.InferenceSession(str(path), so)
        s.run(["pred_disp"], {"image": dummy})
        if first_time:
            del s
            gc.collect()
            s = ort.InferenceSession(str(path), so)
            s.run(["pred_disp"], {"image": dummy})
        return s
    except Exception as exc:  # noqa: BLE001
        LOG.warning("DA360 could not use %s (%s); falling back to CPU", op["name"], exc)
        so_cpu = ort.SessionOptions()
        so_cpu.log_severity_level = 3
        return ort.InferenceSession(str(path), so_cpu, providers=[EP_CPU])


GPU_DUTY = 0.85  # cap GPU duty cycle at 85 % (matching app.js): rest between inferences


class SubprocessSession:
    """Runs ONNX Runtime in a child process so model loading never blocks the GUI or HTTP server."""

    def __init__(self, models: Path, option: str, on_prepare=lambda first: None, on_list=lambda opts: None,
                 fallback: bool = True) -> None:
        self._rest_until = 0.0
        self._callbacks = {"prepare": on_prepare, "options": on_list, "log": lambda r: LOG.log(*r)}
        self._p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker"], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            self.option, self.name, self.notice = self._request((models, option, fallback))
        except BaseException:
            self.close()
            raise

    @property
    def alive(self) -> bool:
        return self._p.poll() is None

    def _request(self, msg):
        try:
            pickle.dump(msg, self._p.stdin, protocol=5)
            self._p.stdin.flush()
            while True:
                kind, data = pickle.load(self._p.stdout)
                if kind == "ok":
                    return data
                if kind == "error":
                    raise RuntimeError(data)
                self._callbacks[kind](data)
        except (EOFError, OSError, pickle.UnpicklingError) as exc:
            raise RuntimeError("El motor de cálculo se ha cerrado de golpe") from exc

    def infer(self, image: np.ndarray, factor: float) -> dict[str, np.ndarray]:
        time.sleep(max(0.0, self._rest_until - time.time()))
        t0 = time.time()
        r = self._request((image, factor))
        if self.option != "cpu":
            self._rest_until = time.time() + (time.time() - t0) * (1 / GPU_DUTY - 1)
        return r

    def infer_da360(self, image: np.ndarray) -> np.ndarray:
        time.sleep(max(0.0, self._rest_until - time.time()))
        t0 = time.time()
        r = self._request(("da360", image))
        if self.option != "cpu":
            self._rest_until = time.time() + (time.time() - t0) * (1 / GPU_DUTY - 1)
        return r

    def close(self) -> None:
        with suppress(OSError):
            self._p.stdin.close()
        try:
            self._p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._p.kill()
            self._p.wait()
        self._p.stdout.close()


def _worker_main() -> None:
    """Child-process counterpart of SubprocessSession. Exits cleanly when stdin closes."""
    inp = sys.stdin.buffer
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # prevent library stdout noise from corrupting the pickle stream

    def send(kind: str, data) -> None:
        pickle.dump((kind, data), out, protocol=5)
        out.flush()

    class PipeLogHandler(logging.Handler):
        def emit(self, record):
            send("log", (record.levelno, self.format(record)))

    logging.basicConfig(level=logging.INFO, handlers=[PipeLogHandler()])
    session = None
    da360_session = None
    models_path = None
    with suppress(EOFError, OSError):
        while True:
            msg = pickle.load(inp)
            try:
                if session is None:
                    models_path, option, fallback = msg
                    send("options", [{k: v for k, v in o.items() if k != "device"} for o in compute_options()])
                    session = create_session(models_path, option, lambda first: send("prepare", first), fallback)
                    send("ok", (session.option, session.name, session.notice))
                elif isinstance(msg, tuple) and len(msg) == 2 and isinstance(msg[0], str) and msg[0] == "da360":
                    if da360_session is None:
                        da360_session = _create_da360_session(models_path, session.option)
                    disp = da360_session.run(["pred_disp"], {"image": msg[1]})[0]
                    send("ok", np.asarray(disp[0, 0], dtype=np.float32))
                else:
                    send("ok", session.infer(*msg))
            except OSError:
                raise
            except Exception as exc:  # noqa: BLE001
                send("error", str(exc) or exc.__class__.__name__)
    da360_session = None
    if session:
        session.close()
    release_trt()


def benchmark_option(models: Path, option: str) -> dict[str, float]:
    """Load an option and time one synthetic inference: returns load and inference seconds."""
    t0 = time.time()
    s = SubprocessSession(models, option, fallback=False)
    try:
        load_s = time.time() - t0
        x = np.random.default_rng(0).random((1, 3, INTERNAL_SIZE, INTERNAL_SIZE), dtype=np.float32)
        t0 = time.time()
        s.infer(x, 0.8)
        infer_s = time.time() - t0
    finally:
        s.close()
    return {"load": round(load_s, 1), "model": round(infer_s, 2)}


# ----------------------------------------------------------------------------
# Background Engine
# ----------------------------------------------------------------------------

_CMD_RELOAD = "\0reload"
_CMD_BENCHMARK = "\0benchmark"
_CMD_DOWNLOAD = "\0download"


class Engine:
    """Single-worker background queue that keeps the ONNX session resident."""

    def __init__(self, base: Path, library: Library) -> None:
        self.base = base
        self.models = models_dir(base)
        self.library = library
        self.settings_path = base / "settings.json"
        disk_cfg = self._read_settings()
        self.choice = disk_cfg.get("engine", "auto")
        self.settings_360 = sphere.normalize_360_settings(disk_cfg.get("settings_360"))
        self.settings_photo = normalize_photo_settings(disk_cfg.get("settings_photo"))
        self._cache_360: dict | None = None  # last 360 scene in RAM for fast re-alignment
        self.queue: queue.Queue = queue.Queue()
        self.status = "starting"  # starting | loading | preparing | benchmarking | ready | error
        self.detail = ""
        self.device = ""
        self.gpu = ""
        self.active: set[str] = set()  # scenes currently in inference or post-processing
        self.options: list[dict] = []
        self.benchmarks: dict[str, dict] = {}
        self._session: SubprocessSession | None = None
        self._post = ThreadPoolExecutor(max_workers=1, thread_name_prefix="post")
        self._last_post = None
        self._closing = False
        self._parked: list[str] = []
        self._timings: dict = dict(disk_cfg.get("timings") or {})
        self._phase_t0 = 0.0
        self._phase_est = 0.0
        self._rem_after = 0.0
        threading.Thread(target=self._loop, daemon=True, name="engine").start()

    def _dev_timing(self, key: str, defaults: tuple[float, float, float]) -> float:
        """Return persisted EMA seconds for (tensorrt, directml, cpu) on this PC."""
        if MOCK_MODE:
            return 0.4
        dev = self.device or "cpu"
        saved = self._timings.get(dev, {}).get(key)
        if isinstance(saved, (int, float)) and saved > 0.1:
            return float(saved)
        if key in ("photo", "face"):
            b = self.benchmarks.get(dev)
            if b and b.get("model") is not None:
                return float(b["model"]) + (2.5 if key == "photo" else 0.8)
        if dev == "tensorrt":
            return defaults[0]
        if dev.startswith("directml"):
            return defaults[1]
        return defaults[2]

    def _record_timing(self, key: str, seconds: float) -> None:
        if MOCK_MODE or not self.device or seconds <= 0.1 or seconds > 600:
            return
        dev_map = dict(self._timings.get(self.device) or {})
        prev = dev_map.get(key)
        dev_map[key] = round(seconds if not prev else 0.65 * float(prev) + 0.35 * seconds, 2)
        self._timings[self.device] = dev_map
        with suppress(OSError):
            self._save_settings(timings=self._timings)

    def _set_eta_phase(self, phase_est: float, rem_after: float = 0.0) -> None:
        self._phase_t0 = time.time()
        self._phase_est = max(0.5, float(phase_est))
        self._rem_after = max(0.0, float(rem_after))

    def _eta_seconds(self) -> tuple[int | None, int | None]:
        if not self.current or self._phase_t0 <= 0:
            return None, None
        elapsed = max(0.0, time.time() - self._phase_t0)
        rem = max(0.0, self._phase_est - elapsed) + self._rem_after
        eta_cur = 0 if rem < 1.0 else int(round(rem))
        q = self.queue.qsize()
        photo_s = self._dev_timing("photo", (8.0, 11.0, 45.0))
        eta_all = eta_cur if q == 0 else max(1, int(round(rem + q * photo_s)))
        return eta_cur, eta_all

    @property
    def current(self) -> str | None:
        with self.library._lock:
            return next(iter(self.active), None)

    def summary(self) -> dict:
        s = self._session
        eta_cur, eta_all = self._eta_seconds()
        return {
            "status": self.status,
            "detail": self.detail,
            "device": self.device,
            "gpu": self.gpu,
            "notice": s.notice if s else "",
            "current": self.current,
            "queued": self.queue.qsize(),
            "eta": eta_cur,
            "eta_total": eta_all,
            "mock": MOCK_MODE,
            "choice": self.choice,
            "options": self.options,
            "benchmarks": self.benchmarks,
            "lib_v": self.library.signature(),
            "extensions": sorted(EXTENSIONS),
            "da360": da360_available(self.models),
            "geocalib": focal.is_available(self.models),
            "gsbox": find_gsbox(self.base) is not None,
            "missing_models": missing_models(self.models),
            "settings_360": self.settings_360,
            "settings_photo": self.settings_photo,
            "library_dir": str(self.library.root),
        }

    def enqueue(self, scene_id: str) -> None:
        self.queue.put(scene_id)

    def _save_settings(self, **updates) -> None:
        tmp = self.settings_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({**self._read_settings(), **updates}, indent=1), encoding="utf-8")
        _atomic_replace(tmp, self.settings_path)

    def set_settings_360(self, data: dict) -> dict:
        self.settings_360 = sphere.normalize_360_settings(data)
        self._save_settings(settings_360=self.settings_360)
        return self.settings_360

    def set_settings_photo(self, data: dict) -> dict:
        self.settings_photo = normalize_photo_settings(data)
        self._save_settings(settings_photo=self.settings_photo)
        return self.settings_photo

    def switch_library(self, new_lib: Library) -> None:
        if self.active or not self.queue.empty():
            raise FileExistsError("Espera a que terminen las escenas en proceso antes de cambiar la biblioteca")
        self._wait_post()
        self._cache_360 = None
        self.library = new_lib
        self._save_settings(library_dir=str(new_lib.root))

    def drop_cache(self, scene_id: str) -> None:
        if self._cache_360 and self._cache_360.get("id") == scene_id:
            self._cache_360 = None

    def reprocess_360(self, scene_id: str, settings: dict | None = None) -> Entry:
        with self.library._lock:
            e = self.library.get(scene_id)
            if e is None:
                raise KeyError("No existe")
            if not e.is_sphere:
                raise ValueError("Esta escena no es una panorámica 360°")
            if scene_id in self.active or e.status in ("queued", "processing"):
                raise FileExistsError("Esta escena ya se está procesando")
            cfg = self.set_settings_360(settings) if settings is not None else sphere.normalize_360_settings(e.settings_360 or self.settings_360)
            e.settings_360 = cfg
            e.status, e.error = "queued", ""
            self.library.save(e)
            self.enqueue(scene_id)
            return e

    def reprocess_photo(self, scene_id: str, settings: dict | None = None) -> Entry:
        with self.library._lock:
            e = self.library.get(scene_id)
            if e is None:
                raise KeyError("No existe")
            if e.is_sphere:
                raise ValueError("Usa los ajustes 360° para panorámicas")
            if scene_id in self.active or e.status in ("queued", "processing"):
                raise FileExistsError("Esta escena ya se está procesando")
            e.settings_photo = normalize_photo_settings(settings)
            e.status, e.error = "queued", ""
            self.library.save(e)
            self.enqueue(scene_id)
            return e

    def select_option(self, option: str) -> None:
        if option != "auto" and option not in {o["id"] for o in self.options}:
            raise ValueError(f"Unknown engine option: {option}")
        self.choice = option
        self._save_settings(engine=option)
        self.queue.put(_CMD_RELOAD)

    def benchmark(self, options: list[str]) -> None:
        valid = [o for o in options if o in {x["id"] for x in self.options}]
        if not valid:
            raise ValueError("No valid compute options to benchmark")
        self.queue.put((_CMD_BENCHMARK, valid))

    def download_missing_models(self) -> list[str]:
        missing = missing_models(self.models)
        if not missing:
            raise ValueError("Todos los modelos ya están descargados")
        if self.status in ("downloading", "benchmarking", "loading", "preparing") or self.active:
            raise ValueError("El motor está ocupado; espera a que termine")
        self.status = "downloading"
        self.detail = "Preparando descarga de modelos…"
        self.queue.put(_CMD_DOWNLOAD)
        return missing

    def _release_session(self) -> None:
        if self._session:
            self._session.close()
            self._session = None

    def _wait_post(self) -> None:
        if self._last_post is not None:
            try:
                self._last_post.result()
            except Exception:  # noqa: BLE001 - logged in _finalize
                pass
            self._last_post = None

    def close(self) -> None:
        self._closing = True
        self._wait_post()
        self._post.shutdown(wait=True)
        self._release_session()

    def _read_settings(self) -> dict:
        try:
            return json.loads(self.settings_path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return {}
        except Exception:  # noqa: BLE001
            LOG.exception("Corrupted settings.json; ignoring")
            return {}

    def _on_prepare(self, first: bool) -> None:
        if first:
            self.status = "preparing"
            self.detail = "Preparando el modelo para tu tarjeta gráfica (solo la primera vez)"

    def _on_list(self, opts: list[dict]) -> None:
        self.options = opts

    def _load(self) -> None:
        if MOCK_MODE:
            self.device, self.gpu = "mock", "modo de prueba (sin modelo)"
            self.status, self.detail = "ready", ""
            return
        self._release_session()
        self.status, self.detail = "loading", "Cargando el modelo"
        t0 = time.time()
        s = SubprocessSession(self.models, self.choice, self._on_prepare, self._on_list)
        LOG.info("Model ready in %.1f s with %s", time.time() - t0, s.name)
        self._session = s
        self.device, self.gpu = s.option, s.name
        self.status, self.detail = "ready", s.notice

    def _run_benchmarks(self, ids: list[str]) -> None:
        self._release_session()
        names = {o["id"]: o["name"] for o in self.options}
        for i, oid in enumerate(ids, 1):
            self.status, self.detail = "benchmarking", f"Midiendo {names[oid]} ({i}/{len(ids)})…"
            self.benchmarks[oid] = {"running": True}
            try:
                self.benchmarks[oid] = benchmark_option(self.models, oid)
            except Exception as exc:  # noqa: BLE001
                LOG.warning("Benchmark failed for %s", oid, exc_info=True)
                self.benchmarks[oid] = {"error": str(exc) or exc.__class__.__name__}
        self._try_load()

    def _infer_photo(self, img_path: Path, f35: float = 0.0,
                     focal_source: str = "", settings: dict | None = None) -> tuple[dict[str, np.ndarray], float, int, int, float, str]:
        im = open_rgb(img_path)
        image = np.asarray(im)
        h, w = image.shape[:2]
        if not f35:
            f35_exif, focal_source = read_exif_focal(img_path)
            f35 = f35_exif or 30.0
        if focal_source == "no_exif" and focal.is_available(self.models):
            est = focal.estimate_focal_35mm(im, self.models)
            if est is not None:
                f35, focal_source = est, "geocalib"
        cfg = normalize_photo_settings(settings)
        if cfg["enhance"] != "none":
            image = sphere.enhance_image(image, cfg["enhance"])
        if cfg["deblur"] != "none":
            image = sphere.deblur_image(image, cfg["deblur"])
        f_px = convert_focallength(w, h, f35)
        ndc = self._session.infer(resize_input(image), f_px / w)
        return ndc, f_px, w, h, f35, focal_source

    def _predict_mock(self, img_path: Path, dst_spz: Path, f35: float) -> tuple[float, int, int, tuple[int, float, float, float]]:
        """Synthetic test splat without loading the ONNX model."""
        im = open_rgb(img_path)
        w0, h0 = im.size
        im.thumbnail((640, 640))
        px = np.asarray(im, dtype=np.float32) / 255.0
        h, w = px.shape[:2]
        f_full = f35 * np.hypot(w0, h0) / np.hypot(36, 24)
        f = f_full * w / w0
        v, u = np.mgrid[0:h, 0:w].astype(np.float32)
        depth = 2.0 + 6.0 * np.clip(1.0 - v / h, 0, 1) ** 1.5 + 0.3 * np.sin(u / w * 12)
        x = (u - w / 2) / f * depth
        y = (v - h / 2) / f * depth
        n = h * w
        sz = np.maximum(depth / f * 0.9, 1e-4).reshape(-1)
        g = {
            "mean_vectors": np.stack([x, y, depth], -1).reshape(n, 3).astype(np.float32),
            "singular_values": np.stack([sz, sz, sz * np.float32(np.exp(-1.0))], -1).astype(np.float32),
            "quaternions": np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
            "colors": np.power(np.clip(px.reshape(n, 3), 0, 1), 2.2).astype(np.float32),
            "opacities": np.full(n, 0.98, np.float32),
        }
        self._backup_prev_splat(dst_spz)
        save_spz(g, dst_spz)
        time.sleep(0.2)
        return float(f_full), w0, h0, depth_stats(g["mean_vectors"][:, 2])

    def _try_load(self) -> None:
        try:
            self._load()
            while self._parked:
                self.queue.put(self._parked.pop(0))
        except Exception as exc:  # noqa: BLE001
            LOG.exception("Model load failed")
            self.status = "error"
            self.detail = f"No se pudo cargar el modelo: {exc}"

    def _run_download(self) -> None:
        self._wait_post()
        self._release_session()
        self.status = "downloading"

        def on_progress(name: str, done: int, total: int, idx: int, count: int) -> None:
            pct = f" {100 * done / total:.0f}%" if total else ""
            self.detail = f"Descargando {name} ({idx}/{count}){pct}…"

        try:
            download_models(self.models, on_progress=on_progress)
            self._try_load()
        except Exception as exc:  # noqa: BLE001
            LOG.exception("Model download failed")
            self.status = "error"
            self.detail = f"No se pudieron descargar los modelos: {exc}"

    def _loop(self) -> None:
        self._try_load()
        while True:
            cmd = self.queue.get()
            if self._closing:
                return
            try:
                if self._session and not self._session.alive:
                    LOG.warning("Inference worker exited unexpectedly; reloading")
                    self._try_load()
                if cmd == _CMD_RELOAD:
                    self._wait_post()
                    self._try_load()
                elif cmd == _CMD_DOWNLOAD:
                    self._run_download()
                elif isinstance(cmd, tuple) and cmd[0] == _CMD_BENCHMARK:
                    self._wait_post()
                    self._run_benchmarks(cmd[1])
                elif self._session is not None or MOCK_MODE:
                    self._process(cmd)
                else:
                    LOG.warning("No model loaded; parking %s", cmd)
                    self._parked.append(cmd)
            except Exception:  # noqa: BLE001
                LOG.exception("Engine failed on %s; continuing queue", cmd)

    def _finish_entry(self, e: Entry) -> None:
        """Persist entry metadata and release active lock, retrying briefly if Windows locks meta.json."""
        try:
            for i in range(5):
                try:
                    with self.library._lock:
                        if (self.library.scene_dir(e.id) / "meta.json").exists():
                            self.library.save(e)
                        self.active.discard(e.id)
                    return
                except OSError:
                    if i == 4:
                        raise
                    time.sleep(1)
        except Exception:  # noqa: BLE001
            LOG.exception("Could not persist result for %s", e.id)
        finally:
            with self.library._lock:
                self.active.discard(e.id)
                if not self.active:
                    self._phase_t0 = 0.0
                    self._phase_est = self._rem_after = 0.0

    def _backup_prev_splat(self, dst_spz: Path) -> None:
        if dst_spz.exists():
            with suppress(OSError):
                shutil.copy2(dst_spz, dst_spz.with_name("splat_prev.spz"))

    def _finalize(self, e: Entry, folder: Path, ndc: dict[str, np.ndarray],
                  f_px: float, w: int, h: int, t0: float, clean_edges: bool = False) -> None:
        """Background CPU stage (unproject + optional edge cleanup + SPZ) overlapped with next GPU inference."""
        try:
            photo_s = self._dev_timing("photo", (8.0, 11.0, 45.0))
            self._set_eta_phase(max(2.0, photo_s * 0.35), 0.0)
            met = unproject_gaussians(ndc, f_px, w, h)
            if clean_edges:
                met = clean_stretched_edges(met)
            dst_spz = folder / "splat.spz"
            self._backup_prev_splat(dst_spz)
            save_spz(met, dst_spz)
            n, dmin, dfocus, dmax = depth_stats(met["mean_vectors"][:, 2])
            e.focal_px, e.width, e.height = f_px, w, h
            e.n_gaussians, e.depth_min, e.depth_focus, e.depth_max = n, dmin, dfocus, dmax
            e.splat = "splat.spz"
            e.seconds = round(time.time() - t0, 1)
            self._record_timing("photo", time.time() - t0)
            e.status = "ready"
        except Exception as exc:  # noqa: BLE001
            LOG.error("Post-processing error for %s\n%s", e.id, traceback.format_exc())
            e.status, e.error = "error", str(exc) or exc.__class__.__name__
        finally:
            self._finish_entry(e)

    def _predict_sphere(self, e: Entry, img_path: Path, folder: Path,
                        info: sphere.SphereInfo) -> tuple[float, int, int, tuple[int, float, float, float], bool]:
        """Convert an equirectangular 360 panorama to a merged 3D splat with DA360/overlap and RAM cache."""
        cfg = sphere.normalize_360_settings(e.settings_360 or self.settings_360)
        e.settings_360 = cfg
        dst_spz = folder / "splat.spz"
        map_path = folder / "da360_depth.jpg"

        if MOCK_MODE:
            pano = np.asarray(open_rgb(img_path))
            h0, w0 = pano.shape[:2]
            pano = sphere.enhance_image(pano, cfg["enhance"])
            im = Image.fromarray(pano)
            im.thumbnail((512, 256))
            px = np.asarray(im, dtype=np.float32) / 255.0
            h, w = px.shape[:2]
            v, u = np.mgrid[0:h, 0:w].astype(np.float32)
            lon = ((u + 0.5) / w - 0.5) * 2.0 * np.pi
            lat = (0.5 - (v + 0.5) / h) * np.pi
            r = 4.0 + 0.5 * np.cos(lon * 3.0)
            pos = np.stack([r * np.cos(lat) * np.sin(lon), -r * np.sin(lat), r * np.cos(lat) * np.cos(lon)], -1).reshape(-1, 3)
            n = len(pos)
            g = {
                "mean_vectors": pos.astype(np.float32),
                "singular_values": np.full((n, 3), 0.04, np.float32),
                "quaternions": np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
                "colors": np.power(np.clip(px.reshape(n, 3), 0, 1), 2.2).astype(np.float32),
                "opacities": np.full(n, 0.98, np.float32),
            }
            self._backup_prev_splat(dst_spz)
            save_spz(g, dst_spz)
            return 690.0, w0, h0, depth_stats(np.linalg.norm(pos, axis=1)), False

        face_key = (e.id, cfg["sides"], cfg["poles"], cfg["overlap"], cfg["pole_cutoff"], cfg["enhance"], cfg["deblur"])
        da360_key = (e.id, cfg["enhance"])
        cache = self._cache_360 if self._cache_360 and self._cache_360.get("id") == e.id else None
        pano: np.ndarray | None = None
        prev_detail = self.detail
        try:
            if cache and cache.get("face_key") == face_key:
                active_faces = cache["faces"]
                gaussians = cache["gaussians"]
                w0, h0 = cache["width"], cache["height"]
            else:
                self.detail = "360° · preparando panorámica…"
                pano = np.asarray(open_rgb(img_path))
                h0, w0 = pano.shape[:2]
                pano = sphere.enhance_image(pano, cfg["enhance"])
                active_faces = []
                projections: list[np.ndarray] = []
                for face in sphere.build_sphere_faces(cfg["sides"], cfg["poles"], cfg["overlap"], cfg["pole_cutoff"]):
                    face_img, cov = sphere.project_face(pano, info, face)
                    if cov >= 0.05:
                        active_faces.append(face)
                        projections.append(face_img)
                if not active_faces:
                    raise RuntimeError("No se encontraron píxeles válidos en la panorámica")

                if cfg["deblur"] != "none":
                    for i in range(len(projections)):
                        self.detail = f"360° · antitrepidación {i + 1}/{len(projections)}"
                        projections[i] = sphere.deblur_image(projections[i], cfg["deblur"])

                gaussians = []
                fut = None
                face_s = self._dev_timing("face", (3.2, 4.8, 38.0))
                merge_s = self._dev_timing("merge360", (9.0, 10.0, 12.0))
                da_extra = 1.5 if cfg["alignment"] == "da360" and da360_available(self.models) else 0.0
                for i, (face, face_img) in enumerate(zip(active_faces, projections), 1):
                    self.detail = f"360° · cara {i}/{len(active_faces)}"
                    self._set_eta_phase(face_s, (len(active_faces) - i) * face_s + da_extra + merge_s)
                    tf = time.time()
                    ndc = self._session.infer(resize_input(face_img), face.f_px / face.width)
                    if fut is not None:
                        gaussians.append(fut.result())
                    fut = self._post.submit(unproject_gaussians, ndc, face.f_px, face.width, face.height)
                    self._record_timing("face", time.time() - tf)
                    face_s = self._dev_timing("face", (3.2, 4.8, 38.0))
                if fut is not None:
                    gaussians.append(fut.result())

            disp_pano: np.ndarray | None = None
            want_da360 = (cfg["alignment"] == "da360" and info.full_360
                          and info.crop_h >= info.full_h - 4 and da360_available(self.models))
            if want_da360:
                if cache and cache.get("da360_key") == da360_key and cache.get("disp_pano") is not None:
                    disp_pano = cache["disp_pano"]
                else:
                    self.detail = "360° · calculando profundidad DA360…"
                    if pano is None:
                        pano = sphere.enhance_image(np.asarray(open_rgb(img_path)), cfg["enhance"])
                    dh, dw = da360_size(self.models)
                    im_d = Image.fromarray(pano).resize((dw, dh), Image.Resampling.BILINEAR)
                    x_d = np.ascontiguousarray((np.asarray(im_d, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None])
                    disp_pano = self._session.infer_da360(x_d)
                sphere.save_depth_map(disp_pano, map_path)
            else:
                with suppress(OSError):
                    map_path.unlink(missing_ok=True)

            self._cache_360 = {
                "id": e.id, "face_key": face_key, "da360_key": da360_key,
                "faces": active_faces, "gaussians": gaussians,
                "width": w0, "height": h0,
                "disp_pano": disp_pano if disp_pano is not None else (
                    cache.get("disp_pano") if cache and cache.get("da360_key") == da360_key else None
                ),
            }

            self.detail = "360° · alineando y fusionando…"
            self._set_eta_phase(self._dev_timing("merge360", (9.0, 10.0, 12.0)), 0.0)
            tm = time.time()
            gs_in = [clean_stretched_edges(g) for g in gaussians] if cfg.get("clean_edges") else gaussians
            met = sphere.merge_sphere(
                active_faces, gs_in, info, _quat_from_rot,
                alignment=cfg["alignment"], disp_pano=disp_pano,
                grid_res=cfg["grid"], detail=cfg["detail"],
            )
            self._backup_prev_splat(dst_spz)
            save_spz(met, dst_spz)
            self._record_timing("merge360", time.time() - tm)
            radii = np.linalg.norm(met["mean_vectors"], axis=1)
            return active_faces[0].f_px, w0, h0, depth_stats(radii), disp_pano is not None
        finally:
            if self.status == "ready":
                self.detail = prev_detail

    def _predict_stitch(self, e: Entry, folder: Path) -> tuple[float, int, int, float, str, tuple[int, float, float, float]]:
        """Stitch 2-8 overlapping same-spot photos into one 3D splat using pure-rotation alignment."""
        cfg = normalize_photo_settings(e.settings_photo or self.settings_photo)
        e.settings_photo = cfg
        paths = [folder / f for f in e.stitch_files]
        images: list[np.ndarray] = []
        focals_px: list[float] = []
        focals_35: list[float] = []
        sources: list[str] = []
        prev_detail = self.detail
        try:
            self.detail = f"Uniendo {len(paths)} fotos · alineando…"
            for p in paths:
                im = open_rgb(p)
                w, h = im.size
                f35, src_f = read_exif_focal(p)
                if f35 is None and not MOCK_MODE and focal.is_available(self.models):
                    est = focal.estimate_focal_35mm(im, self.models)
                    if est is not None:
                        f35, src_f = est, "geocalib"
                f35_val = float(f35 or 30.0)
                f_px = convert_focallength(w, h, f35_val)
                arr = np.asarray(im)
                if cfg["enhance"] != "none":
                    arr = sphere.enhance_image(arr, cfg["enhance"])
                if cfg["deblur"] != "none":
                    arr = sphere.deblur_image(arr, cfg["deblur"])
                images.append(arr)
                focals_px.append(f_px)
                focals_35.append(f35_val)
                sources.append(src_f)

            if MOCK_MODE:
                try:
                    rotations, ref_idx = stitch.estimate_rotations(images, focals_px, e.stitch_files)
                except stitch.StitchError:
                    # Synthetic flat-color test images have no SIFT keypoints; use evenly spaced rotations.
                    ref_idx = len(images) // 2
                    rotations = []
                    for i in range(len(images)):
                        ang = math.radians((i - ref_idx) * 20.0)
                        c, s = math.cos(ang), math.sin(ang)
                        rotations.append(np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64))
            else:
                rotations, ref_idx = stitch.estimate_rotations(images, focals_px, e.stitch_files)

            faces = stitch.build_stitch_faces(images, focals_px, rotations)
            dst_spz = folder / "splat.spz"
            if MOCK_MODE:
                f_ref, w_ref, h_ref, stats = self._predict_mock(paths[ref_idx], dst_spz, focals_35[ref_idx])
                return f_ref, w_ref, h_ref, focals_35[ref_idx], sources[ref_idx], stats

            face_s = self._dev_timing("face", (3.2, 4.8, 38.0))
            merge_s = self._dev_timing("merge360", (9.0, 10.0, 12.0))
            gaussians: list[dict[str, np.ndarray]] = []
            fut = None
            for i, (face, img_arr) in enumerate(zip(faces, images), 1):
                self.detail = f"Uniendo fotos · {i}/{len(faces)}"
                self._set_eta_phase(face_s, (len(faces) - i) * face_s + merge_s)
                tf = time.time()
                ndc = self._session.infer(resize_input(img_arr), face.f_px / face.width)
                if fut is not None:
                    gaussians.append(fut.result())
                fut = self._post.submit(unproject_gaussians, ndc, face.f_px, face.width, face.height)
                self._record_timing("face", time.time() - tf)
                face_s = self._dev_timing("face", (3.2, 4.8, 38.0))
            if fut is not None:
                gaussians.append(fut.result())

            self.detail = "Uniendo fotos · fusionando en 3D…"
            self._set_eta_phase(merge_s, 0.0)
            tm = time.time()
            gs_in = [clean_stretched_edges(g) for g in gaussians] if cfg.get("clean_edges") else gaussians
            met = sphere.merge_sphere(
                faces, gs_in, None, _quat_from_rot,
                alignment="overlap",
            )
            self._backup_prev_splat(dst_spz)
            save_spz(met, dst_spz)
            self._record_timing("merge360", time.time() - tm)
            # Update primary file & thumbnail to the central reference photo
            e.file = e.stitch_files[ref_idx]
            with suppress(Exception):
                create_thumbnail(paths[ref_idx], folder / "thumb.jpg")
            h_ref, w_ref = images[ref_idx].shape[:2]
            return focals_px[ref_idx], w_ref, h_ref, focals_35[ref_idx], sources[ref_idx], depth_stats(met["mean_vectors"][:, 2])
        finally:
            if self.status == "ready":
                self.detail = prev_detail

    def _process(self, scene_id: str) -> None:
        with self.library._lock:
            e = self.library.get(scene_id)
            if e is None or e.status == "error":
                return
            self.active.add(scene_id)
            folder = self.library.scene_dir(scene_id)
        t0 = time.time()
        photo_s = self._dev_timing("photo", (8.0, 11.0, 45.0))
        self._set_eta_phase(photo_s * 0.65, photo_s * 0.35)
        delegated = False
        try:
            e.status, e.error = "processing", ""
            self.library.save(e)
            img_path = folder / e.file
            if e.stitch_files:
                self._wait_post()
                f_px, w, h, f35, src_f, (n, dmin, dfocus, dmax) = self._predict_stitch(e, folder)
                e.focal_px, e.width, e.height = f_px, w, h
                e.focal_35mm, e.focal_source = f35, src_f
                e.n_gaussians, e.depth_min, e.depth_focus, e.depth_max = n, dmin, dfocus, dmax
                e.splat = "splat.spz"
                e.seconds = round(time.time() - t0, 1)
                e.status = "ready"
            else:
                info_s = sphere.detect_sphere(img_path, size=(e.width, e.height) if e.width and e.height else None,
                                              allow_2to1=e.is_sphere)
                if info_s is not None:
                    self._wait_post()
                    f_px, w, h, (n, dmin, dfocus, dmax), has_map = self._predict_sphere(e, img_path, folder, info_s)
                    e.is_sphere = True
                    e.has_da360_map = has_map
                    e.focal_px, e.width, e.height = f_px, w, h
                    e.n_gaussians, e.depth_min, e.depth_focus, e.depth_max = n, dmin, dfocus, dmax
                    e.splat = "splat.spz"
                    e.seconds = round(time.time() - t0, 1)
                    e.status = "ready"
                elif MOCK_MODE:
                    self._wait_post()
                    f_px, w, h, (n, dmin, dfocus, dmax) = self._predict_mock(img_path, folder / "splat.spz", e.focal_35mm)
                    e.focal_px, e.width, e.height = f_px, w, h
                    e.n_gaussians, e.depth_min, e.depth_focus, e.depth_max = n, dmin, dfocus, dmax
                    e.splat = "splat.spz"
                    e.seconds = round(time.time() - t0, 1)
                    e.status = "ready"
                else:
                    cfg_p = normalize_photo_settings(e.settings_photo or self.settings_photo)
                    e.settings_photo = cfg_p
                    ndc, f_px, w, h, f35, src_f = self._infer_photo(img_path, e.focal_35mm, e.focal_source, cfg_p)
                    e.focal_35mm, e.focal_source = f35, src_f
                    self._wait_post()
                    self._last_post = self._post.submit(self._finalize, e, folder, ndc, f_px, w, h, t0, cfg_p["clean_edges"])
                    delegated = True
        except Exception as exc:  # noqa: BLE001
            if self._closing:
                e.status = "queued"
            else:
                LOG.error("Error processing %s\n%s", scene_id, traceback.format_exc())
                e.status, e.error = "error", str(exc) or exc.__class__.__name__
        finally:
            if not delegated:
                self._finish_entry(e)


def _cli_download_models() -> int:
    target = models_dir(Path(__file__).resolve().parents[1])
    if not missing_models(target):
        print(f"All ONNX models are already present in {target}.")
        return 0
    print(f"Downloading pre-converted ONNX FP16 models from {HF_MODELS_REPO} -> {target}")

    def show(name: str, done: int, total: int, idx: int, count: int) -> None:
        if total:
            filled = int(30 * min(done, total) / total)
            bar = "#" * filled + "." * (30 - filled)
            end = "\n" if done >= total else ""
            print(f"\r  [{idx}/{count}] {name:20s} [{bar}] {done / 1e6:6.1f} / {total / 1e6:6.1f} MB", end=end, flush=True)
        else:
            print(f"\r  [{idx}/{count}] {name:20s} {done / 1e6:6.1f} MB", end="", flush=True)

    try:
        download_models(target, on_progress=show)
    except Exception as exc:  # noqa: BLE001
        print(f"\nERROR downloading models: {exc}", flush=True)
        return 1
    print("All models downloaded successfully.")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        _worker_main()
    elif sys.argv[1:] == ["--download-models"]:
        sys.exit(_cli_download_models())
