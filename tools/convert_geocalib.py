"""Convert GeoCalib (ETH CVG, Apache-2.0 / CC-BY-4.0) to ONNX FP16 for SharpSplatStudio.

Exports only the convolutional perspective-fields network (MSCAN + LightHamHead, ~60 MB FP16);
the 3-variable Levenberg-Marquardt focal solver runs in pure NumPy in app/focal.py.

Usage: python tools/convert_geocalib.py --geocalib-dir DIR [--checkpoint PATH] [--models DIR]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "app"))
import engine  # noqa: E402
import focal  # noqa: E402

CKPT_URL = "https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar"
CKPT_NAME = "geocalib-pinhole.tar"


class ConversionError(Exception):
    """User-facing conversion failure."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def find_weights(models: Path, arg_path: Path | None) -> Path:
    if arg_path is not None:
        if not arg_path.exists():
            raise ConversionError(f"Checkpoint not found: {arg_path}")
        return arg_path
    dst = models / CKPT_NAME
    if dst.exists():
        return dst
    print(f"  Downloading {CKPT_URL}...", flush=True)
    tmp = dst.with_suffix(".part")
    urllib.request.urlretrieve(CKPT_URL, tmp)
    os.replace(tmp, dst)
    return dst


def load_network(geocalib_dir: Path, ckpt_path: Path):
    """Load only backbone + ll_enc + perspective_decoder (without kornia or cv2)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def load_mod(name: str, file_path: Path):
        spec = importlib.util.spec_from_file_location(name, file_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    pkg = type(sys)("geocalib")
    pkg.__path__ = [str(geocalib_dir / "geocalib")]
    sys.modules["geocalib"] = pkg
    mods = load_mod("geocalib.modules", geocalib_dir / "geocalib" / "modules.py")

    # Deterministic NMF2D basis: avoids dynamic torch.rand during ONNX export.
    torch.manual_seed(0)
    fixed_basis = F.normalize(torch.rand((1, 512, 64)), dim=1)

    def _build_fixed_bases(self, B: int, S: int, D: int, R: int, device="cpu"):
        return self._fixed_bases.to(device)

    mods.NMF2D._build_bases = _build_fixed_bases

    class LowLevelEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = mods.ConvModule(3, 64, kernel_size=3, padding=1)
            self.conv2 = mods.ConvModule(64, 64, kernel_size=3, padding=1)

        def forward(self, x):
            return self.conv2(self.conv1(x))

    class UpDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = mods.LightHamHead()
            self.linear_pred_up = nn.Conv2d(self.decoder.out_channels, 2, kernel_size=1)

        def forward(self, feats):
            x, log_c = self.decoder(feats)
            return F.normalize(self.linear_pred_up(x), dim=1), torch.sigmoid(log_c)

    class LatitudeDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = mods.LightHamHead()
            self.linear_pred_latitude = nn.Conv2d(self.decoder.out_channels, 1, kernel_size=1)

        def forward(self, feats):
            x, log_c = self.decoder(feats)
            eps = 1e-5
            lat = torch.asin(torch.clamp(torch.tanh(self.linear_pred_latitude(x)), -1.0 + eps, 1.0 - eps))
            return lat, torch.sigmoid(log_c)

    class PerspectiveDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.up_head = UpDecoder()
            self.latitude_head = LatitudeDecoder()

        def forward(self, feats):
            up, uc = self.up_head(feats)
            lat, lc = self.latitude_head(feats)
            return up, lat, uc, lc

    class GeoCalibNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = mods.MSCAN()
            self.ll_enc = LowLevelEncoder()
            self.perspective_decoder = PerspectiveDecoder()

        def forward(self, image):
            feats = {"hl": self.backbone({"image": image})["features"], "ll": self.ll_enc(image)}
            return self.perspective_decoder(feats)

    net = GeoCalibNet().eval()
    for m in net.modules():
        if isinstance(m, mods.NMF2D):
            m.register_buffer("_fixed_bases", fixed_basis.clone(), persistent=False)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt)
    target_keys = set(net.state_dict().keys())
    if not (set(sd.keys()) & target_keys):
        sd = {".".join(k.split(".")[:1] + k.split(".")[2:]): v for k, v in sd.items()}
    loaded = {k: v for k, v in sd.items() if k in target_keys}
    missing, _ = net.load_state_dict(loaded, strict=False)
    if missing:
        raise ConversionError(f"Missing {len(missing)} GeoCalib weights: {missing[:5]}")
    return net.eval()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--geocalib-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--models", type=Path, default=engine.models_dir(BASE))
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--reuse-intermediate", action="store_true")
    a = ap.parse_args()

    models: Path = a.models
    models.mkdir(parents=True, exist_ok=True)
    intermediate = models / "_intermediate_geocalib" / "geocalib_fp32.onnx"
    final = models / focal.GEOCALIB_ONNX_NAME

    print("[1/4] Loading GeoCalib...", flush=True)
    ckpt_path = find_weights(models, a.checkpoint)
    net = load_network(a.geocalib_dir, ckpt_path)

    import torch

    x = torch.rand(1, 3, 320, 416)
    with torch.no_grad():
        ref = [t.numpy() for t in net(x)]

    outputs = ["up_field", "latitude_field", "up_confidence", "latitude_confidence"]
    if a.reuse_intermediate and intermediate.exists():
        print("[2/4] Reusing intermediate ONNX FP32...", flush=True)
    else:
        print("[2/4] Exporting to ONNX FP32 (dynamic height/width)...", flush=True)
        intermediate.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            net, (x,), str(intermediate), dynamo=False, opset_version=a.opset,
            input_names=["image"], output_names=outputs,
            dynamic_axes={"image": {2: "height", 3: "width"},
                          **{k: {2: "height", 3: "width"} for k in outputs}},
        )

    print("[3/4] Converting to FP16...", flush=True)
    import warnings
    import onnx
    from onnxconverter_common import float16

    m = onnx.load(str(intermediate))
    # Keep final heads and NMF in FP32 with shape inference enabled.
    fp32_nodes = [n.name for n in m.graph.node if any(k in n.name.lower() for k in ("ham/", "linear_pred", "asin", "tanh"))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m16 = float16.convert_float_to_float16(m, keep_io_types=True, node_block_list=fp32_nodes)
    tmp = final.with_suffix(".onnx.tmp")
    onnx.save(m16, str(tmp))
    os.replace(tmp, final)
    print(f"  {final} ({final.stat().st_size / 1e6:.1f} MB)", flush=True)

    print("[4/4] Validating ONNX FP16 on CPU (2 aspect ratios)...", flush=True)
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    ses = ort.InferenceSession(str(final), so, providers=["CPUExecutionProvider"])
    t0 = time.time()
    out = ses.run(outputs, {"image": x.numpy()})
    secs = time.time() - t0
    err_up = float(np.abs(out[0] - ref[0]).mean())
    err_lat = float(np.abs(out[1] - ref[1]).mean())
    # Also test portrait 416x320 to confirm dynamic axes
    x_v = np.random.default_rng(1).random((1, 3, 416, 320), dtype=np.float32)
    out_v = ses.run(outputs, {"image": x_v})
    assert out_v[0].shape == (1, 2, 416, 320)
    f_ref, _, _ = focal.solve_focal_lm(ref[0][0], np.squeeze(ref[1]), np.squeeze(ref[2]), np.squeeze(ref[3]))
    f_onnx, _, _ = focal.solve_focal_lm(out[0][0], np.squeeze(out[1]), np.squeeze(out[2]), np.squeeze(out[3]))
    err_f = abs(f_onnx - f_ref) / max(f_ref, 1e-6)
    print(f"  err_up={err_up:.4f}, err_lat={err_lat:.4f} rad, err_focal={err_f:.3%}, CPU={secs:.2f}s", flush=True)
    assert err_up < 0.02 and err_lat < 0.02 and err_f < 0.03

    info = {
        "model": "GeoCalib pinhole", "license": "Apache-2.0 / CC-BY-4.0",
        "weights": ckpt_path.name, "weights_sha256": sha256(ckpt_path),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "validation": {"err_up": err_up, "err_lat": err_lat, "err_focal": err_f, "cpu_seconds": round(secs, 2)},
    }
    final.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.rmtree(intermediate.parent, ignore_errors=True)
    print(f"  GeoCalib ready: {final} ({final.stat().st_size / 1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ConversionError as exc:
        print(f"\nERROR: {exc}", flush=True)
        sys.exit(1)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
