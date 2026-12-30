"""Convert DA360 (Depth Anything in 360°, MIT) to ONNX FP16 for SharpSplatStudio.

Runs once in a temporary environment with PyTorch CPU.
Outputs in the models folder:
  da360_fp16.onnx   model used by the app for 360° depth alignment
  da360_fp16.json   metadata (input resolution, hash, validation)

Usage: python tools/convert_da360.py --da360-dir DIR [--checkpoint PATH] [--models DIR] [--sample PHOTO]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "app"))
import engine  # noqa: E402

ONNX_NAME = engine.DA360_ONNX_NAME
PT_NAME = "DA360_large.pth"
PT_URL = "https://drive.google.com/uc?id=1NYF4yJR83HEtxzOURLdmONeUe413auP6"
MAX_REL_ERR = 0.015  # 1.5% median relative error vs PyTorch FP32
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ConversionError(Exception):
    """User-facing conversion failure."""


def step(n: int, text: str) -> None:
    print(f"\n[{n}/7] {text}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def find_weights(models: Path, arg_path: Path | None) -> Path:
    if arg_path is not None:
        if not arg_path.exists():
            raise ConversionError(f"Checkpoint not found: {arg_path}")
        return arg_path
    dst = models / PT_NAME
    if dst.exists():
        print(f"  Using {dst}")
        return dst
    import gdown

    print(f"  Downloading {PT_NAME}...")
    tmp = dst.with_suffix(".part")
    out = gdown.download(PT_URL, str(tmp), quiet=False)
    if not out or not tmp.exists():
        tmp.unlink(missing_ok=True)
        raise ConversionError("Failed to download DA360_large.pth.")
    os.replace(tmp, dst)
    return dst


def _patch_for_onnx(model, h: int, w: int) -> None:
    """Replace ONNX/TensorRT/DirectML-unfriendly ops with exact mathematical equivalents."""
    import torch
    from networks.layers import ERPCircularConv2d

    # 1. ERPCircularConv2d: replace torch.roll + slice assignment with pure torch.cat (avoids ScatterND/Roll).
    def forward_onnx(self, x):
        if not any(p != 0 for p in self._original_padding):
            return self.conv(x)
        pad_h, pad_w = self._original_padding
        if pad_h > 0:
            shift = x.shape[-1] // 2
            top = x[:, :, :pad_h, :]
            top = torch.cat([top[:, :, :, -shift:], top[:, :, :, :-shift]], dim=-1)
            bot = x[:, :, -pad_h:, :]
            bot = torch.cat([bot[:, :, :, -shift:], bot[:, :, :, :-shift]], dim=-1)
            if pad_h > 1:
                top = torch.flip(top, dims=[-2])
                bot = torch.flip(bot, dims=[-2])
            x = torch.cat([top, x, bot], dim=-2)
        if pad_w > 0:
            x = torch.cat([x[:, :, :, -pad_w:], x, x[:, :, :, :pad_w]], dim=-1)
        return self.conv(x)

    for m in model.modules():
        if isinstance(m, ERPCircularConv2d):
            m.forward = forward_onnx.__get__(m, ERPCircularConv2d)

    # 2. Pre-bake pos_embed for fixed (h, w) to avoid dynamic bicubic Resize in DINOv2.
    vit = model.depth_anything.pretrained
    with torch.no_grad():
        n_patches = (h // vit.patch_size) * (w // vit.patch_size)
        dummy = torch.zeros(1, n_patches + 1, vit.embed_dim)
        baked = vit.interpolate_pos_encoding(dummy, h, w).detach()
    vit.register_buffer("_fixed_pos_embed", baked, persistent=False)
    vit.interpolate_pos_encoding = lambda x, _w, _h, v=vit: v._fixed_pos_embed.to(x.dtype)


def load_da360(da360_dir: Path, pt_path: Path):
    import torch

    if not da360_dir.exists():
        raise ConversionError(f"DA360 source directory not found: {da360_dir}")
    if str(da360_dir) not in sys.path:
        sys.path.insert(0, str(da360_dir))

    try:
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(pt_path, map_location="cpu")
    net_name = str(ckpt.get("net", "DA360"))
    encoder = str(ckpt.get("dinov2_encoder", "vitl"))
    h = int(ckpt.get("height", 518))
    w = int(ckpt.get("width", 1036))

    networks = importlib.import_module("networks")
    model = getattr(networks, net_name)(h, w, dinov2_encoder=encoder)
    sd = model.state_dict()
    model.load_state_dict({k: v for k, v in ckpt.items() if k in sd}, strict=False)
    model.eval()
    return model, h, w, encoder


def wrap_model(model):
    import torch
    from torch import nn

    class Wrapper(nn.Module):
        """Input image [1,3,H,W] in [0,1] -> pred_disp [1,1,H,W] (>0)."""

        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            self.model = m
            self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        def forward(self, image):
            x = (image - self.mean) / self.std
            out = self.model(x)["pred_disp"]
            return torch.clamp(out, min=1e-6)

    return Wrapper(model).eval()


def export_onnx(wrapper, h: int, w: int, dst: Path, opset: int) -> str:
    import torch

    example = (torch.rand(1, 3, h, w),)
    errors = []
    try:
        print("  Trying dynamo exporter...", flush=True)
        prog = torch.onnx.export(wrapper, example, dynamo=True, input_names=["image"],
                                 output_names=["pred_disp"], opset_version=opset)
        prog.optimize()
        prog.save(str(dst), external_data=True)
        return "dynamo"
    except Exception as exc:  # noqa: BLE001
        errors.append(f"dynamo: {exc.__class__.__name__}: {exc}")
        print(f"  dynamo failed ({exc.__class__.__name__}); falling back to legacy exporter...", flush=True)
    try:
        torch.onnx.export(wrapper, example, str(dst), dynamo=False, input_names=["image"],
                          output_names=["pred_disp"], opset_version=opset, external_data=True)
        return "legacy"
    except Exception as exc:  # noqa: BLE001
        errors.append(f"legacy: {exc.__class__.__name__}: {exc}")
    raise ConversionError("Failed to export DA360 to ONNX:\n  " + "\n  ".join(e[:2000] for e in errors))


def convert_to_fp16(src: Path, dst: Path) -> int:
    import ast
    import warnings

    import onnx
    from onnxconverter_common import float16

    sys.path.insert(0, str(BASE / "tools"))
    from convert_sharp import PROTOBUF_LIMIT, remove_redundant_casts

    model = onnx.load(str(src))
    fp32_modules = ("shift_mlp", "output_conv2")
    nodes = []
    for n in model.graph.node:
        props = {p.key: p.value for p in n.metadata_props}
        scopes = ast.literal_eval(props.get("pkg.torch.onnx.name_scopes", "[]"))
        text = n.name + " " + " ".join(scopes)
        if len(scopes) <= 3 or any(m in text for m in fp32_modules):
            nodes.append(n.name)
    blocked_ops = sorted(set(float16.DEFAULT_OP_BLOCK_LIST))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m16 = float16.convert_float_to_float16(model, keep_io_types=True, disable_shape_infer=True,
                                               op_block_list=blocked_ops, node_block_list=nodes)
    del model
    in_fp32 = set(nodes)
    fp32_values = {i.name for i in m16.graph.input} | {
        o for n in m16.graph.node if n.name in in_fp32 or n.op_type in blocked_ops for o in n.output}
    print(f"  Removed {remove_redundant_casts(m16, fp32_values)} redundant FP16 Cast pairs", flush=True)
    tmp = dst.with_name(dst.name + ".tmp")
    external = m16.ByteSize() > PROTOBUF_LIMIT
    onnx.save(m16, str(tmp), save_as_external_data=external, location=dst.name + ".data")
    os.replace(tmp, dst)
    return len(nodes)


def prepare_sample(path: Path | None, h: int, w: int) -> np.ndarray:
    if path is not None and path.exists():
        im = engine.open_rgb(path).resize((w, h))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])
    rng = np.random.default_rng(42)
    return rng.random((1, 3, h, w), dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--da360-dir", type=Path, required=True, help="path to DA360 source repo")
    ap.add_argument("--checkpoint", type=Path, default=None, help="path to DA360_large.pth")
    ap.add_argument("--models", type=Path, default=engine.models_dir(BASE))
    ap.add_argument("--sample", type=Path, default=None, help="sample panorama for validation")
    ap.add_argument("--opset", type=int, default=20)
    a = ap.parse_args()

    models: Path = a.models
    models.mkdir(parents=True, exist_ok=True)
    intermediate = models / "_intermediate_da360" / "da360_fp32.onnx"
    final = models / ONNX_NAME

    step(1, "DA360 weights")
    pt_path = find_weights(models, a.checkpoint)
    pt_hash = sha256(pt_path)

    step(2, "Loading DA360 in PyTorch (CPU) and computing FP32 reference")
    import torch

    model, h, w, encoder = load_da360(a.da360_dir, pt_path)
    print(f"  Encoder: {encoder}, resolution: {w}x{h}")
    x_np = prepare_sample(a.sample, h, w)
    wrapper = wrap_model(model)
    with torch.no_grad():
        ref_orig = wrapper(torch.from_numpy(x_np)).numpy()

    step(3, "Applying ONNX-friendly patches (torch.cat ERPCircularConv2d, static pos_embed)")
    _patch_for_onnx(model, h, w)
    with torch.no_grad():
        ref_patched = wrapper(torch.from_numpy(x_np)).numpy()
    patch_err = float(np.abs(ref_orig - ref_patched).max())
    print(f"  Max diff after patching: {patch_err:.2e}")
    if patch_err > 1e-4:
        raise ConversionError(f"ONNX patch altered DA360 output ({patch_err:.2e}).")

    step(4, "Exporting to ONNX FP32")
    intermediate.parent.mkdir(parents=True, exist_ok=True)
    exporter = export_onnx(wrapper, h, w, intermediate, a.opset)
    print(f"  Exported ({exporter})")
    del wrapper, model

    step(5, "Converting to FP16 (I/O and shift_mlp kept in FP32)")
    n_fp32 = convert_to_fp16(intermediate, final)
    shutil.rmtree(models / "trt_cache_da360", ignore_errors=True)
    size = sum(p.stat().st_size for p in models.glob(ONNX_NAME + "*"))
    print(f"  {final} ({size / 1e6:.1f} MB; {n_fp32} FP32 nodes)")

    step(6, "Validating ONNX FP16 on ONNX Runtime (CPU) vs PyTorch FP32")
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    ses = ort.InferenceSession(str(final), opts, providers=["CPUExecutionProvider"])
    t0 = time.time()
    out_onnx = ses.run(["pred_disp"], {"image": x_np})[0]
    secs = time.time() - t0
    rel = np.abs(out_onnx - ref_orig) / np.maximum(np.abs(ref_orig), 1e-6)
    err_med = float(np.median(rel))
    err_p95 = float(np.quantile(rel, 0.95))
    non_finite = int((~np.isfinite(out_onnx)).sum())
    passed = err_med < MAX_REL_ERR and non_finite == 0
    print(f"  Median rel error: {err_med:.3%} (p95: {err_p95:.3%}), non-finite: {non_finite}, "
          f"CPU: {secs:.1f} s -> {'OK' if passed else 'FAIL'}")

    step(7, "Writing metadata")
    info = {
        "model": "DA360",
        "encoder": encoder,
        "height": h,
        "width": w,
        "weights": pt_path.name,
        "weights_sha256": pt_hash,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "options": {"exporter": exporter, "opset": a.opset, "fp16": True, "fp32_nodes": n_fp32},
        "validation": {"passed": passed, "rel_err_median": err_med, "rel_err_p95": err_p95,
                       "non_finite": non_finite, "cpu_seconds": round(secs, 2)},
    }
    final.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    if not passed:
        return 2
    shutil.rmtree(intermediate.parent, ignore_errors=True)
    print(f"\n  DA360 ready: {final} ({size / 1e6:.1f} MB)")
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
