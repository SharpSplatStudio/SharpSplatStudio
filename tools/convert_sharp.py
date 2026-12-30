"""Convert Apple's SHARP PyTorch model to ONNX FP16 for SharpSplatStudio.

Runs once from "Convert Models.bat" in a temporary environment with PyTorch CPU and ml-sharp.
Outputs in the models folder:
  sharp_fp16.onnx         model used by the app
  sharp_fp16.json         metadata (inputs, outputs, version, hash, options)
  reference/<photo>.npz   PyTorch FP32 reference outputs for validation

Usage: python tools/convert_sharp.py [--models DIR] [--samples PHOTO_OR_DIR ...]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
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
import engine  # noqa: E402  (NumPy pre/post-processing: identical to the app)

PT_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"
PT_NAME = "sharp_2572gikvuh.pt"
INPUT_NAMES = ["image", "disparity_factor"]
OUTPUT_NAMES = ["mean_vectors", "singular_values", "quaternions", "colors", "opacities"]
PROTOBUF_LIMIT = 2 * 1024**3
# Acceptance thresholds
MAX_POS_ERR = 0.01
MAX_COLOR_ERR = 0.01
FP32_MODULES = ["gaussian_composer", "init_model"]
REF_STRIDE = 8  # store 1 of every 8 Gaussians (~16 MB per photo instead of 130 MB)


class ConversionError(Exception):
    """User-facing conversion failure."""


def step(n: int, text: str) -> None:
    print(f"\n[{n}/9] {text}", flush=True)


# -- 1. Weights ------------------------------------------------------------------

def find_weights(models: Path) -> Path:
    candidates = [
        models / PT_NAME,
        Path(os.environ.get("USERPROFILE", Path.home())) / ".cache" / "torch" / "hub" / "checkpoints" / PT_NAME,
    ]
    for c in candidates:
        if c.exists():
            print(f"  Using {c}")
            return c
    dst = models / PT_NAME
    print(f"  Downloading {PT_URL}")
    tmp = dst.with_suffix(".part")
    req = urllib.request.Request(PT_URL, headers={"User-Agent": "SharpSplatStudio"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(4 * 1024 * 1024):
            f.write(chunk)
            done += len(chunk)
            if total:
                filled = int(40 * done / total)
                print(f"\r  [{'#' * filled}{'.' * (40 - filled)}] {done / total:6.1%} of {total / 1e9:.2f} GB",
                      end="", flush=True)
    print()
    if total and tmp.stat().st_size != total:
        tmp.unlink(missing_ok=True)
        raise ConversionError("Model download was interrupted. Re-run the conversion.")
    os.replace(tmp, dst)
    return dst


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


# -- 2 & 3. Predictor and wrapper ------------------------------------------------

def create_wrapper(pt_path: Path):
    import torch
    from torch import nn

    from sharp.models import PredictorParams, create_predictor

    class Wrapper(nn.Module):
        """Returns flat NDC tensors prior to unproject_gaussians."""

        def __init__(self, predictor: nn.Module) -> None:
            super().__init__()
            self.predictor = predictor

        def forward(self, image, disparity_factor):
            g = self.predictor(image, disparity_factor)
            return g.mean_vectors, g.singular_values, g.quaternions, g.colors, g.opacities

    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(torch.load(pt_path, weights_only=True, map_location="cpu"))
    return Wrapper(predictor.eval()).eval()


# -- 4. ONNX export --------------------------------------------------------------

def export_onnx(wrapper, dst: Path, opset: int) -> str:
    import torch

    example = (torch.rand(1, 3, engine.INTERNAL_SIZE, engine.INTERNAL_SIZE), torch.tensor([0.8]))
    errors = []
    try:
        print("  Trying dynamo exporter...", flush=True)
        prog = torch.onnx.export(wrapper, example, dynamo=True, input_names=INPUT_NAMES,
                                 output_names=OUTPUT_NAMES, opset_version=opset)
        prog.optimize()
        prog.save(str(dst), external_data=True)
        return "dynamo"
    except Exception as exc:  # noqa: BLE001
        errors.append(f"dynamo: {exc.__class__.__name__}: {exc}")
        print("  dynamo failed; falling back to legacy exporter...", flush=True)
    try:
        torch.onnx.export(wrapper, example, str(dst), dynamo=False, input_names=INPUT_NAMES,
                          output_names=OUTPUT_NAMES, opset_version=opset, external_data=True)
        return "legacy"
    except Exception as exc:  # noqa: BLE001
        errors.append(f"legacy: {exc.__class__.__name__}: {exc}")
    raise ConversionError("Failed to export model to ONNX:\n  " + "\n  ".join(e[:2000] for e in errors))


# -- 5. FP16 conversion ----------------------------------------------------------

def select_fp32_nodes(model, modules: list[str]) -> list[str]:
    """Nodes belonging to the listed modules plus top-level predictor ops (final activations, depth).

    In FP16 opacity saturates to 1.0 (infinite logit in .ply) and scales lose precision;
    these elementwise ops are cheap compared to the ViT backbone, so we keep them in FP32.
    """
    import ast

    names = []
    for n in model.graph.node:
        props = {p.key: p.value for p in n.metadata_props}
        scopes = ast.literal_eval(props.get("pkg.torch.onnx.name_scopes", "[]"))  # dynamo only
        text = n.name + " " + " ".join(scopes)
        top_level = len(scopes) == 3  # ['', 'predictor', 'div_3']: direct predictor op
        if top_level or any(m in text for m in modules):
            names.append(n.name)
    return names


def remove_redundant_casts(model, fp32_values: set[str]) -> int:
    """Remove Cast(FP32->FP16) -> Cast(FP16->FP32) pairs inserted by onnxconverter_common between
    FP32 nodes so the FP32 region does not round-trip through FP16 at every op."""
    from onnx import TensorProto

    g = model.graph
    producer = {o: n for n in g.node for o in n.output}

    def cast_target(n) -> int:
        return next(a.i for a in n.attribute if a.name == "to")

    removed = 0
    for n in g.node:
        if n.op_type != "Cast" or cast_target(n) != TensorProto.FLOAT:
            continue
        p = producer.get(n.input[0])
        if (p is not None and p.op_type == "Cast" and cast_target(p) == TensorProto.FLOAT16
                and p.input[0] in fp32_values):
            n.input[0] = p.input[0]  # leaves a no-op FP32->FP32 Cast removed by ONNX Runtime
            removed += 1
    # If an output producer is FP32, onnxconverter_common ignores keep_io_types and casts to FP16.
    for o in g.output:
        p = producer.get(o.name)
        if p is not None and p.op_type == "Cast" and p.input[0] in fp32_values:
            next(a for a in p.attribute if a.name == "to").i = TensorProto.FLOAT
            o.type.tensor_type.elem_type = TensorProto.FLOAT
            removed += 1
    used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
    dead = [n for n in g.node if n.op_type == "Cast" and not any(o in used for o in n.output)]
    for n in dead:
        g.node.remove(n)
    return removed


def convert_to_fp16(src: Path, dst: Path, fp32_ops: list[str], fp32_modules: list[str]) -> int:
    import warnings

    import onnx
    from onnxconverter_common import float16

    model = onnx.load(str(src))
    blocked_ops = sorted(set(float16.DEFAULT_OP_BLOCK_LIST) | set(fp32_ops))
    nodes = select_fp32_nodes(model, fp32_modules)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # suppress per-weight truncation warnings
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


# -- 7. PyTorch FP32 references --------------------------------------------------

def pick_samples(paths: list[str]) -> list[Path]:
    if not paths:
        paths = [str(BASE / "tools" / "samples")]
    photos: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            photos += sorted(f for f in p.iterdir() if f.suffix.lower() in engine.EXTENSIONS)
        elif p.exists():
            photos.append(p)
    if not photos:  # fallback: 3 most recent photos from the library
        lib_dir = Path(os.environ.get("SHARP_SPLAT_STUDIO_LIBRARY") or BASE / "library")
        if lib_dir.is_dir():
            originals = [*lib_dir.glob("*/original.*"), *lib_dir.glob("*/*/original.*")]
            photos += sorted((f for f in originals if f.suffix.lower() in engine.EXTENSIONS),
                             key=lambda f: f.parent.name, reverse=True)
    if not photos:
        raise ConversionError("No validation photos found: put up to 3 in tools\\samples or pass --samples PHOTO.")
    return photos[:3]


def prepare_photo(path: Path):
    image = np.asarray(engine.open_rgb(path))
    height, width = image.shape[:2]
    f35, _ = engine.read_exif_focal(path)
    f_px = engine.convert_focallength(width, height, f35 or 30.0)
    return image, f_px, width, height


def build_torch_reference(wrapper, path: Path, dst: Path) -> float:
    """Save PyTorch FP32 NDC and metric outputs; return max NumPy resize error."""
    import torch
    import torch.nn.functional as F

    from sharp.utils.gaussians import Gaussians3D, unproject_gaussians

    image, f_px, width, height = prepare_photo(path)
    img = torch.from_numpy(image.copy()).float().permute(2, 0, 1) / 255.0
    x = F.interpolate(img[None], size=(engine.INTERNAL_SIZE, engine.INTERNAL_SIZE),
                      mode="bilinear", align_corners=True)
    resize_err = float(np.abs(x.numpy() - engine.resize_input(image)).max())
    with torch.no_grad():
        ndc = wrapper(x, torch.tensor([f_px / width]).float())
        K = torch.tensor([[f_px, 0, width / 2, 0], [0, f_px, height / 2, 0],
                          [0, 0, 1, 0], [0, 0, 0, 1]]).float()
        K[0] *= engine.INTERNAL_SIZE / width
        K[1] *= engine.INTERNAL_SIZE / height
        met = unproject_gaussians(Gaussians3D(*ndc), torch.eye(4), K,
                                  (engine.INTERNAL_SIZE, engine.INTERNAL_SIZE))
    copy_path = dst.with_suffix(path.suffix.lower())
    shutil.copyfile(path, copy_path)
    np.savez(dst, image=copy_path.name, f_px=f_px, width=width, height=height, stride=REF_STRIDE,
             **{f"ndc_{k}": v.numpy()[:, ::REF_STRIDE] for k, v in zip(OUTPUT_NAMES, ndc)},
             **{f"met_{k}": v.numpy()[0, ::REF_STRIDE] for k, v in zip(OUTPUT_NAMES, met)})
    return resize_err


# -- 8. Validation ---------------------------------------------------------------

def _covariances(sv: np.ndarray, q: np.ndarray) -> np.ndarray:
    R = engine._rot_from_quat(q.astype(np.float64))
    A = R * sv[:, None, :].astype(np.float64)
    return A @ A.transpose(0, 2, 1)


def compare_outputs(met: dict[str, np.ndarray], ref: dict[str, np.ndarray]) -> dict[str, float]:
    """Error metrics against reference (covariances avoid q / -q sign ambiguity)."""
    p, p_ref = met["mean_vectors"], ref["mean_vectors"]
    rel_pos = np.linalg.norm(p - p_ref, axis=1) / np.maximum(np.linalg.norm(p_ref, axis=1), 1e-9)
    cov_stride = max(1, len(p) // 100_000)
    c = _covariances(met["singular_values"][::cov_stride], met["quaternions"][::cov_stride])
    c_ref = _covariances(ref["singular_values"][::cov_stride], ref["quaternions"][::cov_stride])
    rel_cov = np.linalg.norm(c - c_ref, axis=(1, 2)) / np.maximum(np.linalg.norm(c_ref, axis=(1, 2)), 1e-30)
    return {
        "pos_rel_median": float(np.median(rel_pos)),
        "color_abs_mean": float(np.abs(met["colors"] - ref["colors"]).mean()),
        "opacity_abs_mean": float(np.abs(met["opacities"] - ref["opacities"]).mean()),
        "cov_rel_median": float(np.median(rel_cov)),
        "non_finite": int(sum((~np.isfinite(v)).sum() for v in met.values())),
    }


def subsample_ndc(ndc: dict[str, np.ndarray], stride: int) -> dict[str, np.ndarray]:
    """Subsample NDC tensors [1, N, ...] to match reference stride."""
    return {k: v[:, ::stride] for k, v in ndc.items()}


def load_reference(path: Path):
    d = np.load(path)
    ndc = {k: d[f"ndc_{k}"] for k in OUTPUT_NAMES}
    met = {k: d[f"met_{k}"] for k in OUTPUT_NAMES}
    return d, ndc, met


def _ref_field(d, en_key: str, legacy_key: str):
    return d[en_key] if en_key in d else d[legacy_key]


def validate_onnx(onnx_path: Path, refs: list[Path]) -> tuple[bool, list[dict]]:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    results, ok = [], True
    for r in refs:
        d, ndc_ref, met_ref = load_reference(r)
        f_px = float(d["f_px"])
        width = int(_ref_field(d, "width", "ancho"))
        height = int(_ref_field(d, "height", "alto"))
        stride = int(_ref_field(d, "stride", "paso"))
        img_name = str(_ref_field(d, "image", "imagen"))
        post = compare_outputs(engine.unproject_gaussians(ndc_ref, f_px, width, height), met_ref)
        img_path = r.parent / img_name if not Path(img_name).is_absolute() else Path(img_name)
        image, *_ = prepare_photo(img_path)
        t0 = time.time()
        out = session.run(OUTPUT_NAMES, {"image": engine.resize_input(image),
                                         "disparity_factor": np.array([f_px / width], np.float32)})
        secs = time.time() - t0
        met = engine.unproject_gaussians(subsample_ndc(dict(zip(OUTPUT_NAMES, out)), stride), f_px, width, height)
        e = compare_outputs(met, met_ref)
        e.update(photo=r.stem, cpu_seconds=round(secs, 1), post_pos=post["pos_rel_median"],
                 post_cov=post["cov_rel_median"])
        e["passed"] = (e["pos_rel_median"] < MAX_POS_ERR and e["color_abs_mean"] < MAX_COLOR_ERR
                       and e["non_finite"] == 0 and post["pos_rel_median"] < 1e-5 and post["cov_rel_median"] < 1e-4)
        ok &= e["passed"]
        results.append(e)
        print(f"  {r.stem}: pos {e['pos_rel_median']:.3%}, color {e['color_abs_mean']:.4f}, "
              f"cov {e['cov_rel_median']:.3%}, non-finite {e['non_finite']} "
              f"-> {'OK' if e['passed'] else 'FAIL'}", flush=True)
    return ok, results


# -- Main ------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, default=engine.models_dir(BASE))
    ap.add_argument("--samples", nargs="*", default=[], help="validation photos or folders (max 3)")
    ap.add_argument("--opset", type=int, default=20)
    ap.add_argument("--fp32-ops", nargs="*", default=[], help="extra ONNX op types kept in FP32")
    ap.add_argument("--fp32-modules", nargs="*", default=FP32_MODULES,
                    help="SHARP modules kept in FP32 (default: %(default)s)")
    ap.add_argument("--reuse-intermediate", action="store_true", help="skip re-exporting FP32 ONNX")
    a = ap.parse_args()

    models: Path = a.models
    models.mkdir(parents=True, exist_ok=True)
    intermediate = models / "_intermediate" / "sharp_fp32.onnx"
    final = models / engine.SHARP_ONNX_NAME
    ref_dir = models / "reference"
    print(f"Models directory: {models}")

    step(1, "Apple SHARP weights")
    pt_path = find_weights(models)
    pt_hash = sha256(pt_path)

    step(2, "Loading predictor with PyTorch (CPU)")
    wrapper = create_wrapper(pt_path)

    step(3, "Wrapper ready: image [1,3,1536,1536] and disparity_factor [1] -> 5 NDC outputs")
    step(4, "Exporting to ONNX FP32 (takes a few minutes and significant RAM)")
    if a.reuse_intermediate and intermediate.exists():
        exporter = "reused"
        print(f"  Reusing {intermediate}")
    else:
        intermediate.parent.mkdir(exist_ok=True)
        exporter = export_onnx(wrapper, intermediate, a.opset)
    print(f"  Exported ({exporter})")

    step(5, "Converting to FP16 (inputs and outputs kept in FP32)")
    n_fp32 = convert_to_fp16(intermediate, final, a.fp32_ops, a.fp32_modules)
    shutil.rmtree(models / "trt_cache", ignore_errors=True)
    size = sum(p.stat().st_size for p in models.glob(engine.SHARP_ONNX_NAME + "*"))
    print(f"  {final} ({size / 1e9:.2f} GB; {n_fp32} FP32 nodes: {', '.join(a.fp32_modules)} + predictor)")

    step(6, "Building model metadata")
    import onnx
    import torch

    m = onnx.load(str(final), load_external_data=False)

    def tensor_info(v):
        return {"name": v.name, "shape": [d.dim_value for d in v.type.tensor_type.shape.dim]}

    info = {
        "inputs": [tensor_info(v) for v in m.graph.input],
        "outputs": [tensor_info(v) for v in m.graph.output],
        "ml_sharp": "apple/ml-sharp aed6527",
        "weights": PT_NAME, "weights_sha256": pt_hash,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "options": {"exporter": exporter, "opset": a.opset, "torch": torch.__version__,
                    "fp16": True, "keep_io_types": True, "extra_fp32_ops": a.fp32_ops,
                    "fp32_modules": a.fp32_modules, "fp32_nodes": n_fp32},
    }
    del m

    step(7, "Generating PyTorch FP32 references (~45 s per photo on CPU)")
    ref_dir.mkdir(exist_ok=True)
    refs = []
    for photo in pick_samples(a.samples):
        dst = ref_dir / f"{photo.parent.name}_{photo.stem}.npz"
        err = build_torch_reference(wrapper, photo, dst)
        print(f"  {photo} -> {dst.name} (NumPy vs PyTorch resize error: {err:.1e})", flush=True)
        if err > 1e-5:
            raise ConversionError(f"NumPy resize differs from PyTorch (error {err:.1e}).")
        refs.append(dst)
    del wrapper

    step(8, "Validating ONNX FP16 on ONNX Runtime (CPU) against references")
    ok, results = validate_onnx(final, refs)
    info["validation"] = {"passed": ok, "results": results,
                          "thresholds": {"pos_rel_median": MAX_POS_ERR, "color_abs_mean": MAX_COLOR_ERR}}
    final.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

    step(9, "Summary")
    print(f"  Model: {final} ({size / 1e9:.2f} GB)")
    for e in results:
        print(f"  {e['photo']}: pos {e['pos_rel_median']:.3%} (max {MAX_POS_ERR:.0%}), "
              f"color {e['color_abs_mean']:.4f} (max {MAX_COLOR_ERR})")
    if not ok:
        print("\n  VALIDATION FAILED. Intermediate kept for retry with --reuse-intermediate "
              "and --fp32-ops <ops>.")
        return 2
    shutil.rmtree(intermediate.parent, ignore_errors=True)
    print("\n  Validation passed. You can now launch SharpSplatStudio.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ConversionError as exc:
        print(f"\nERROR: {exc}", flush=True)
        sys.exit(1)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("\nUnexpected error during conversion (details above). Nothing was deleted.", flush=True)
        sys.exit(1)
