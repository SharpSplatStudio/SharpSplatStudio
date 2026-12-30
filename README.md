<p align="center">
  <img src="app/icon.png" width="96" height="96" alt="SharpSplatStudio icon">
</p>

<h1 align="center">SharpSplatStudio</h1>

<p align="center">
  Turn any photo or 360° panorama into an interactive 3D scene locally on Windows — free, fast, and 100% private.
</p>

<p align="center">
  <a href="https://github.com/SharpSplatStudio/SharpSplatStudio/releases/latest"><b>Download for Windows (.exe)</b></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/SharpSplatStudio/onnx-fp16">Pre-converted Models</a>
  &nbsp;·&nbsp;
  <a href="#controls--shortcuts">Controls</a>
  &nbsp;·&nbsp;
  <a href="#technical-details">Technical Details</a>
</p>

<p align="center">
  <img src="docs/ui-photos.jpg" width="100%" alt="SharpSplatStudio 3D Viewer">
</p>

## See It in Action

Real video exports generated directly inside SharpSplatStudio from a single 2D photo:

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/demo-walkthrough-3d.gif" alt="Walking through a single-photo 3D scene (A-to-B export)"><br>
      <sub><b>Walk through a photo</b> — custom A-to-B camera path</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/demo-photo-3d.gif" alt="Single-photo 3D parallax sway export"><br>
      <sub><b>3D parallax</b> — automatic sway export</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>More screenshots &amp; 360° demo (360° Mode, Depth Map &amp; Orbit export)</b></summary>
<p align="center">
  <img src="docs/ui-360.jpg" width="49%" alt="360° Mode UI">
  <img src="docs/ui-da360-map.jpg" width="49%" alt="DA360 Depth Map">
</p>
<p align="center">
  <img src="docs/demo-360-3d.gif" width="65%" alt="360 panorama 3D orbit export"><br>
  <sub><b>360° Panorama → 3D</b> (CC0 panorama by Poly Haven)</sub>
</p>
</details>

## What You Can Do

- **Photos to 3D in seconds**: drop any regular photo (JPEG, PNG, HEIC, WebP, AVIF, JPEG XL, or camera RAW) and explore it in interactive 3D.
- **Multi-photo panorama stitching**: combine 2–8 overlapping photos taken by rotating from the same spot into one wider 3D scene (with automatic overlap and parallax validation).
- **Dedicated 360° mode**: flip the `Photos | 360°` switch to turn 360° panoramas into walkable 3D scenes with Street View–style mouse controls.
- **Export and share anywhere**:
  - **MP4 videos** with preset motions (Orbit, Pan, Circle, Sway) or custom **A-to-B** camera paths.
  - **4K snapshots** and **3D side-by-side stereo photos** for VR headsets or 3D TVs.
  - **Standalone `.html` viewer**: a single offline file anyone can open with a double-click, no app needed.
  - **3D Gaussian Splat files**: `.spz`, `.ply` (plus `.spx` / `.sog` with optional `gsbox.exe`).
- **Works on your PC**: automatically picks the fastest option — NVIDIA RTX, any DirectX GPU (AMD / Intel / NVIDIA), or CPU.
- **100% private & offline**: once the AI models are downloaded during setup, your photos never leave your computer.
- **English & Spanish UI**: auto-detects your language with a one-click `EN / ES` switch.

## Install on Windows

1. Download **`SharpSplatStudio-Setup-1.0.0.exe`** from the [**Latest Release**](https://github.com/SharpSplatStudio/SharpSplatStudio/releases/latest).
2. Run the installer — no administrator privileges required. It sets up everything automatically, detects your GPU, downloads the AI models (~1.5 GB, once), and adds Desktop, Start Menu, and *Send To* shortcuts.
3. Open **SharpSplatStudio** and drop a photo!

> Missing models can also be downloaded anytime inside the app via **Compute engine → Download models**.

## Controls & Shortcuts

You can open this cheatsheet anytime inside the app via the **keyboard button** in the bottom bar (and click **`ⓘ`** in the top-right corner to inspect photo EXIF, 3D stats, and offline GPS location).

| Mode | Input | Action |
|---|---|---|
| **Normal photos** | Left drag | Orbit around scene |
| | Right drag *(Free ON)* | Pan camera |
| | Middle drag *(Free ON)* | Orbit around 3D point under cursor |
| | Mouse wheel | Zoom |
| | Double-click Depth slider | Reset depth scale |
| **360° panoramas** | Left drag | Street View look-around |
| | Mouse wheel | Zoom (field of view) |
| **Keyboard** *(Free ON)* | `W A S D` or `↑ ↓ ← →` | Move around the scene |
| | `Space` / `Alt` | Move up / down |
| | `Shift` | Move 3× faster |
| | `Q` / `E` | Roll horizon |
| **General** | `Ctrl + W` | Delete selected scene(s) |
| | `Esc` | Close active panel / dialog |

> Turn **Free** **OFF** in the bottom dock to lock all movement keys and keep the camera close to the original viewpoint.

---

## Technical Details

### Architecture & AI Pipeline
- **Zero-PyTorch runtime**: runs lightweight Python 3.13 + **ONNX Runtime** (NVIDIA TensorRT RTX EP, DirectML EP, or CPU) inside a dedicated worker subprocess with automatic fallback and GPU duty-cycle throttling.
- **Single-photo 3D (`sharp_fp16.onnx`)**: Apple's **SHARP** converted to ONNX FP16 (with `gaussian_composer`, `init_model`, and I/O kept in FP32 to preserve opacity/scale precision) and pure-NumPy pre/post-processing.
- **360° pipeline (`da360_fp16.onnx`)**: projects equirectangular panoramas (with or without `GPano` XMP) into 4 / 6 / 8 horizontal faces plus optional zenith/nadir or symmetric pole cutoff, aligns per-face depth via **DA360** (spatial scale grid + detail blending) or multi-layer overlap alignment, and caches faces in RAM for fast re-alignment.
- **EXIF-less focal length estimation (`geocalib_fp16.onnx`)**: **GeoCalib** perspective-fields ONNX FP16 + pure-NumPy Levenberg-Marquardt solver running on CPU (0 VRAM).
- **Quality filters**: depth-discontinuity flying-pixel & ray-aligned needle cleanup on SHARP's native `2 × 768 × 768` depth grid, in-memory tonal enhancement, and pure-NumPy Richardson-Lucy motion deblur.
- **Frontend**: local FastAPI + `pywebview` shell rendering with **Three.js** and **SparkJS** (depth stretching, portrait depth-of-field blur, live ETA countdown, and `ffmpeg` video encoding).

### Run from Source

```powershell
git clone https://github.com/SharpSplatStudio/SharpSplatStudio.git
cd SharpSplatStudio
```

Run **`Install SharpSplatStudio.bat`** (one-time setup: installs `uv`, Python 3.13 `.venv`, GPU backend, shortcuts, and offers to download the pre-converted ONNX FP16 models from [SharpSplatStudio/onnx-fp16](https://huggingface.co/SharpSplatStudio/onnx-fp16)).

<details>
<summary><b>CLI model download, local PyTorch → ONNX conversion, tests &amp; installer build</b></summary>

#### Download pre-converted models via CLI
```powershell
.venv\Scripts\python.exe app\engine.py --download-models
```

#### Convert upstream PyTorch weights locally (optional)
Run **`Convert Models.bat`** for Apple SHARP, or use `tools/convert_da360.py` and `tools/convert_geocalib.py` for DA360 and GeoCalib.

#### Run tests & validation
```powershell
# Unit & integration tests (offline, mock engine, no GPU required)
.venv\Scripts\python.exe tools\test_app.py
.venv\Scripts\python.exe tools\test_raw.py

# Validate ONNX FP16 accuracy & speed against PyTorch FP32 references
.venv\Scripts\python.exe tools\validate.py
```

#### Build the Windows `.exe` installer
Install [Inno Setup 6](https://jrsoftware.org/isinfo.php) and compile:
```powershell
ISCC.exe installer\SharpSplatStudio.iss
```

</details>

## License & Third-Party Models

- **SharpSplatStudio source code**: licensed under the [MIT License](LICENSE).
- **Pre-converted ONNX models** hosted at [SharpSplatStudio/onnx-fp16](https://huggingface.co/SharpSplatStudio/onnx-fp16) remain governed by their upstream licenses:
  - **SHARP** ([apple/ml-sharp](https://github.com/apple/ml-sharp)): Apple Machine Learning Research Model License Agreement (**non-commercial scientific research and academic development only**). Not affiliated with or endorsed by Apple Inc.
  - **DA360** ([Insta360-Research-Team/DA360](https://github.com/Insta360-Research-Team/DA360)): MIT License (DINOv2 backbone: Apache-2.0).
  - **GeoCalib** ([cvg/GeoCalib](https://github.com/cvg/GeoCalib)): Apache-2.0 (weights: CC-BY-4.0).
- **360° workflow inspiration**: [Enndee/SHARP_360_to_Splat](https://github.com/Enndee/SHARP_360_to_Splat).
- **Viewer libraries**: [Three.js](https://threejs.org/) (MIT) and [SparkJS](https://github.com/sparkjsdev/spark) (MIT).

## Acknowledgments

SharpSplatStudio's codebase and ONNX conversion tools were made with Claude Opus 5.5, 5.6, and Gemini Neon.
