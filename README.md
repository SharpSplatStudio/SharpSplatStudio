<p align="center">
  <img src="app/icon.png" width="96" height="96" alt="SharpSplatStudio icon">
</p>

<h1 align="center">SharpSplatStudio</h1>

<p align="center">
  Turn regular photos and 360° equirectangular panoramas into interactive 3D Gaussian Splats locally on Windows — no PyTorch required.
</p>

<p align="center">
  <img src="docs/ui-photos.jpg" width="100%" alt="SharpSplatStudio Photos 3D Viewer">
</p>

## Live 3D Export Demos

Real video exports generated directly inside SharpSplatStudio (A-to-B camera walkthrough, single-photo sway parallax, and 360° panorama orbit):

<p align="center">
  <img src="docs/demo-walkthrough-3d.gif" width="72%" alt="Walking through a single-photo 3D Gaussian Splat (A-to-B export)"><br>
  <sub><b>Walking through a single photo</b> — A-to-B round-trip export (SHARP + GeoCalib, 8.2 s on RTX)</sub>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/demo-photo-3d.gif" alt="Single-photo 3D Gaussian Splat sway export"><br>
      <sub><b>Single photo → 3D</b> (Sway parallax export)</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/demo-360-3d.gif" alt="360 panorama 3D Gaussian Splat orbit export"><br>
      <sub><b>360° Panorama → 3D</b> (SHARP + DA360 depth alignment, CC0 panorama by Poly Haven)</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>More screenshots (360° Mode &amp; DA360 Depth Map)</b></summary>
<p align="center">
  <img src="docs/ui-360.jpg" width="49%" alt="360° Mode UI">
  <img src="docs/ui-da360-map.jpg" width="49%" alt="DA360 Depth Map">
</p>
</details>

---

## Features

- **Single-photo 2D → 3D Gaussian Splatting** powered by Apple's **SHARP** running in **ONNX Runtime** (NVIDIA TensorRT RTX, DirectML for any GPU, or CPU).
- **Dedicated 360° mode** (`Photos | 360°` switch): projects equirectangular panoramas (with or without `GPano` XMP metadata) into configurable perspective faces (4 / 6 / 8 sides, optional zenith/nadir poles, pole cutoff), aligns depth scales with **DA360** (spatial scale grid + detail blending) or multi-layer overlap alignment, and caches faces in RAM for fast re-alignment.
- **Automatic focal-length estimation (EXIF-less photos)** via **GeoCalib** (ONNX FP16 + pure-NumPy Levenberg-Marquardt solver on CPU, zero VRAM overhead).
- **Image & splat quality tools**: stretched-edge / flying-pixel cleanup on SHARP's native depth grid, in-memory tonal enhancement, and pure-NumPy Richardson-Lucy motion deblur.
- **Interactive 3D viewer & exports**: Three.js + SparkJS viewer, depth slider, shallow depth-of-field blur, stereo SBS snapshots (`.jpg`, `.png`, `.webp`, `.avif`, `.jxl`), MP4 camera-path video export (via `ffmpeg`), standalone single-file `.html` viewer export, and `.spz` / `.ply` (plus `.spx` / `.sog` if `gsbox.exe` is present).
- **Wide format support**: JPEG, PNG, WebP, HEIC/HEIF, AVIF, JPEG XL, JPEG 2000, TIFF, BMP, and camera RAW files (via `rawpy`).
- **Bilingual UI (English / Spanish)**: auto-detects OS language with an instant `ES / EN` switch in the sidebar.
- **Offline runtime**: once models are downloaded, the app runs 100% locally with zero network calls.

## Quick Start (Windows)

### Option 1: One-click Windows Installer (Recommended)
1. Download **`SharpSplatStudio-Setup-1.0.0.exe`** from the [Releases](https://github.com/SharpSplatStudio/SharpSplatStudio/releases) page.
2. Run the installer — it sets up the lightweight Python 3.13 environment (no PyTorch), auto-detects NVIDIA TensorRT RTX / DirectML / CPU, downloads the pre-converted **ONNX FP16 models** (~1.5 GB) from [SharpSplatStudio/onnx-fp16](https://huggingface.co/SharpSplatStudio/onnx-fp16), and creates Desktop, Start Menu, and *Send To* shortcuts.
3. Launch **SharpSplatStudio**.

### Option 2: From Source
1. Clone this repository and run **`Install SharpSplatStudio.bat`** (one-time setup).
2. Launch **SharpSplatStudio** from your Desktop or Start Menu.

> You can also download missing models later from inside the app (**Compute engine → Download models**) or via CLI:
> ```powershell
> .venv\Scripts\python.exe app\engine.py --download-models
> ```
> If you prefer converting the upstream PyTorch weights locally instead of downloading pre-converted ONNX files, run **`Convert Models.bat`** (and see `tools/convert_da360.py` / `tools/convert_geocalib.py`).

### Building the Installer Locally
Install [Inno Setup 6](https://jrsoftware.org/isinfo.php) and compile `installer/SharpSplatStudio.iss`:
```powershell
ISCC.exe installer\SharpSplatStudio.iss
```

## Controls & Keyboard Shortcuts

You can also view this cheatsheet anytime inside the app via the **`ⓘ`** button in the top-right corner.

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

> Turn **Free** **OFF** in the bottom dock to lock all movement keys and restrict camera travel.

## Development & Tests

```powershell
# Unit & integration tests (offline, mock engine, no GPU required)
.venv\Scripts\python.exe tools\test_app.py
.venv\Scripts\python.exe tools\test_raw.py

# Validate ONNX FP16 accuracy & speed against PyTorch FP32 references
.venv\Scripts\python.exe tools\validate.py
```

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
