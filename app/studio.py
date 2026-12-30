"""SharpSplatStudio: local desktop app for turning photos and 360 panoramas into 3D Gaussian splats.

Opens a native pywebview window; falls back to Edge app mode or the default system browser.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import hashlib
import html
import io
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from contextlib import contextmanager, suppress
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

logging.basicConfig(
    filename=str(BASE_DIR / "app.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    encoding="utf-8",
)
LOG = logging.getLogger("sharp_splat_studio")

import uvicorn  # noqa: E402
from fastapi import FastAPI, File, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

from engine import EXTENSIONS, Engine, Library, export_splat, find_gsbox, read_photo_info, resolve_library_dir, stretch_splat  # noqa: E402

APP_NAME = "SharpSplatStudio"
DEFAULT_PORT = 47815  # fixed port so browser localStorage persists UI preferences
# Isolate WebView2/Edge completely to 127.0.0.1 so zero bytes leave the machine.
NO_NETWORK_FLAGS = [
    "--proxy-server=http://127.0.0.1:9",
    "--proxy-bypass-list=127.0.0.1",
    "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1",
    "--disable-background-networking",
    "--disable-component-update",
    "--disable-domain-reliability",
    "--disable-breakpad",
    "--no-pings",
]
HEARTBEAT_TIMEOUT = 150  # seconds; minimized windows throttle timers to ~1/min


def _already_running(library_dir: Path) -> bool:
    """Check single-instance Windows named mutex scoped to the library directory."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    k = ctypes.WinDLL("kernel32")
    k.CreateMutexW.restype = wintypes.HANDLE
    k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    key = hashlib.sha256(os.path.normcase(library_dir.resolve()).encode("utf-8")).hexdigest()[:32]
    return k.WaitForSingleObject(k.CreateMutexW(None, False, f"{APP_NAME}-{key}"), 5000) == 0x102


def _notify_already_running() -> None:
    text = f"{APP_NAME} ya está abierto.\n\nSi lo acabas de cerrar, espera unos segundos y vuelve a abrirlo."
    LOG.info("Another instance is already open for this library; exiting")
    if os.environ.get("SHARP_SPLAT_STUDIO_HEADLESS") == "1":
        print(text, flush=True)
        return
    import ctypes

    ctypes.windll.user32.MessageBoxW(None, text, APP_NAME, 0x40 | 0x10000)


_LIBRARY_PATH = resolve_library_dir(BASE_DIR)
if __name__ == "__main__" and _already_running(_LIBRARY_PATH):
    _notify_already_running()
    sys.exit(0)

lib = Library(_LIBRARY_PATH)
engine = Engine(BASE_DIR, lib)
atexit.register(engine.close)
# Re-enqueue scenes left queued or mid-processing on previous exit (FIFO order).
for _entry in reversed(lib.list_all()):
    if _entry.status in ("queued", "processing"):
        _entry.status = "queued"
        lib.save(_entry)
        engine.enqueue(_entry.id)

app = FastAPI()
last_heartbeat = time.time()
videos: dict[str, dict] = {}


@app.middleware("http")
async def _local_only(req: Request, call_next):
    """Block CSRF and DNS rebinding from external browser tabs."""
    host = req.headers.get("host", "")
    if host.split(":")[0].lower() not in ("127.0.0.1", "localhost"):
        return JSONResponse({"detail": "Acceso solo local"}, status_code=403)
    origin = req.headers.get("origin")
    if origin and origin != f"http://{host}":
        return JSONResponse({"detail": "Origen no permitido"}, status_code=403)
    resp = await call_next(req)
    # no-store prevents WebView2 from caching copies of deleted photos or splats.
    resp.headers["Cache-Control"] = "no-cache" if req.url.path.startswith("/web/") else "no-store"
    return resp


def _entry_or_404(scene_id: str):
    e = lib.get(scene_id)
    if e is None:
        raise HTTPException(404, "No existe")
    return e


def _reveal_in_explorer(path: Path) -> None:
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", str(path)])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent)])


@app.get("/")
def index():
    return FileResponse(APP_DIR / "web" / "index.html")


@app.get("/api/status")
def status():
    global last_heartbeat
    last_heartbeat = time.time()
    _cleanup_videos()
    return engine.summary()


@app.post("/api/bye")
def bye():
    global last_heartbeat
    last_heartbeat = time.time() - HEARTBEAT_TIMEOUT + 10
    return {"ok": True}


@app.get("/api/library")
def list_library():
    out = []
    for e in lib.list_all():
        d = dict(e.__dict__)
        d["has_prev"] = (lib.scene_dir(e.id) / "splat_prev.spz").exists()
        out.append(d)
    return out


@app.get("/api/info/{scene_id}")
def scene_info(scene_id: str):
    e = _entry_or_404(scene_id)
    folder = lib.scene_dir(scene_id)
    photo = read_photo_info(folder / e.file) if e.file and (folder / e.file).exists() else {}
    return {"entry": e.__dict__, "photo": photo}


@app.post("/api/open_map/{scene_id}")
def open_map(scene_id: str):
    e = _entry_or_404(scene_id)
    folder = lib.scene_dir(scene_id)
    gps = read_photo_info(folder / e.file).get("gps") if e.file and (folder / e.file).exists() else None
    if not gps:
        raise HTTPException(404, "La foto no tiene coordenadas GPS")
    lat, lon = gps["lat"], gps["lon"]
    webbrowser.open(f"https://www.openstreetmap.org/?mlat={lat:.6f}&mlon={lon:.6f}#map=15/{lat:.6f}/{lon:.6f}")
    return {"ok": True}


@app.post("/api/upload")
def upload(files: list[UploadFile] = File(...), folder: str = "", mode: str = "normal"):
    if folder:
        with _library_errors():
            lib._collection(folder)
    force_360 = mode == "360"
    created, rejected = [], []
    for f in files:
        name = Path(f.filename or "photo.jpg").name
        ext = Path(name).suffix.lower()
        if ext not in EXTENSIONS:
            rejected.append(name)
            continue
        try:
            e = lib.add(f.file, Path(name).stem, folder, ext=ext,
                        force_360=force_360, settings_360=engine.settings_360)
        except ValueError as exc:
            LOG.info("Rejected upload (%s): %s", name, exc)
            rejected.append(name)
            continue
        except Exception:  # noqa: BLE001
            LOG.exception("Failed to add uploaded photo")
            rejected.append(name)
            continue
        if e.status != "error":
            engine.enqueue(e.id)
        created.append(e.__dict__)
    return {"created": created, "rejected": rejected}


@app.post("/api/stitch")
def stitch_upload(files: list[UploadFile] = File(...), folder: str = "", name: str = ""):
    if folder:
        with _library_errors():
            lib._collection(folder)
    items = []
    for f in files:
        fname = Path(f.filename or "photo.jpg").name
        ext = Path(fname).suffix.lower()
        if ext not in EXTENSIONS:
            raise HTTPException(400, f"Formato no compatible: {fname}")
        items.append((f.file, Path(fname).stem, ext))
    with _library_errors():
        e = lib.add_stitch(items, name=name, folder=folder)
    engine.enqueue(e.id)
    return e.__dict__


@app.post("/api/settings360")
async def save_settings_360(req: Request):
    data = await req.json()
    if not isinstance(data, dict):
        raise HTTPException(400, "Ajustes no válidos")
    return engine.set_settings_360(data)


def _validate_library_target(raw_path: str) -> Path:
    raw = (raw_path or "").strip()
    if not raw:
        raise ValueError("Indica una ruta de carpeta válida")
    target = Path(raw).expanduser()
    if not target.is_absolute():
        raise ValueError("La ruta de la biblioteca debe ser absoluta")
    resolved = target.resolve()
    for forbidden in ("app", "models", ".venv", "tools", "installer"):
        sub = (BASE_DIR / forbidden).resolve()
        if resolved == sub or sub in resolved.parents:
            raise ValueError("No puedes usar una carpeta interna del programa como biblioteca")
    try:
        resolved.mkdir(parents=True, exist_ok=True)
        probe = resolved / f".write_test_{uuid.uuid4().hex[:8]}"
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
    except OSError as exc:
        raise ValueError(f"No se puede escribir en esa carpeta: {exc}") from exc
    return resolved


@app.get("/api/settings")
def get_settings():
    return {
        "library_dir": str(lib.root),
        "default_library_dir": str(BASE_DIR / "library"),
        "settings_photo": engine.settings_photo,
        "settings_360": engine.settings_360,
    }


@app.post("/api/settings")
async def save_settings(req: Request):
    global lib
    data = await req.json()
    if not isinstance(data, dict):
        raise HTTPException(400, "Ajustes no válidos")
    with _library_errors():
        if "settings_photo" in data:
            if not isinstance(data["settings_photo"], dict):
                raise ValueError("Ajustes no válidos")
            engine.set_settings_photo(data["settings_photo"])
        if "library_dir" in data:
            target = _validate_library_target(str(data["library_dir"]))
            if target.resolve() != lib.root.resolve():
                new_lib = Library(target)
                engine.switch_library(new_lib)
                lib = new_lib
                for entry in reversed(lib.list_all()):
                    if entry.status in ("queued", "processing"):
                        entry.status = "queued"
                        lib.save(entry)
                        engine.enqueue(entry.id)
    return get_settings()


@app.post("/api/pick_folder")
async def pick_folder():
    """Open native folder picker dialog via pywebview (returns empty path when headless)."""
    def _choose() -> str:
        try:
            import webview

            win = webview.windows[0] if webview.windows else None
        except Exception:
            win = None
        if win is None:
            return ""
        res = win.create_file_dialog(webview.FileDialog.FOLDER, directory=str(lib.root))
        if not res:
            return ""
        return str(res if isinstance(res, str) else res[0])

    return {"path": await asyncio.to_thread(_choose)}


@app.post("/api/reprocess360/{scene_id}")
async def reprocess_360(scene_id: str, req: Request):
    data = await req.json()
    if data is not None and not isinstance(data, dict):
        raise HTTPException(400, "Ajustes no válidos")
    with _library_errors():
        return engine.reprocess_360(scene_id, data).__dict__


@app.post("/api/reprocess/{scene_id}")
async def reprocess_photo(scene_id: str, req: Request):
    data = await req.json()
    if data is not None and not isinstance(data, dict):
        raise HTTPException(400, "Ajustes no válidos")
    with _library_errors():
        return engine.reprocess_photo(scene_id, data).__dict__


@app.post("/api/retry/{scene_id}")
def retry(scene_id: str):
    with lib._lock:
        e = _entry_or_404(scene_id)
        if e.status in ("queued", "processing"):
            return {"ok": True}
        e.status, e.error = "queued", ""
        lib.save(e)
        engine.enqueue(scene_id)
    return {"ok": True}


@app.post("/api/engine")
async def choose_engine(req: Request):
    try:
        engine.select_option(str((await req.json()).get("option", "auto")))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"ok": True}


@app.post("/api/benchmark")
async def benchmark_engine(req: Request):
    try:
        engine.benchmark([str(o) for o in (await req.json()).get("options", [])])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"ok": True}


@app.post("/api/download_models")
def download_models_endpoint():
    try:
        return {"downloading": engine.download_missing_models()}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.patch("/api/library/{scene_id}")
async def update_scene(scene_id: str, req: Request):
    data = await req.json()
    with lib._lock, _library_errors():
        _assert_not_processing(ids=[scene_id])
        if "depth" in data:
            return lib.set_depth(scene_id, data["depth"]).__dict__
        return lib.rename(scene_id, str(data.get("name", ""))).__dict__


@app.delete("/api/library/{scene_id}")
def delete_scene(scene_id: str):
    with lib._lock, _library_errors():
        _entry_or_404(scene_id)
        _assert_not_processing(ids=[scene_id])
        lib.delete(scene_id)
        engine.drop_cache(scene_id)
    return {"ok": True}


# -- Folders (collections) ---------------------------------------------------------

@contextmanager
def _library_errors():
    try:
        yield
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, exc.args[0]) from exc
    except FileExistsError as exc:
        raise HTTPException(409, str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(409, "Windows no deja tocarla: cierra el vídeo, el Explorador o lo que tenga abiertos sus archivos") from exc


def _assert_not_processing(folder: str | None = None, ids: list[str] | None = None) -> None:
    with lib._lock:
        active = set(engine.active)
    if not active:
        return
    if any(i in active for i in (ids or ())):
        raise HTTPException(409, "Hay una escena procesándose ahí; espera a que termine")
    if folder and any((e := lib.get(i)) and e.folder == folder for i in active):
        raise HTTPException(409, "Hay una escena procesándose ahí; espera a que termine")


@app.get("/api/folders")
def list_folders():
    return lib.folders()


@app.post("/api/folders")
async def create_folder(req: Request):
    with _library_errors():
        return {"name": lib.create_folder(str((await req.json()).get("name", "")))}


@app.patch("/api/folders/{name}")
async def rename_folder(name: str, req: Request):
    new_name = str((await req.json()).get("name", ""))
    with lib._lock, _library_errors():
        _assert_not_processing(folder=name)
        return {"name": lib.rename_folder(name, new_name)}


@app.delete("/api/folders/{name}")
def delete_folder(name: str):
    with lib._lock, _library_errors():
        lib.delete_folder(name)
    return {"ok": True}


@app.post("/api/move")
async def move_scenes(req: Request):
    data = await req.json()
    ids, folder = [str(i) for i in data.get("ids", [])], str(data.get("folder", ""))
    with lib._lock, _library_errors():
        _assert_not_processing(ids=ids)
        for sid in ids:
            lib.move(sid, folder)
    return {"ok": True}


def _splat_for_external(scene_id: str) -> Path:
    """Return the splat reflecting the current depth slider (writing a stretched copy if depth != 1)."""
    e = _entry_or_404(scene_id)
    folder = lib.scene_dir(scene_id)
    original = folder / e.splat
    if not original.exists():
        return folder
    copy_path = original.with_stem("splat_depth")
    if e.depth == 1:
        with suppress(OSError):
            copy_path.unlink(missing_ok=True)
        return original
    with _library_errors():
        stretch_splat(original, copy_path, e.depth)
    return copy_path


@app.post("/api/reveal/{scene_id}")
def reveal(scene_id: str):
    _reveal_in_explorer(_splat_for_external(scene_id))
    return {"ok": True}


@app.post("/api/supersplat/{scene_id}")
def open_supersplat(scene_id: str):
    _reveal_in_explorer(_splat_for_external(scene_id))
    webbrowser.open("https://superspl.at/editor")
    return {"ok": True}


# -- Standalone HTML, splat, and image export --------------------------------------

_EMBED_MODULES = {
    "three/core": "three/three.core.js",
    "three": "three/three.module.js",
    "three/addons/controls/OrbitControls.js": "three/addons/controls/OrbitControls.js",
    "three/addons/postprocessing/Pass.js": "three/addons/postprocessing/Pass.js",
    "@sparkjsdev/spark": "spark/spark.module.min.js",
    "backdrop": "../backdrop.js",
}


def _backdrop_png(scene_id: str) -> bytes:
    """Blurred 160px PNG of the photo used as an infinite backdrop behind splats."""
    with Image.open(lib.scene_dir(scene_id) / "thumb.jpg") as im:
        im = im.convert("RGB").resize((160, max(1, round(160 * im.height / im.width))))
    buf = io.BytesIO()
    im.filter(ImageFilter.GaussianBlur(5)).save(buf, "PNG")
    return buf.getvalue()


@app.get("/api/backdrop/{scene_id}")
def backdrop(scene_id: str):
    _entry_or_404(scene_id)
    try:
        return Response(_backdrop_png(scene_id), media_type="image/png")
    except OSError:
        raise HTTPException(404, "La escena no tiene miniatura")


def render_export_html(e, spz: bytes, with_backdrop: bool = False) -> str:
    blocks = []
    for name, rel_path in _EMBED_MODULES.items():
        src = (APP_DIR / "web" / "vendor" / rel_path).read_text(encoding="utf-8").replace("'./three.core.js'", "'three/core'")
        if re.search(r"</script|<!--", src, re.I):
            raise HTTPException(500, f"{rel_path} cannot be embedded in HTML")
        blocks.append(f'<script type="text/plain" data-module="{name}">{src}</script>')
    data = {k: getattr(e, k) for k in ("width", "height", "is_sphere", "depth")}
    data |= {k: getattr(e, k) * e.depth for k in ("focal_px", "depth_min", "depth_focus", "depth_max")}
    if with_backdrop and not e.is_sphere:
        with suppress(OSError):
            data["backdrop"] = "data:image/png;base64," + base64.b64encode(_backdrop_png(e.id)).decode("ascii")
    tpl = (APP_DIR / "web" / "export.html").read_text(encoding="utf-8")
    return (tpl.replace("{{TITLE}}", html.escape(e.name))
            .replace("{{DATA}}", json.dumps(data).replace("<", "\\u003c"))
            .replace("{{SPLAT}}", base64.b64encode(spz).decode("ascii"))
            .replace("{{MODULES}}", "\n".join(blocks)))


def _save_destination(e, suffix: str, file_types: str | tuple[str, ...]) -> tuple[Path | None, bool]:
    """Ask user for save path via pywebview dialog, or default to scene folder when headless."""
    safe_name = re.sub(r'[<>:"/\\|?*]', "_", e.name) + suffix
    try:
        import webview

        win = webview.windows[0] if webview.windows else None
    except Exception:
        win = None
    if win is None:
        return lib.scene_dir(e.id) / safe_name, False
    ft = (file_types,) if isinstance(file_types, str) else file_types
    res = win.create_file_dialog(webview.FileDialog.SAVE, save_filename=safe_name, file_types=ft)
    return (Path(res if isinstance(res, str) else res[0]) if res else None), True


_SPLAT_FORMATS = {
    "ply": "Nube de gaussianas PLY (*.ply)",
    "spx": "Splat comprimido SPX (*.spx)",
    "sog": "Splat comprimido SOG (*.sog)",
}


@app.post("/api/export_splat/{scene_id}")
async def export_splat_endpoint(scene_id: str, format: str = "ply"):  # noqa: A002
    fmt = format.lower().lstrip(".")
    if fmt not in _SPLAT_FORMATS:
        raise HTTPException(400, f"Formato no admitido: {format}")
    e = _entry_or_404(scene_id)
    gsbox = find_gsbox(BASE_DIR)
    if fmt in ("spx", "sog") and gsbox is None:
        raise HTTPException(400, f"Exportar a .{fmt} requiere gsbox.exe junto a la app")
    original = lib.scene_dir(e.id) / e.splat
    if not original.exists():
        raise HTTPException(404, "La escena aún no tiene splat")
    dst, chosen = await asyncio.to_thread(_save_destination, e, f".{fmt}", _SPLAT_FORMATS[fmt])
    if dst is None:
        return {"file": ""}
    if dst.suffix.lower() != f".{fmt}":
        dst = dst.with_name(dst.name + f".{fmt}")
    try:
        await asyncio.to_thread(
            export_splat, original, dst, fmt, e.focal_px, e.width, e.height,
            1.0 if e.is_sphere else e.depth, gsbox,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, str(exc)) from exc
    if not chosen:
        _reveal_in_explorer(dst)
    return {"file": str(dst)}


@app.post("/api/html/{scene_id}")
async def export_html_endpoint(scene_id: str, req: Request, backdrop: bool = False):
    e = _entry_or_404(scene_id)
    content = render_export_html(e, await req.body(), backdrop)
    dst, chosen = await asyncio.to_thread(_save_destination, e, ".html", "Página web (*.html)")
    if dst is None:
        return {"file": ""}
    dst.write_text(content, encoding="utf-8")
    if not chosen:
        _reveal_in_explorer(dst)
    return {"file": str(dst)}


_IMAGE_OUTPUTS = (
    (".jpg", "Imagen JPEG (*.jpg)", "JPEG", {"quality": 95}),
    (".png", "Imagen PNG (*.png)", "PNG", {}),
    (".webp", "Imagen WebP (*.webp)", "WEBP", {"quality": 95}),
    (".avif", "Imagen AVIF (*.avif)", "AVIF", {"quality": 90}),
    (".jxl", "Imagen JPEG XL (*.jxl)", "JXL", {"quality": 92}),
)


@app.post("/api/image/{scene_id}")
async def save_image(scene_id: str, req: Request, stereo: bool = False):
    """Save viewer PNG/JPEG snapshot in the user-chosen image format."""
    e = _entry_or_404(scene_id)
    raw = await req.body()
    is_jpeg = raw.startswith(b"\xff\xd8")
    is_png = raw.startswith(b"\x89PNG\r\n\x1a\n")
    if not (is_jpeg or is_png):
        raise HTTPException(400, "No es una imagen JPEG o PNG")
    registered = Image.registered_extensions()
    available = {ext: (fmt, opts) for ext, _, fmt, opts in _IMAGE_OUTPUTS if ext in registered}
    if ".jpg" in available:
        available[".jpeg"] = available[".jpg"]
    types = tuple(label for ext, label, _, _ in _IMAGE_OUTPUTS if ext in available)
    suffix = f" {time.strftime('%Y%m%d-%H%M%S')}{'_SBS_LR' if stereo else ''}.jpg"
    dst, chosen = await asyncio.to_thread(_save_destination, e, suffix, types)
    if dst is None:
        return {"file": ""}
    ext = dst.suffix.lower()
    if ext not in available:
        dst = dst.parent / (dst.name + ".jpg")
        ext = ".jpg"

    def _write() -> None:
        if (ext in (".jpg", ".jpeg") and is_jpeg) or (ext == ".png" and is_png):
            dst.write_bytes(raw)
        else:
            fmt, opts = available[ext]
            with Image.open(io.BytesIO(raw)) as im:
                im.convert("RGB").save(dst, format=fmt, **opts)

    await asyncio.to_thread(_write)
    if not chosen:
        _reveal_in_explorer(dst)
    return {"file": str(dst)}


@app.get("/library/{scene_id}/{filename}")
def library_file(scene_id: str, filename: str):
    if "/" in filename or "\\" in filename or filename.startswith("."):
        raise HTTPException(400)
    try:
        path = lib.scene_dir(scene_id) / filename
    except ValueError:
        raise HTTPException(400)
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path)


# -- Video encoding via ffmpeg -----------------------------------------------------

def _ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        raise HTTPException(500, "No se encontró ffmpeg")


def _close_video(v: dict, remove: bool = False) -> None:
    proc = v["proc"]
    if proc.poll() is None:
        proc.kill()
        proc.wait()
    with suppress(OSError):
        proc.stdin.close()
    if remove:
        with suppress(OSError):
            v["output"].unlink(missing_ok=True)


def _cleanup_videos(max_idle: float = 30.0) -> None:
    now = time.time()
    for sid, v in list(videos.items()):
        if now - v["last"] > max_idle:
            if videos.pop(sid, None):
                LOG.warning("Closing idle video session %s", sid)
                _close_video(v, remove=True)


atexit.register(lambda: [_close_video(v, remove=True) for v in list(videos.values())])


@app.post("/api/video/{scene_id}/start")
async def video_start(scene_id: str, req: Request):
    _cleanup_videos()
    e = _entry_or_404(scene_id)
    data = await req.json()
    fps = int(data.get("fps", 30))
    kind = re.sub(r"[^\w-]", "", str(data.get("name", "video"))) or "video"
    filename = f"video_{time.strftime('%Y%m%d-%H%M%S')}_{kind}.mp4"
    output = lib.scene_dir(e.id) / filename
    cmd = [_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "image2pipe", "-vcodec", "mjpeg",
           "-framerate", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    sid = uuid.uuid4().hex[:10]
    videos[sid] = {"id": scene_id, "proc": proc, "output": output, "name": filename, "n": 0, "last": time.time()}
    return {"session": sid}


def _write_frame(proc: subprocess.Popen, data: bytes) -> None:
    proc.stdin.write(data)


@app.post("/api/video/{sid}/frame")
async def video_frame(sid: str, req: Request):
    v = videos.get(sid)
    if not v:
        raise HTTPException(404)
    v["last"] = time.time()
    body = await req.body()
    try:
        await asyncio.to_thread(_write_frame, v["proc"], body)
    except (BrokenPipeError, OSError) as exc:
        videos.pop(sid, None)
        _close_video(v, remove=True)
        LOG.error("ffmpeg closed pipe at frame %d: %s", v["n"], exc)
        raise HTTPException(500, "ffmpeg falló al codificar el vídeo") from exc
    v["n"] += 1
    return {"n": v["n"]}


@app.post("/api/video/{sid}/finish")
def video_finish(sid: str):
    v = videos.pop(sid, None)
    if not v:
        raise HTTPException(404)
    proc = v["proc"]
    try:
        _, err = proc.communicate()
    except Exception:
        _close_video(v, remove=True)
        raise
    if proc.returncode != 0:
        v["output"].unlink(missing_ok=True)
        LOG.error("ffmpeg: %s", err.decode("utf-8", errors="replace"))
        raise HTTPException(500, "ffmpeg falló al crear el vídeo")
    e = lib.get(v["id"])
    if e:
        e.videos.append(v["name"])
        lib.save(e)
    _reveal_in_explorer(v["output"])
    return {"ok": True, "file": v["name"]}


@app.post("/api/video/{sid}/cancel")
def video_cancel(sid: str):
    v = videos.pop(sid, None)
    if v:
        _close_video(v, remove=True)
    return {"ok": True}


app.mount("/web", StaticFiles(directory=APP_DIR / "web"), name="web")


@app.exception_handler(Exception)
async def _unhandled_error(request: Request, exc: Exception):
    LOG.exception("Unhandled error in %s", request.url.path)
    return JSONResponse({"detail": str(exc)}, status_code=500)


# -- Startup -----------------------------------------------------------------------

def _find_port() -> int:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", DEFAULT_PORT))
        except OSError:
            s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_server(port: int) -> uvicorn.Server:
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", log_config=None)
    srv = uvicorn.Server(cfg)
    threading.Thread(target=srv.run, daemon=True, name="server").start()
    for _ in range(200):
        if srv.started:
            break
        time.sleep(0.05)
    return srv


def _open_pywebview(url: str) -> bool:
    if sys.platform == "win32":
        import ctypes

        # Separate taskbar identity from pythonw.exe so Windows uses our window icon.
        with suppress(Exception):
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(f"{APP_NAME}.App")
    try:
        import webview
        from webview.guilib import initialize

        if initialize().renderer == "mshtml":
            LOG.warning("WebView2 unavailable; falling back to Edge")
            return False
    except Exception:
        LOG.warning("pywebview unavailable")
        return False
    key = "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"
    os.environ[key] = f"{os.environ.get(key, '')} {subprocess.list2cmdline(NO_NETWORK_FLAGS)}".strip()
    icon = APP_DIR / "icon.ico"
    try:
        webview.create_window(APP_NAME, url, width=1400, height=880, min_size=(900, 600),
                              background_color="#000000")
        webview.start(private_mode=False, storage_path=str(BASE_DIR / "window_data"),
                      icon=str(icon) if icon.is_file() else None)
        return True
    except Exception:
        LOG.exception("pywebview failed")
        return False


def _open_edge(url: str) -> bool:
    candidates = [
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
        shutil.which("msedge") or "",
    ]
    for exe in candidates:
        if exe and Path(exe).exists():
            profile = BASE_DIR / "window_data" / "edge"
            subprocess.Popen([exe, f"--app={url}", f"--user-data-dir={profile}",
                              "--window-size=1400,880", "--no-first-run", *NO_NETWORK_FLAGS])
            return True
    return False


def _wait_for_close() -> None:
    global last_heartbeat
    last_heartbeat = time.time() + 60
    while True:
        time.sleep(5)
        _cleanup_videos()
        if time.time() - last_heartbeat > HEARTBEAT_TIMEOUT and engine.current is None and not videos:
            break


def _ingest_cli_files(paths: list[str]) -> str:
    """Import files passed on command line (e.g. Windows Send To); returns '#360' if any is 360."""
    has_360 = False
    for raw_path in paths:
        p = Path(raw_path)
        if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
            continue
        try:
            e = lib.add(p, p.stem, ext=p.suffix.lower(), settings_360=engine.settings_360)
            if e.status != "error":
                engine.enqueue(e.id)
                has_360 = has_360 or e.is_sphere
        except Exception:  # noqa: BLE001
            LOG.exception("Failed to import CLI file: %s", p)
    return "#360" if has_360 else ""


def main() -> None:
    hash_suffix = _ingest_cli_files(sys.argv[1:]) if len(sys.argv) > 1 else ""
    port = int(os.environ.get("SHARP_SPLAT_STUDIO_PORT") or _find_port())
    url = f"http://127.0.0.1:{port}/{hash_suffix}"
    _start_server(port)
    LOG.info("%s running at %s", APP_NAME, url)
    if os.environ.get("SHARP_SPLAT_STUDIO_HEADLESS") == "1":
        print(url, flush=True)
        while True:
            time.sleep(3600)
    if _open_pywebview(url):
        return
    if not _open_edge(url):
        webbrowser.open(url)
    _wait_for_close()


if __name__ == "__main__":
    main()
