"""Unit and integration tests for SharpSplatStudio (security, library, SPZ/PLY, 360°, GeoCalib, API).

    .venv\\Scripts\\python.exe tools\\test_app.py
"""

from __future__ import annotations

import asyncio
import gzip
import io
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "app"))

# Force mock mode and temporary library before importing studio (which creates Engine on import).
_TMP = tempfile.TemporaryDirectory(prefix="sharpsplat_test_")
os.environ["SHARP_SPLAT_STUDIO_MOCK"] = "1"
os.environ["SHARP_SPLAT_STUDIO_LIBRARY"] = str(Path(_TMP.name) / "lib")

import engine  # noqa: E402
import focal  # noqa: E402
import sphere  # noqa: E402
import stitch  # noqa: E402
import studio  # noqa: E402

# Isolate settings.json so tests never touch the workspace's real settings.json.
studio.engine.settings_path = Path(_TMP.name) / "settings_test.json"


def _test_atomic_replace(td: Path) -> None:
    a, b = td / "a.tmp", td / "b.json"
    a.write_text("ok", encoding="utf-8")
    attempts = 0
    real = os.replace

    def flaky(src, dst):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError("simulated WinError 5")
        return real(src, dst)

    with mock.patch("os.replace", side_effect=flaky):
        engine._atomic_replace(a, b)
    assert attempts == 3 and b.read_text(encoding="utf-8") == "ok"


def _test_security_and_library(td: Path) -> None:
    lib = engine.Library(td / "sec_lib")
    for bad in ("..", "../models", "a/b", "a\\b", ".hidden", ""):
        try:
            lib.scene_dir(bad)
            raise AssertionError(f"scene_dir() accepted invalid ID: {bad!r}")
        except ValueError:
            pass
    assert lib.get("..") is None

    # A folder named "library" must not collide with root scenes when renamed.
    lib.create_folder("library")
    assert lib.folders() == ["library"]
    sig0 = lib.signature()
    lib.rename_folder("library", "Trips")
    assert lib.signature() != sig0 and lib.folders() == ["Trips"]

    # Upload from in-memory stream (no intermediate temp file).
    img = Image.fromarray(np.zeros((64, 80, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    e = lib.add(buf, "sample", "Trips", ext=".jpg")
    assert e.status == "queued" and e.width == 80 and e.height == 64 and e.folder == "Trips"
    assert len(lib.list_all()) == 1


def _jpg(exif: Image.Exif | None = None, xmp: bytes = b"") -> io.BytesIO:
    buf = io.BytesIO()
    Image.new("RGB", (320, 160), (90, 120, 40)).save(buf, format="JPEG", exif=exif or Image.Exif(), xmp=xmp)
    buf.seek(0)
    return buf


def _test_library_edge_cases(td: Path) -> None:
    lib = engine.Library(td / "edge_lib")
    # 0/0 focal length (Pillow reads as NaN): treated as no_exif, also when already saved.
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x920A] = IFDRational(0, 0)
    e = lib.add(_jpg(exif), "weird focal", ext=".jpg")
    assert (e.focal_35mm, e.focal_source) == (30.0, "no_exif")
    meta = lib.scene_dir(e.id) / "meta.json"
    meta.write_text(meta.read_text(encoding="utf-8").replace('"focal_px": 0.0', '"focal_px": NaN'), encoding="utf-8")
    assert "NaN" in meta.read_text(encoding="utf-8") and lib.get(e.id).focal_px == 0.0

    # Deleting while a file is open: fails cleanly without data loss; succeeds once closed.
    video = lib.scene_dir(e.id) / "video.mp4"
    video.write_bytes(b"x")
    if sys.platform == "win32":
        with open(video, "rb"):
            try:
                lib.delete(e.id)
                raise AssertionError("deleted with an open file handle")
            except PermissionError:
                pass
        assert lib.get(e.id) and video.exists() and (lib.scene_dir(e.id) / "original.jpg").exists()
    lib.delete(e.id)
    assert not list(lib.root.iterdir())
    # Interrupted deletion staging dirs are cleaned up on startup; unrelated dirs are untouched.
    for name in (f"_deleting-{e.id}", "_deleting-mine"):
        (lib.root / name).mkdir()
    engine.Library(lib.root)
    assert [d.name for d in lib.root.iterdir()] == ["_deleting-mine"]

    # In-flight upload does not appear as a folder, and failures leave no stray dirs.
    seen, real = [], engine.create_thumbnail
    with mock.patch.object(engine, "create_thumbnail", lambda s, d: seen.append(lib.folders()) or real(s, d)):
        lib.add(_jpg(), "slow", ext=".jpg")
    assert seen == [[]]
    before = set(lib.root.iterdir())
    with mock.patch.object(lib, "save", side_effect=OSError("disk full")):
        try:
            lib.add(_jpg(), "no space", ext=".jpg")
            raise AssertionError("expected OSError")
        except OSError:
            pass
    assert set(lib.root.iterdir()) == before
    # Panorama rejected by Pillow's decompression bomb limit becomes status="error", not a crash.
    xmp = b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><a GPano:ProjectionType="equirectangular"/></x:xmpmeta>'
    with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 10_000):
        assert lib.add(_jpg(xmp=xmp), "huge", ext=".jpg").status == "error"
    # A failure in one uploaded photo does not abort the rest of the batch.
    photos = [SimpleNamespace(filename=f"{i}.jpg", file=_jpg()) for i in range(3)]
    real_add = studio.lib.add
    with mock.patch.object(studio.lib, "add", lambda f, n, *a, **k: 1 / 0 if n == "1" else real_add(f, n, *a, **k)):
        r = studio.upload(photos)
    assert [e["name"] for e in r["created"]] == ["0", "2"] and r["rejected"] == ["1.jpg"]
    _wait(lambda: not studio.engine.active and studio.engine.queue.empty())


def _wait(condition, seconds: float = 10.0) -> None:
    deadline = time.time() + seconds
    while not condition():
        assert time.time() < deadline, "wait timed out"
        time.sleep(0.02)


def _test_queue_and_fallback(td: Path) -> None:
    # Locked meta.json: retries succeed when released; otherwise scene is released from active set.
    lib = engine.Library(td / "queue_lib")
    eng = engine.Engine(td, lib)
    eng.settings_path = td / "queue_settings.json"
    real = lib.save
    for failures, expected_status in ((2, "ready"), (99, "processing")):
        e = lib.add(_jpg(), "locked", ext=".jpg")
        n = [0]

        def save(x, d=None):
            n[0] += x.status == "ready"
            if x.status == "ready" and n[0] <= failures:
                raise PermissionError("simulated WinError 5")
            return real(x, d)

        with mock.patch.object(lib, "save", save), mock.patch.object(engine.time, "sleep", lambda s: None):
            eng.enqueue(e.id)
            _wait(lambda: n[0] >= min(failures + 1, 5) and not eng.active)
        assert lib.get(e.id).status == expected_status, (failures, lib.get(e.id).status)

    # Without a loaded model, scenes are parked and resumed when a backend loads.
    with mock.patch.object(engine, "MOCK_MODE", False):
        e = lib.add(_jpg(), "no model", ext=".jpg")
        eng.enqueue(e.id)
        _wait(lambda: eng._parked == [e.id])
    eng.queue.put(engine._CMD_RELOAD)
    _wait(lambda: lib.get(e.id).status == "ready" and not eng._parked)

    # Renaming preserves original_name, even on legacy entries missing it.
    assert e.original_name == "no model"
    x = lib.get(e.id)
    x.original_name = ""
    lib.save(x)
    for n in ("  My   room: '1/2' ", "Other"):
        lib.rename(e.id, n)
    x = lib.get(e.id)
    assert (x.name, x.original_name, x.file) == ("Other", "no model", "original.jpg"), x
    for bad in ("", "   ", "a" * 121, "a\x00b"):
        try:
            lib.rename(e.id, bad)
            raise AssertionError(f"should reject {bad!r}")
        except ValueError:
            pass

    # Closing the app mid-inference leaves scene queued (not error) for next launch.
    def close_midway(*_):
        eng._closing = True
        raise ValueError("write to closed file")

    with mock.patch.object(eng, "_predict_mock", close_midway):
        e = lib.add(_jpg(), "midway", ext=".jpg")
        eng.enqueue(e.id)
        _wait(lambda: eng._closing and not eng.active)
    assert lib.get(e.id).status == "queued"
    eng.close()

    # Subprocess session reports available options and raises on missing model.
    listed = []
    try:
        engine.SubprocessSession(td / "no_model", "auto", on_list=listed.append)
        raise AssertionError("should have failed")
    except RuntimeError as exc:
        assert "Falta el modelo" in str(exc), exc
    assert any(o["id"] == "cpu" for o in listed[0]), listed

    # Backend fallback chain: discrete -> next -> cpu; integrated GPUs fall back straight to cpu.
    (td / engine.SHARP_ONNX_NAME).write_bytes(b"")
    ops = [{"id": i, "name": i, "order": n} for n, i in enumerate(("tensorrt", "directml:0", "cpu", "directml:1"))]

    def try_chain(option: str, broken: set[str], fallback: bool = True):
        tried = []

        def fake_session(op, *_):
            tried.append(op["id"])
            if op["id"] in broken:
                raise RuntimeError("simulated")
            return engine.Session(None, op["id"], op["name"])

        with mock.patch.object(engine, "compute_options", lambda: ops), mock.patch.object(engine, "_session_for", fake_session):
            try:
                s = engine.create_session(td, option, fallback=fallback)
                return tried, bool(s.notice)
            except RuntimeError:
                return tried, None

    assert try_chain("auto", set()) == (["tensorrt"], False)
    assert try_chain("tensorrt", {"tensorrt"}) == (["tensorrt", "directml:0"], True)
    assert try_chain("auto", {"tensorrt", "directml:0"}) == (["tensorrt", "directml:0", "cpu"], True)
    assert try_chain("directml:1", {"directml:1"}) == (["directml:1", "cpu"], True)
    assert try_chain("cpu", {"cpu"}) == (["cpu"], None)
    assert try_chain("tensorrt", {"tensorrt"}, fallback=False) == (["tensorrt"], None)


def _test_startup_and_ffmpeg(td: Path) -> None:
    # Default port, or dynamic fallback if busy.
    with studio.socket.socket() as s:
        try:
            s.bind(("127.0.0.1", studio.DEFAULT_PORT))
        except OSError:
            pass
        assert studio._find_port() != studio.DEFAULT_PORT
    # Per-library mutex: another thread simulates a second instance.
    if sys.platform == "win32":
        assert not studio._already_running(td / "a") and not studio._already_running(td / "b")
        res = []
        t = threading.Thread(target=lambda: res.append(studio._already_running(td / "A")))
        t.start()
        t.join()
        assert res == [True]
    # Stalled ffmpeg mid-frame closes cleanly.
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdin=subprocess.PIPE)

    def write_loop():
        try:
            studio._write_frame(proc, b"x" * 5_000_000)
        except OSError:
            pass

    threading.Thread(target=write_loop, daemon=True).start()
    time.sleep(0.3)
    closer = threading.Thread(target=studio._close_video, args=({"proc": proc, "output": td / "no.mp4"}, True), daemon=True)
    closer.start()
    closer.join(5)
    assert not closer.is_alive() and proc.poll() is not None


def _test_spz_ply_and_math(td: Path) -> None:
    rng = np.random.default_rng(123)
    # resize_input matches exact float32 bilinear reference
    img = rng.integers(0, 256, size=(200, 300, 3), dtype=np.uint8)
    out = engine.resize_input(img, 96)
    y0, y1, fy = engine._bilinear_axes(200, 96)
    x0, x1, fx = engine._bilinear_axes(300, 96)
    rows = (img[y0].astype(np.float32) / 255) * (1 - fy[:, None, None]) + (img[y1].astype(np.float32) / 255) * fy[:, None, None]
    ref = np.ascontiguousarray((rows[:, x0] * (1 - fx[None, :, None]) + rows[:, x1] * fx[None, :, None]).transpose(2, 0, 1)[None])
    assert float(np.abs(out - ref).max()) < 1e-6

    # save_spz + save_ply (including z=0 to verify disparity guard)
    g = {
        "mean_vectors": np.array([[0.5, -0.25, 2.0], [-1.0, 0.75, 4.5], [0.0, 0.0, 0.0]], np.float32),
        "singular_values": np.array([[0.05, 0.1, 0.02], [0.2, 0.03, 0.04], [0.01, 0.01, 0.01]], np.float32),
        "quaternions": np.array([[0.9238795, 0.3826834, 0.0, 0.0], [-0.7071068, 0.0, -0.7071068, 0.0], [1, 0, 0, 0]], np.float32),
        "colors": np.array([[0.25, 0.5, 0.75], [0.0, 1.0, 0.1], [0.5, 0.5, 0.5]], np.float32),
        "opacities": np.array([0.5, 0.9, 0.99], np.float32),
    }
    spz = td / "scene.spz"
    engine.save_spz(g, spz)
    raw = gzip.decompress(spz.read_bytes())
    magic, ver, n, sh, frac, flags, res = struct.unpack_from("<IIIBBBB", raw, 0)
    assert (magic, ver, n, sh, frac, flags, res) == (0x5053474E, 2, 3, 0, 12, 0, 0)
    assert len(raw) == 16 + n * (9 + 1 + 3 + 3 + 3)
    # Quaternion 1 had negative w: normalized to w >= 0 -> y = +0.7071 -> 218.
    rot_off = 16 + n * (9 + 1 + 3 + 3)
    assert list(raw[rot_off:rot_off + 6]) == [176, 128, 128, 128, 218, 128]

    ply = td / "scene.ply"
    engine.save_ply(g, 1000.0, 1920, 1080, ply)
    assert ply.read_bytes().startswith(b"ply\nformat binary_little_endian 1.0\n")
    n_p, dmin, dfocus, dmax = engine.depth_stats(g["mean_vectors"][:, 2])
    assert n_p == 3 and 2.0 <= dmin <= dfocus <= dmax <= 4.5


def _test_api_csrf_and_batch(td: Path) -> None:
    headers_out: dict[bytes, bytes] = {}

    async def call(method: str, path: str, headers: dict[str, str] | None = None, body: bytes = b""):
        hs = [(k.lower().encode(), v.encode()) for k, v in (headers or {"host": "127.0.0.1:8000"}).items()]
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
                 "query_string": b"", "headers": hs, "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 8000)}
        state = {}
        sent = iter([1])

        async def receive():
            if not next(sent, 0):
                await asyncio.sleep(60)
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(msg):
            if msg["type"] == "http.response.start":
                state["code"] = msg["status"]
                headers_out.update(msg["headers"])

        await studio.app(scope, receive, send)
        return state["code"]

    # Reject external Host and cross-origin CSRF
    assert asyncio.run(call("GET", "/api/status", {"host": "evil.example"})) == 403
    assert asyncio.run(call("POST", "/api/reveal/abc", {"host": "127.0.0.1:8000", "origin": "https://evil.example"})) == 403
    assert asyncio.run(call("GET", "/api/status", {"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000"})) == 200
    # Path traversal in DELETE and GET /library
    assert asyncio.run(call("DELETE", "/api/library/..")) == 404
    assert asyncio.run(call("GET", "/library/..%2F/settings.json")) in (400, 404)

    # Batch of 2 photos in mock engine -> both reach ready with splat.spz
    img = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
    ids = []
    for i in range(2):
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)
        e = studio.lib.add(buf, f"batch_{i}", ext=".jpg")
        studio.engine.enqueue(e.id)
        ids.append(e.id)
    _wait(lambda: all((x := studio.lib.get(i)) and x.status == "ready" for i in ids))
    for i in ids:
        e = studio.lib.get(i)
        assert e and e.status == "ready" and e.splat == "splat.spz"
        assert (studio.lib.scene_dir(i) / "splat.spz").exists()

    # Rename via API: blocked while processing (409)
    route, body = f"/api/library/{ids[0]}", '{"name": "Living Room"}'.encode()
    studio.engine.active.add(ids[0])
    assert asyncio.run(call("PATCH", route, body=body)) == 409
    studio.engine.active.discard(ids[0])
    assert asyncio.run(call("PATCH", route, body=body)) == 200
    e = studio.lib.get(ids[0])
    assert (e.name, e.original_name) == ("Living Room", "batch_0")
    assert asyncio.run(call("PATCH", route, body=b'{"name": " "}')) == 400
    assert asyncio.run(call("PATCH", "/api/library/nonexistent", body=body)) == 404

    # Depth slider: saved in meta without mutating splat.spz; external copy is stretched
    original = studio.lib.scene_dir(ids[0]) / "splat.spz"
    before = original.read_bytes()
    for val, code in ((b"2.0", 200), (b"9", 400), (b"NaN", 400), (b'"x"', 400), (b"null", 400)):
        assert asyncio.run(call("PATCH", route, body=b'{"depth": ' + val + b"}")) == code, val
    e = studio.lib.get(ids[0])
    assert (e.depth, e.name) == (2.0, "Living Room")
    copy_path = studio._splat_for_external(ids[0])
    assert copy_path.name == "splat_depth.spz" and original.read_bytes() == before
    assert f'"focal_px": {e.focal_px * 2}' in studio.render_export_html(e, before)
    # Backdrop: 160px blurred PNG; embedded only when requested, never for spheres
    with Image.open(io.BytesIO(studio._backdrop_png(ids[0]))) as im:
        assert im.width == 160 and im.format == "PNG"
    assert '"backdrop": "data:image/png' in studio.render_export_html(e, before, True)
    assert '"backdrop": "' not in studio.render_export_html(e, before)
    e.is_sphere = True
    assert '"backdrop": "' not in studio.render_export_html(e, before, True)
    studio.lib.set_depth(ids[0], 1)
    assert studio._splat_for_external(ids[0]) == original and not copy_path.exists()

    # Save snapshot: JPEG/PNG only, never overwrites original photo
    e = studio.lib.get(ids[0])
    e.name = "original"
    studio.lib.save(e)
    photo_bytes = (studio.lib.scene_dir(ids[0]) / "original.jpg").read_bytes()
    with mock.patch.object(studio, "_reveal_in_explorer"):
        assert asyncio.run(call("POST", f"/api/image/{ids[0]}", body=b"\xff\xd8test")) == 200
    assert asyncio.run(call("POST", f"/api/image/{ids[0]}", body=b"<html>")) == 400
    assert (studio.lib.scene_dir(ids[0]) / "original.jpg").read_bytes() == photo_bytes
    assert [p.read_bytes() for p in studio.lib.scene_dir(ids[0]).glob("original 2*.jpg")] == [b"\xff\xd8test"]

    # Cache-Control headers prevent WebView2 from caching deleted photos/splats
    for route, cache in ((f"/library/{ids[0]}/splat.spz", b"no-store"), ("/api/library", b"no-store"), ("/web/app.js", b"no-cache")):
        assert asyncio.run(call("GET", route)) == 200 and headers_out[b"cache-control"] == cache, route

    # Idle ffmpeg session cleanup
    out_vid = studio.lib.scene_dir(ids[0]) / "video_orphan.mp4"
    cmd = [studio._ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "image2pipe", "-vcodec", "mjpeg",
           "-framerate", "30", "-i", "-", str(out_vid)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    studio.videos["orphan"] = {"id": ids[0], "proc": proc, "output": out_vid, "name": out_vid.name,
                               "n": 0, "last": time.time() - 60}
    studio._cleanup_videos(max_idle=30.0)
    assert "orphan" not in studio.videos and proc.poll() is not None


def _test_stretch_splat(td: Path) -> None:
    """stretch_splat scales z positions and z covariances by k in both .spz and .ply."""
    rng, n, k = np.random.default_rng(0), 500, 2.5
    S = np.diag([1.0, 1.0, k])
    q = rng.normal(size=(n, 4))
    g = {"mean_vectors": rng.uniform(-3, 8, (n, 3)).astype("f4"), "singular_values": np.exp(rng.uniform(-6, -2, (n, 3))).astype("f4"),
         "quaternions": (q / np.linalg.norm(q, axis=1, keepdims=True)).astype("f4"),
         "colors": rng.uniform(0, 1, (n, 3)).astype("f4"), "opacities": rng.uniform(0.1, 0.9, n).astype("f4")}

    def cov(sv, q):
        A = engine._rot_from_quat(q.astype(float)) * sv[:, None, :]
        return A @ A.transpose(0, 2, 1)

    target = S @ cov(g["singular_values"], g["quaternions"]) @ S
    engine.save_ply(g, 100.0, 64, 64, td / "a.ply")
    engine.stretch_splat(td / "a.ply", td / "b.ply", k)
    b = (td / "b.ply").read_bytes()
    v = np.frombuffer(b, "<f4", n * 14, b.index(b"end_header\n") + 11).reshape(n, 14)
    assert np.allclose(v[:, :3], g["mean_vectors"] * [1, 1, k], atol=1e-4)
    err = lambda c: (np.linalg.norm(c - target, axis=(1, 2)) / np.linalg.norm(target, axis=(1, 2)))  # noqa: E731
    assert err(cov(np.exp(v[:, 7:10]), v[:, 10:])).max() < 1e-3

    engine.save_spz(g, td / "a.spz")
    engine.stretch_splat(td / "a.spz", td / "b.spz", k)
    a, b = (np.frombuffer(gzip.decompress((td / x).read_bytes()), np.uint8) for x in ("a.spz", "b.spz"))
    p = np.zeros((n * 3, 4), np.uint8)
    p[:, 1:] = b[16:16 + 9 * n].reshape(-1, 3)
    assert np.allclose((p.view("<i4") >> 8).reshape(n, 3) / 4096, g["mean_vectors"] * [1, 1, k], atol=1e-3)
    assert (a[16 + 9 * n:16 + 13 * n] == b[16 + 9 * n:16 + 13 * n]).all()
    xyz = b[16 + 16 * n:].reshape(n, 3) / 127.5 - 1
    w = np.sqrt(np.maximum(0, 1 - (xyz ** 2).sum(1, keepdims=True)))
    assert np.median(err(cov(np.exp(b[16 + 13 * n:16 + 16 * n].reshape(n, 3) / 16.0 - 10), np.hstack([w, xyz])))) < 0.06


def _test_sphere() -> None:
    faces = sphere.build_sphere_faces()
    assert len(faces) == 8
    for c in faces:
        assert np.allclose(c.R @ c.R.T, np.eye(3), atol=1e-12)
        assert abs(np.linalg.det(c.R) - 1.0) < 1e-12
    # Quaternion multiplication: R(q_face * q_local) == R_face @ R(q_local)
    rng = np.random.default_rng(7)
    q_l = rng.normal(size=(50, 4)).astype(np.float32)
    q_l /= np.linalg.norm(q_l, axis=-1, keepdims=True)
    for c in faces:
        q_c = engine._quat_from_rot(c.R[None])[0].astype(np.float32)
        R_w = engine._rot_from_quat(sphere._quat_mul(q_c, q_l).astype(np.float64))
        R_ref = c.R[None] @ engine._rot_from_quat(q_l.astype(np.float64))
        assert np.allclose(R_w, R_ref, atol=1e-5)
    # Bilinear overlap alignment on a 4 m synthetic sphere with one face scaled x1.4
    gaussians = []
    factors = [1.4, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    for c, fac in zip(faces, factors):
        xs = np.linspace(-0.85, 0.85, 36) * (c.width * 0.5 / c.f_px)
        ys = np.linspace(-0.85, 0.85, 36) * (c.height * 0.5 / c.f_px)
        gx, gy = np.meshgrid(xs, ys)
        dirs = np.stack([gx, gy, np.ones_like(gx)], axis=-1).reshape(-1, 3)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        pos = (dirs * (4.0 * fac)).astype(np.float32)
        n = len(pos)
        gaussians.append({
            "mean_vectors": pos,
            "singular_values": np.full((n, 3), 0.05 * fac, np.float32),
            "quaternions": np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
            "colors": np.full((n, 3), 0.5, np.float32),
            "opacities": np.full(n, 0.9, np.float32),
        })
    full = sphere.SphereInfo(4096, 2048, 4096, 2048, 0, 0)
    merged = sphere.merge_sphere(faces, gaussians, full, engine._quat_from_rot, max_splats=50_000)
    radii = np.linalg.norm(merged["mean_vectors"], axis=1)
    assert float(radii.std() / radii.mean()) < 0.03, f"std/mean={radii.std()/radii.mean():.4f}"
    # Cropped/partial panorama drops out-of-coverage splats; full sphere keeps all.
    assert all(sphere._keep_covered_photo(c, g, full) is g for c, g in zip(faces, gaussians))
    for info, max_lon in ((sphere.SphereInfo(4096, 2048, 4096, 820, 0, 614), 180),
                          (sphere.SphereInfo(4096, 2048, 2048, 820, 1024, 614), 90)):
        p = sphere.merge_sphere(faces, gaussians, info, engine._quat_from_rot)["mean_vectors"]
        lat = np.degrees(np.arcsin(p[:, 1] / np.linalg.norm(p, axis=1)))
        lon = np.degrees(np.arctan2(p[:, 0], p[:, 2]))
        assert len(p) and np.abs(lat).max() <= 36.2 and max_lon - 8 < np.abs(lon).max() <= max_lon + 0.2


def _test_extra_formats(td: Path) -> None:
    lib = engine.Library(td / "fmt_lib")
    im = Image.new("RGB", (64, 48), (120, 80, 40))
    res_ext = set(studio.engine.summary()["extensions"])
    for ext, fmt in ((".jxl", "JXL"), (".avif", "AVIF"), (".hif", "HEIF"),
                     (".jfif", "JPEG"), (".jpe", "JPEG"), (".jp2", "JPEG2000"), (".j2k", "JPEG2000")):
        assert ext in engine.EXTENSIONS and ext in res_ext, f"missing {ext} in EXTENSIONS/summary"
        buf = io.BytesIO()
        im.save(buf, format=fmt)
        buf.seek(0)
        e = lib.add(buf, f"photo_{ext[1:]}", ext=ext)
        assert e.status == "queued" and (e.width, e.height) == (64, 48), f"failed for {ext}: {e}"

    # Transparency: alpha 0 composites over white, not black.
    rgba_path = td / "transp.png"
    Image.new("RGBA", (16, 16), (0, 0, 0, 0)).save(rgba_path, format="PNG")
    assert engine.open_rgb(rgba_path).getpixel((0, 0)) == (255, 255, 255)

    # 16-bit, int32, and float grayscale: properly scaled to 8-bit.
    p16 = td / "g16.png"
    Image.fromarray(np.full((8, 8), 32768, dtype=np.uint16)).save(p16, format="PNG")
    assert engine.open_rgb(p16).getpixel((0, 0)) == (128, 128, 128)
    pi32 = td / "gi32.tif"
    Image.fromarray(np.full((8, 8), 32768, dtype=np.int32), mode="I").save(pi32, format="TIFF")
    assert engine.open_rgb(pi32).getpixel((0, 0)) == (128, 128, 128)
    pf = td / "gf.tif"
    Image.fromarray(np.full((8, 8), 0.5, dtype=np.float32), mode="F").save(pf, format="TIFF")
    assert engine.open_rgb(pf).getpixel((0, 0)) == (128, 128, 128)

    # JXL with EXIF: opened once on upload and focal length preserved.
    exif_jxl = Image.Exif()
    exif_jxl.get_ifd(0x8769)[0xA405] = 28
    jxl_buf = io.BytesIO()
    im.save(jxl_buf, format="JXL", exif=exif_jxl.tobytes())
    jxl_buf.seek(0)
    real_open = Image.open
    with mock.patch("PIL.Image.open", side_effect=real_open) as m_open:
        e_jxl = lib.add(jxl_buf, "jxl_exif", ext=".jxl")
    assert e_jxl.focal_35mm == 28.0 and e_jxl.focal_source == "exif_35mm" and m_open.call_count == 1

    # Standard sRGB ICC profile skips profileToProfile.
    srgb_icc = engine.ImageCms.ImageCmsProfile(engine._SRGB).tobytes()
    srgb_path = td / "srgb.png"
    im.save(srgb_path, format="PNG", icc_profile=srgb_icc)
    with mock.patch("engine.ImageCms.profileToProfile", side_effect=AssertionError("should not transform sRGB")):
        assert engine.open_rgb(srgb_path).size == (64, 48)

    # Filename with dots and no known extension appends .jpg without eating suffix.
    dotted = td / "my.photo.2026"
    e_img = lib.list_all()[0]
    png_buf = io.BytesIO()
    im.save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()
    with mock.patch.object(studio, "_save_destination", return_value=(dotted, True)), \
            mock.patch.object(studio, "_entry_or_404", return_value=e_img):
        req = SimpleNamespace(body=lambda b=png_bytes: asyncio.sleep(0, result=b))
        r = asyncio.run(studio.save_image(e_img.id, req))
    assert r["file"] == str(td / "my.photo.2026.jpg") and (td / "my.photo.2026.jpg").stat().st_size > 0

    # Unreadable RAW file does not crash detect_sphere().
    fake_raw = td / "fake.cr3"
    fake_raw.write_bytes(b"NOT_A_JPEG_OR_PNG")
    assert sphere.detect_sphere(fake_raw) is None

    # Corrupt ICC profile does not prevent opening the image.
    bad_icc = td / "bad_icc.png"
    im.save(bad_icc, format="PNG", icc_profile=b"not-an-icc-profile")
    assert engine.open_rgb(bad_icc).size == (64, 48)

    # XMP GPano past the first 128 KB (via im.info["xmp"]).
    xmp_bytes = b'<x:xmpmeta><GPano:ProjectionType>equirectangular</GPano:ProjectionType></x:xmpmeta>'
    fake_im = mock.MagicMock(info={"xmp": xmp_bytes}, size=(400, 200))
    fake_im.__enter__.return_value = fake_im
    with mock.patch("sphere.Image.open", return_value=fake_im):
        info = sphere.detect_sphere(rgba_path)
    assert info is not None and info.full_360

    # Image export: PNG input -> .jpg/.png/.webp/.avif/.jxl outputs.
    for ext in (".jpg", ".png", ".webp", ".avif", ".jxl"):
        dst = td / f"out{ext}"
        with mock.patch.object(studio, "_save_destination", return_value=(dst, True)), \
                mock.patch.object(studio, "_entry_or_404", return_value=e_img):
            req = SimpleNamespace(body=lambda b=png_bytes: asyncio.sleep(0, result=b))
            r = asyncio.run(studio.save_image(e_img.id, req))
        assert r["file"] == str(dst) and dst.stat().st_size > 0, f"failed exporting {ext}"


def _test_sphere_advanced(td: Path) -> None:
    # 360° settings normalization and clamping
    cfg = sphere.normalize_360_settings({"alignment": "da360", "sides": 99, "pole_cutoff": 80, "grid": 0, "detail": 150})
    assert cfg["sides"] == 6 and cfg["pole_cutoff"] == 40.0 and cfg["grid"] == 1 and cfg["detail"] == 100

    # 4/6/8 sides with poles, and ring-only with pole_cutoff
    assert len(sphere.build_sphere_faces(4, poles=True)) == 6
    assert len(sphere.build_sphere_faces(8, poles=True)) == 10
    ring = sphere.build_sphere_faces(6, poles=False, overlap=10.0, pole_cutoff=20.0)
    assert len(ring) == 6 and all(c.name.startswith("h") for c in ring)
    assert len(sphere.build_sphere_faces(6, poles=True, pole_cutoff=15.0)) == 6  # pole_cutoff > 0 disables poles

    # Tonal enhancement (soft / classic) and pure-NumPy Richardson-Lucy deblur
    rng = np.random.default_rng(11)
    pano = rng.integers(30, 220, size=(128, 256, 3), dtype=np.uint8)
    for mode in ("none", "soft", "classic"):
        m = sphere.enhance_image(pano, mode)
        assert m.shape == pano.shape and m.dtype == np.uint8
    deb = sphere.deblur_image(pano[:96, :96], "low")
    assert deb.shape == (96, 96, 3) and deb.dtype == np.uint8

    # Synthetic DA360 alignment (constant disparity 1/5 m -> radii should converge to median)
    faces = sphere.build_sphere_faces(4, poles=True)
    gaussians = []
    for c, fac in zip(faces, (1.6, 0.7, 1.0, 1.3, 0.8, 1.2)):
        xs = np.linspace(-0.8, 0.8, 24) * (c.width * 0.5 / c.f_px)
        ys = np.linspace(-0.8, 0.8, 24) * (c.height * 0.5 / c.f_px)
        gx, gy = np.meshgrid(xs, ys)
        dirs = np.stack([gx, gy, np.ones_like(gx)], axis=-1).reshape(-1, 3)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        pos = (dirs * (4.0 * fac)).astype(np.float32)
        n = len(pos)
        gaussians.append({
            "mean_vectors": pos, "singular_values": np.full((n, 3), 0.04 * fac, np.float32),
            "quaternions": np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
            "colors": np.full((n, 3), 0.5, np.float32), "opacities": np.full(n, 0.9, np.float32),
        })
    full = sphere.SphereInfo(2048, 1024, 2048, 1024, 0, 0)
    disp = np.full((128, 256), 0.2, dtype=np.float32)
    merged = sphere.merge_sphere(faces, gaussians, full, engine._quat_from_rot,
                                 alignment="da360", disp_pano=disp, grid_res=6, detail=20)
    radii = np.linalg.norm(merged["mean_vectors"], axis=1)
    assert float(radii.std() / radii.mean()) < 0.02, f"DA360 std/mean={radii.std()/radii.mean():.4f}"

    # DA360 depth map preview and 2:1 detection without GPano
    dmap = td / "da360_depth.jpg"
    sphere.save_depth_map(disp, dmap)
    assert dmap.exists() and dmap.stat().st_size > 100
    p2to1 = td / "no_gpano.jpg"
    Image.new("RGB", (400, 200), (80, 120, 160)).save(p2to1, format="JPEG")
    assert sphere.detect_sphere(p2to1) is None
    assert sphere.detect_sphere(p2to1, allow_2to1=True) is not None

    # Upload in 360 mode: accepts 2:1 without GPano and rejects 4:3 photos
    normal_buf = io.BytesIO()
    Image.new("RGB", (160, 120), (50, 50, 50)).save(normal_buf, format="JPEG")
    normal_buf.seek(0)
    pano_buf = io.BytesIO()
    Image.new("RGB", (320, 160), (50, 100, 150)).save(pano_buf, format="JPEG")
    pano_buf.seek(0)
    r = studio.upload([SimpleNamespace(filename="normal.jpg", file=normal_buf),
                       SimpleNamespace(filename="pano360.jpg", file=pano_buf)], mode="360")
    assert [x["name"] for x in r["created"]] == ["pano360"] and r["created"][0]["is_sphere"] is True
    assert r["rejected"] == ["normal.jpg"]
    id_360 = r["created"][0]["id"]
    _wait(lambda: (x := studio.lib.get(id_360)) and x.status == "ready")

    # Reprocess 360° + export SPZ -> PLY
    studio.engine.reprocess_360(id_360, {"alignment": "overlap", "sides": 4, "enhance": "soft"})
    _wait(lambda: (x := studio.lib.get(id_360)) and x.status == "ready" and x.settings_360.get("sides") == 4)
    spz_360 = studio.lib.scene_dir(id_360) / "splat.spz"
    ply_out = td / "export_360.ply"
    engine.export_splat(spz_360, ply_out, "ply", 690.0, 320, 160)
    assert ply_out.exists() and ply_out.read_bytes().startswith(b"ply\nformat binary_little_endian 1.0\n")


def _test_photo_enhancements(td: Path) -> None:
    # 1) clean_stretched_edges: removes ray-aligned needles, keeps flat walls and transverse wires
    n_ok = 120
    pos_wall = np.column_stack([np.linspace(-1, 1, n_ok), np.zeros(n_ok), np.full(n_ok, 4.0)]).astype(np.float32)
    sv_wall = np.tile(np.array([0.05, 0.05, 0.005], np.float32), (n_ok, 1))
    q_id = np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (n_ok, 1))

    # Transverse wires: large sv0 along X (perpendicular to Z ray) -> must be preserved
    pos_wire = np.array([[0.0, 0.0, 3.0]] * 20, np.float32)
    sv_wire = np.tile(np.array([0.2, 0.01, 0.01], np.float32), (20, 1))
    q_wire = np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (20, 1))

    # Stretched needles along Z (X axis rotated to Z by -90 deg around Y)
    pos_needle = np.array([[0.0, 0.0, 3.0]] * 30, np.float32)
    sv_needle = np.tile(np.array([0.3, 0.01, 0.01], np.float32), (30, 1))
    q_needle = np.tile(np.array([0.7071068, 0.0, -0.7071068, 0.0], np.float32), (30, 1))

    g = {
        "mean_vectors": np.vstack([pos_wall, pos_wire, pos_needle]),
        "singular_values": np.vstack([sv_wall, sv_wire, sv_needle]),
        "quaternions": np.vstack([q_id, q_wire, q_needle]),
        "colors": np.full((n_ok + 50, 3), 0.5, np.float32),
        "opacities": np.full(n_ok + 50, 0.9, np.float32),
    }
    cleaned = engine.clean_stretched_edges(g)
    assert len(cleaned["mean_vectors"]) == n_ok + 20, f"expected {n_ok + 20}, got {len(cleaned['mean_vectors'])}"

    # 2) GeoCalib LM solver on exact synthetic perspective fields
    h, w, f_true = 320, 416, 360.0
    roll, pitch = np.deg2rad(5.0), np.deg2rad(-8.0)
    gvec = np.array([-np.sin(roll) * np.cos(pitch), -np.cos(roll) * np.cos(pitch), np.sin(pitch)])
    xs, ys = np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    u, v = (gx - w * 0.5) / f_true, (gy - h * 0.5) / f_true
    ux, uy = gvec[0] - gvec[2] * u, gvec[1] - gvec[2] * v
    un = np.sqrt(ux * ux + uy * uy) + 1e-8
    up_f = np.stack([ux / un, uy / un], axis=0).astype(np.float32)
    lat_f = np.arcsin(np.clip((u * gvec[0] + v * gvec[1] + gvec[2]) / np.sqrt(u * u + v * v + 1.0), -1 + 1e-6, 1 - 1e-6)).astype(np.float32)
    conf = np.ones((h, w), np.float32)
    f_est, r_est, p_est = focal.solve_focal_lm(up_f, lat_f, conf, conf)
    assert abs(f_est - f_true) / f_true < 0.005, f"focal LM: {f_est} vs {f_true}"
    assert abs(r_est - 5.0) < 0.1 and abs(p_est - (-8.0)) < 0.1

    # 3) Normal photo reprocessing with settings_photo -> creates splat_prev.spz for Before/After comparison
    e = studio.lib.add(_jpg(), "photo_enhance", ext=".jpg")
    studio.engine.enqueue(e.id)
    _wait(lambda: (x := studio.lib.get(e.id)) and x.status == "ready")
    assert not (studio.lib.scene_dir(e.id) / "splat_prev.spz").exists()
    studio.engine.reprocess_photo(e.id, {"clean_edges": True, "enhance": "soft", "deblur": "low"})
    _wait(lambda: (x := studio.lib.get(e.id)) and x.status == "ready" and x.settings_photo.get("clean_edges") is True)
    assert (studio.lib.scene_dir(e.id) / "splat_prev.spz").exists()

    # 4) read_photo_info() extracts camera EXIF + GPS decimal degrees locally
    gps_exif = Image.Exif()
    gps_exif[0x010F] = "Canon"
    gps_exif[0x0110] = "Canon EOS R6"
    gps_exif.get_ifd(0x8769)[0x829D] = IFDRational(28, 10)
    gps_exif.get_ifd(0x8769)[0x8827] = 400
    gps_ifd = gps_exif.get_ifd(0x8825)
    gps_ifd[1], gps_ifd[2] = "N", (IFDRational(40, 1), IFDRational(25, 1), IFDRational(0, 1))
    gps_ifd[3], gps_ifd[4] = "W", (IFDRational(3, 1), IFDRational(42, 1), IFDRational(0, 1))
    gps_ifd[5], gps_ifd[6] = 0, IFDRational(650, 1)
    gps_path = td / "gps_photo.jpg"
    Image.new("RGB", (64, 48), (100, 100, 100)).save(gps_path, format="JPEG", exif=gps_exif)
    pinfo = engine.read_photo_info(gps_path)
    assert pinfo["camera"] == "Canon EOS R6" and pinfo["aperture"] == "f/2.8" and pinfo["iso"] == 400
    assert abs(pinfo["gps"]["lat"] - 40.416667) < 1e-4 and abs(pinfo["gps"]["lon"] - (-3.7)) < 1e-4 and pinfo["gps"]["alt"] == 650.0


def _test_multi_photo_stitch(td: Path) -> None:
    """Verify same-spot pure-rotation recovery, non-overlap rejection, and end-to-end /api/stitch."""
    import cv2

    # Build a rich textured wide canvas and project 3 overlapping perspective cameras rotated in place (-22, 0, +22 deg).
    rng = np.random.default_rng(99)
    canvas = np.zeros((700, 1400, 3), dtype=np.uint8)
    for _ in range(280):
        x, y = int(rng.integers(20, 1380)), int(rng.integers(20, 680))
        r = int(rng.integers(8, 36))
        col = tuple(int(c) for c in rng.integers(40, 240, size=3))
        if rng.random() < 0.5:
            cv2.circle(canvas, (x, y), r, col, -1)
        else:
            cv2.rectangle(canvas, (x - r, y - r // 2), (x + r, y + r // 2), col, -1)

    w, h, f_px = 480, 360, 420.0
    K = np.array([[f_px, 0, w * 0.5], [0, f_px, h * 0.5], [0, 0, 1.0]], dtype=np.float64)
    K_big = np.array([[f_px, 0, 700.0], [0, f_px, 350.0], [0, 0, 1.0]], dtype=np.float64)

    def rot_y(deg: float) -> np.ndarray:
        a = np.deg2rad(deg)
        return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=np.float64)

    angles = [-20.0, 0.0, 20.0]
    views = []
    for ang in angles:
        R = rot_y(ang)  # camera -> world
        H = K @ R.T @ np.linalg.inv(K_big)
        views.append(cv2.warpPerspective(canvas, H, (w, h), flags=cv2.INTER_LINEAR))

    rots, ref_idx = stitch.estimate_rotations(views, [f_px] * 3, ["left.jpg", "mid.jpg", "right.jpg"])
    assert ref_idx == 1, f"expected central photo (1) as reference, got {ref_idx}"
    for i, ang in enumerate(angles):
        expected = rot_y(ang)
        err_deg = np.rad2deg(np.arccos(np.clip((np.trace(rots[i].T @ expected) - 1) * 0.5, -1.0, 1.0)))
        assert err_deg < 1.5, f"photo {i} rotation error too high: {err_deg:.2f} deg"

    # Unrelated photo with no overlap must raise StitchError cleanly
    unrelated = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    try:
        stitch.estimate_rotations([views[0], unrelated], [f_px, f_px], ["a.jpg", "unrelated.jpg"])
        raise AssertionError("should have rejected unrelated photo")
    except stitch.StitchError as exc:
        assert "solape" in str(exc).lower()

    # End-to-end stitch upload + mock engine processing -> ready scene with stitch_files
    uploads = []
    for idx, v in enumerate(views):
        buf = io.BytesIO()
        Image.fromarray(v).save(buf, format="JPEG", quality=92)
        buf.seek(0)
        uploads.append(SimpleNamespace(filename=f"sweep_{idx}.jpg", file=buf))
    res = studio.stitch_upload(uploads)
    sid = res["id"]
    _wait(lambda: (x := studio.lib.get(sid)) and x.status == "ready")
    e = studio.lib.get(sid)
    assert e and len(e.stitch_files) == 3 and not e.is_sphere and (studio.lib.scene_dir(sid) / "splat.spz").exists()

    # Settings: default settings_photo + live library_dir switch + forbidden internal path rejection
    alt_lib = td / "alt_library"
    old_lib = studio.lib
    try:
        try:
            studio._validate_library_target(str(studio.BASE_DIR / "models"))
            raise AssertionError("should reject internal models dir")
        except ValueError:
            pass
        req_set = SimpleNamespace(json=lambda: asyncio.sleep(0, result={
            "library_dir": str(alt_lib),
            "settings_photo": {"clean_edges": True, "enhance": "soft", "deblur": "none"},
        }))
        res_set = asyncio.run(studio.save_settings(req_set))
        assert Path(res_set["library_dir"]).resolve() == alt_lib.resolve()
        assert res_set["settings_photo"]["clean_edges"] is True and res_set["settings_photo"]["enhance"] == "soft"
        assert studio.lib.root.resolve() == alt_lib.resolve() and studio.engine.library.root.resolve() == alt_lib.resolve()
    finally:
        studio.engine.switch_library(old_lib)
        studio.lib = old_lib


def _test_model_download(td: Path) -> None:
    """Offline unit test for missing_models() and atomic download_models()."""
    mdir = td / "dl_models"
    assert engine.missing_models(mdir) == list(engine.MODEL_FILES)
    mdir.mkdir()
    (mdir / "sharp_fp16.json").write_text("{}", encoding="utf-8")
    assert "sharp_fp16.json" not in engine.missing_models(mdir)

    class FakeResp(io.BytesIO):
        def __init__(self, data: bytes, advertised_len: int | None = None):
            super().__init__(data)
            self.headers = {"Content-Length": str(len(data) if advertised_len is None else advertised_len)}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    # Incomplete download cleans up .part file and raises
    with mock.patch("engine.urllib.request.urlopen", return_value=FakeResp(b"abc", advertised_len=10)):
        try:
            engine.download_models(mdir)
            raise AssertionError("expected incomplete download error")
        except OSError:
            pass
    assert not list(mdir.glob("*.part"))

    # Full download succeeds, skips already-existing file, reports progress
    events = []
    with mock.patch("engine.urllib.request.urlopen", side_effect=lambda req, timeout=60: FakeResp(b"model-bytes")):
        got = engine.download_models(mdir, on_progress=lambda *a: events.append(a))
    assert len(got) == len(engine.MODEL_FILES) - 1 and not engine.missing_models(mdir)
    assert events and (mdir / engine.SHARP_ONNX_NAME).read_bytes() == b"model-bytes"


def main() -> None:
    td = Path(_TMP.name)
    _test_atomic_replace(td)
    _test_security_and_library(td)
    _test_library_edge_cases(td)
    _test_extra_formats(td)
    _test_queue_and_fallback(td)
    _test_startup_and_ffmpeg(td)
    _test_spz_ply_and_math(td)
    _test_sphere()
    _test_sphere_advanced(td)
    _test_photo_enhancements(td)
    _test_multi_photo_stitch(td)
    _test_model_download(td)
    _test_api_csrf_and_batch(td)
    _test_stretch_splat(td)
    studio.engine.close()
    _TMP.cleanup()
    print("TEST_APP OK")


if __name__ == "__main__":
    main()
