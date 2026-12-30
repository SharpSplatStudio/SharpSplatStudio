import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";
import { SparkRenderer, SplatMesh, transcodeSpz } from "@sparkjsdev/spark";
import { createBackdrop } from "./backdrop.js";
import { applyDomTranslations, getLang, getLocale, setLang, t, translateBackendText } from "./i18n.js";

const $ = (s) => document.querySelector(s);
const canvas = $("#canvas");

// ---------------------------------------------------------------------------
// 3D Viewer
// ---------------------------------------------------------------------------
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 2000); // driven by user controls
const eye = camera.clone(); // rendered camera: smoothly tracks `camera` so motion eases in/out
const spark = new SparkRenderer({ renderer, accumExtSplats: true, covSplats: true }); // covSplats enables Z depth stretch
scene.add(spark);
const backdrop = createBackdrop(scene);
const controls = new OrbitControls(camera, canvas);
controls.enablePan = false;
controls.zoomSpeed = 0.6;
controls.mouseButtons.MIDDLE = -1; // middle-button orbit handled manually below
canvas.addEventListener("mousedown", (ev) => { if (ev.button === 1) ev.preventDefault(); });

let mesh = null;
let current = null;         // entry currently shown in the viewer
let animating = true;
let preview = null;         // {motion, start, dur, strength}
let renderUntil = performance.now() + 300;
const requestFrame = (ms = 300) => { renderUntil = Math.max(renderUntil, performance.now() + ms); };
controls.addEventListener("change", () => requestFrame(300));
document.addEventListener("visibilitychange", () => { if (!document.hidden) requestFrame(300); });
const focus = new THREE.Vector3();
// WASD / arrows translate, Space / Alt fly vertically, Q/E roll horizon: [strafe, forward, roll, vertical]
const moveKeys = {
  KeyW: [0, 1, 0], ArrowUp: [0, 1, 0], KeyS: [0, -1, 0], ArrowDown: [0, -1, 0],
  KeyA: [-1, 0, 0], ArrowLeft: [-1, 0, 0], KeyD: [1, 0, 0], ArrowRight: [1, 0, 0],
  KeyQ: [0, 0, 1], KeyE: [0, 0, -1],
  Space: [0, 0, 0, 1], AltLeft: [0, 0, 0, -1], AltRight: [0, 0, 0, -1],
};
const pressed = new Set();
const fwdVec = new THREE.Vector3(), sideVec = new THREE.Vector3();
let rollAngle = 0; // radians around view axis to level horizon
let fastMove = false; // Shift held: 3x speed
let lastTime = 0;

const SMOOTHING = 0.12; // seconds to cover 2/3 of remaining delta (refresh-rate independent)
const targetQuat = new THREE.Quaternion(), rollQuat = new THREE.Quaternion(), axisZ = new THREE.Vector3(0, 0, 1);
function smoothFollow(dt) { // dt = Infinity snaps immediately
  targetQuat.copy(camera.quaternion).multiply(rollQuat.setFromAxisAngle(axisZ, rollAngle));
  const arrived = eye.position.distanceTo(camera.position) < 1e-4 * (current?.depth_focus || 1) && eye.quaternion.angleTo(targetQuat) < 1e-4;
  const a = arrived ? 1 : 1 - Math.exp(-dt / SMOOTHING);
  eye.position.lerp(camera.position, a);
  eye.quaternion.slerp(targetQuat, a);
  for (const k of ["fov", "aspect", "near", "far"]) eye[k] = camera[k];
  eye.updateProjectionMatrix();
  if (!arrived) requestFrame(300);
}

function resizeViewer() {
  if (!animating) return;
  const r = canvas.parentElement.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / Math.max(1, r.height);
  camera.updateProjectionMatrix();
  requestFrame(300);
}
new ResizeObserver(resizeViewer).observe(canvas.parentElement);

// Depth-of-field blur: render sharp pass + signed CoC depth map, then 96-sample Vogel disk gather (fixed GPU cost).
const MAX_BLUR_RADIUS = 0.035; // disk radius as fraction of image height
const focusPoint = new THREE.Vector3(), inView = new THREE.Vector3(), bufSize = new THREE.Vector2();
let blurAmount = 0;
const sharpRT = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: false, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
const cocRT = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: false, type: THREE.HalfFloatType });
spark.uniforms.focusDist = { value: 0 }; // > 0 renders signed CoC (1 - focusDist / depth) instead of color
spark.material.fragmentShader = spark.material.fragmentShader
  .replace("uniform bool encodeLinear;", "uniform bool encodeLinear;\nuniform float focusDist;")
  .replace("if (encodeLinear)", "if (focusDist > 0.) rgba.rgb = vec3(clamp(1. - focusDist * (far + near - vNdc.z * (far - near)) / (2. * far * near), -1., 1.));\nif (encodeLinear)");
const origBeforeRender = spark.onBeforeRender;
spark.onBeforeRender = (...args) => {
  origBeforeRender.apply(spark, args);
  spark.uniforms.encodeLinear.value = false;
};
const dofQuad = new FullScreenQuad(new THREE.ShaderMaterial({
  uniforms: { sharpTex: { value: sharpRT.texture }, cocTex: { value: cocRT.texture }, radius: { value: 0 }, px: { value: new THREE.Vector2() } },
  depthTest: false, depthWrite: false,
  vertexShader: "varying vec2 u; void main() { u = uv; gl_Position = vec4(position.xy, 0., 1.); }",
  fragmentShader: `
    uniform sampler2D sharpTex, cocTex; uniform float radius; uniform vec2 px; varying vec2 u;
    void main() {
      float c = texture2D(cocTex, u).r, n = 1.;
      vec3 acc = texture2D(sharpTex, u).rgb;
      float mip = max(0., log2(radius * .18));
      for (float i = .5; i < 96.; i++) {
        float d = sqrt(i / 96.) * radius, g = i * 2.39996;
        vec2 v = u + vec2(cos(g), sin(g)) * d * px;
        float m = texture2D(cocTex, v).r, t = abs(m) * radius;
        if (m > c) t = min(t, abs(c) * radius * 2.);
        float p = smoothstep(d - .5, d + .5, t);
        acc += mix(acc / n, textureLod(sharpTex, v, min(mip, t * .18)).rgb, p);
        n++;
      }
      gl_FragColor = vec4(acc / n, 1.);
    }`,
}));
function drawScene(cam) {
  if (!blurAmount) { renderer.render(scene, cam); return; }
  cam.updateMatrixWorld();
  const d = current?.is_sphere ? focusPoint.distanceTo(cam.position) : -inView.copy(focusPoint).applyMatrix4(cam.matrixWorldInverse).z;
  const { x, y } = renderer.getDrawingBufferSize(bufSize);
  sharpRT.setSize(x, y);
  cocRT.setSize(x, y);
  renderer.setRenderTarget(sharpRT);
  renderer.render(scene, cam);
  spark.uniforms.focusDist.value = Math.max(cam.near, d);
  renderer.setClearColor(0xffffff, 1);
  renderer.setRenderTarget(cocRT);
  const hadBackdrop = backdrop.mesh.visible;
  backdrop.mesh.visible = false;
  renderer.render(scene, cam);
  backdrop.mesh.visible = hadBackdrop;
  renderer.setClearColor(0x000000, 1);
  spark.uniforms.focusDist.value = 0;
  dofQuad.material.uniforms.radius.value = blurAmount * MAX_BLUR_RADIUS * y;
  dofQuad.material.uniforms.px.value.set(1 / x, 1 / y);
  renderer.setRenderTarget(null);
  dofQuad.render(renderer);
}
// Two passes ensure Spark finishes sorting splats for this camera pose before capture.
async function drawExact(cam) {
  for (let i = 0; i < 2; i++) {
    cam.updateMatrixWorld();
    await spark.update({ scene, camera: cam });
    drawScene(cam);
  }
}

// Cap GPU duty cycle at 85 % (matching engine.py) using WebGL2 disjoint timer queries.
const GPU_DUTY = 0.85;
const gl = renderer.getContext(), timerExt = gl.getExtension("EXT_disjoint_timer_query_webgl2");
let timerQuery = null, lastDraw = 0, drawCost = timerExt ? 0 : 14;
function drawThrottled(cam, t) {
  if (timerQuery && gl.getQueryParameter(timerQuery, gl.QUERY_RESULT_AVAILABLE)) {
    if (!gl.getParameter(timerExt.GPU_DISJOINT_EXT)) drawCost = gl.getQueryParameter(timerQuery, gl.QUERY_RESULT) / 1e6;
    gl.deleteQuery(timerQuery);
    timerQuery = null;
  }
  if (t - lastDraw < drawCost / GPU_DUTY) return;
  lastDraw = t;
  const measure = timerExt && !timerQuery;
  if (measure) gl.beginQuery(timerExt.TIME_ELAPSED_EXT, timerQuery = gl.createQuery());
  drawScene(cam);
  if (measure) gl.endQuery(timerExt.TIME_ELAPSED_EXT);
}
const gpuCooldown = (since) => new Promise((r) => setTimeout(r, (performance.now() - since) * (1 / GPU_DUTY - 1)));

renderer.setAnimationLoop((t) => {
  const dt = Math.min(0.1, (t - lastTime) / 1000);
  lastTime = t;
  if (!animating || document.hidden) return;
  if (preview && current) {
    const s = (t - preview.start) / 1000;
    const p = preview.motion === "ab" && !isLoop() ? Math.min(1, s % (preview.dur + 1) / preview.dur) : (s / preview.dur) % 1;
    placeCamera(cameraPath(preview.motion, p, current, preview.strength));
    drawThrottled(camera, t);
    return;
  }
  applyKeyboardMove(dt);
  if (controls.update() || pressed.size || orbitDrag) requestFrame(300);
  smoothFollow(dt);
  if (performance.now() > renderUntil) return;
  drawThrottled(eye, t);
});

function applyKeyboardMove(dt) {
  if (!pressed.size || !current) return;
  let x = 0, z = 0, r = 0, y = 0;
  for (const k of pressed) { x += moveKeys[k][0]; z += moveKeys[k][1]; r += moveKeys[k][2]; y += moveKeys[k][3] ?? 0; }
  rollAngle += r * 0.2 * dt;
  if (!x && !z && !y) return;
  camera.getWorldDirection(fwdVec);
  sideVec.crossVectors(fwdVec, camera.up).normalize();
  const speed = 0.25 * Math.min(current.depth_focus, 2 * current.depth_min) * (fastMove ? 3 : 1);
  fwdVec.multiplyScalar(z).addScaledVector(sideVec, x).addScaledVector(axisY, y).normalize().multiplyScalar(speed * dt);
  camera.position.add(fwdVec);
  controls.target.add(fwdVec);
}

// Middle mouse button: orbit around the 3D point under the cursor (Blender-style).
const raycaster = new THREE.Raycaster();
const axisY = new THREE.Vector3(0, 1, 0);
const yawQuat = new THREE.Quaternion(), pitchQuat = new THREE.Quaternion();
const ORBIT_SENS = 0.0018;
let orbitDrag = null;
function hitPoint(ev) {
  const r = canvas.getBoundingClientRect();
  raycaster.setFromCamera(new THREE.Vector2((ev.clientX - r.left) / r.width * 2 - 1, -(ev.clientY - r.top) / r.height * 2 + 1), eye);
  return mesh ? raycaster.intersectObject(mesh, false)[0]?.point : undefined;
}
canvas.addEventListener("pointerdown", (ev) => {
  if (ev.button !== 1 || !current || preview || current.is_sphere || !$("#chk-free").checked) return;
  const pivot = (hitPoint(ev) ?? controls.target).clone();
  const damping = Math.min(1, 2 * current.depth_focus / pivot.distanceTo(camera.position));
  orbitDrag = { pivot, sens: ORBIT_SENS * damping, x: ev.clientX, y: ev.clientY };
  canvas.setPointerCapture(ev.pointerId);
});

// Street View FOV wheel zoom in 360° mode (keeps camera eye pivot intact).
canvas.addEventListener("wheel", (ev) => {
  if (!current?.is_sphere || exporting || preview) return;
  ev.preventDefault();
  camera.fov = THREE.MathUtils.clamp(camera.fov + Math.sign(ev.deltaY) * 4, 25, 110);
  camera.updateProjectionMatrix();
  eye.fov = camera.fov;
  eye.updateProjectionMatrix();
  requestFrame(300);
}, { passive: false });
canvas.addEventListener("pointermove", (ev) => {
  if (!orbitDrag) return;
  const dx = ev.clientX - orbitDrag.x, dy = ev.clientY - orbitDrag.y;
  orbitDrag.x = ev.clientX; orbitDrag.y = ev.clientY;
  camera.getWorldDirection(fwdVec);
  sideVec.crossVectors(fwdVec, axisY).normalize();
  let p = -dy * orbitDrag.sens;
  if ((fwdVec.y > 0.97 && p > 0) || (fwdVec.y < -0.97 && p < 0)) p = 0;
  yawQuat.setFromAxisAngle(axisY, -dx * orbitDrag.sens).multiply(pitchQuat.setFromAxisAngle(sideVec, p));
  for (const v of [camera.position, controls.target]) v.sub(orbitDrag.pivot).applyQuaternion(yawQuat).add(orbitDrag.pivot);
  requestFrame(300);
});
const endOrbit = () => { orbitDrag = null; };
canvas.addEventListener("pointerup", endOrbit);
canvas.addEventListener("pointercancel", endOrbit);

// When blur panel is open, clicking focuses depth-of-field on the clicked 3D point.
let clickStart = null;
canvas.addEventListener("pointerdown", (ev) => { clickStart = ev.button === 0 ? [ev.clientX, ev.clientY] : null; });
canvas.addEventListener("pointerup", (ev) => {
  if (!clickStart || !mesh || !blurPanel.matches(":popover-open") || Math.hypot(ev.clientX - clickStart[0], ev.clientY - clickStart[1]) > 4) return;
  const pt = hitPoint(ev);
  if (!pt) return;
  focusPoint.copy(pt);
  if (!blurAmount) setBlur(50);
  requestFrame(300);
});

function applyLimits(free) {
  const isSphere = !!current?.is_sphere;
  if (isSphere) {
    // Street View look-around: rotate around the camera's own eye; wheel zooms FOV.
    controls.rotateSpeed = -0.55;
    controls.enableZoom = false;
    controls.enablePan = false;
    controls.minAzimuthAngle = -Infinity;
    controls.maxAzimuthAngle = Infinity;
    controls.minPolarAngle = 0.05;
    controls.maxPolarAngle = Math.PI - 0.05;
    controls.minDistance = 0.05;
    controls.maxDistance = 0.05;
    return;
  }
  controls.rotateSpeed = 0.2;
  controls.enableZoom = true;
  if (free) {
    controls.minAzimuthAngle = -Infinity;
    controls.maxAzimuthAngle = Infinity;
    controls.minPolarAngle = 0.05;
    controls.maxPolarAngle = Math.PI - 0.05;
    controls.minDistance = 0.01;
    controls.maxDistance = 1000;
    controls.enablePan = true;
  } else {
    controls.minAzimuthAngle = -0.3;
    controls.maxAzimuthAngle = 0.3;
    controls.minPolarAngle = Math.PI / 2 - 0.22;
    controls.maxPolarAngle = Math.PI / 2 + 0.22;
    const d = focus.length() || 1;
    controls.minDistance = d * 0.5;
    controls.maxDistance = d * 1.15;
    controls.enablePan = false;
  }
}

function setLens(e) {
  const f = e.focal_px || e.width;
  camera.fov = e.is_sphere ? 72 : THREE.MathUtils.radToDeg(2 * Math.atan(e.height / 2 / f));
  camera.near = Math.max(0.01, (e.depth_min || 1) * 0.05);
  camera.far = Math.max(100, (e.depth_max || 10) * 4);
  camera.updateProjectionMatrix();
  backdrop.setLens(e);
}

function resetView(e, smooth = false) {
  setLens(e);
  focus.set(0, 0, e.is_sphere ? -0.05 : -(e.depth_focus || 2));
  camera.position.set(0, 0, 0);
  camera.up.set(0, 1, 0);
  controls.target.copy(focus);
  camera.lookAt(focus);
  applyLimits($("#chk-free").checked);
  controls.update();
  if (!smooth) smoothFollow(Infinity);
  requestFrame(400);
}

// Stretch open scene along Z view axis, scaling camera focal and target distances in lockstep.
function stretchDepth(k) {
  const r = k / current.depth;
  for (const field of ["focal_px", "depth_min", "depth_focus", "depth_max"]) current[field] *= r;
  current.depth = k;
  mesh.scale.z = k;
  const pairs = [[controls.target, camera.position, eye.position], ...Object.values(abViews).filter(Boolean).map((v) => [v.lookAt, v.eye])];
  for (const [target, ...eyes] of pairs) {
    for (const o of eyes) o.sub(target).multiplyScalar(r);
    target.z *= r;
    for (const o of eyes) o.add(target);
  }
  focus.z *= r;
  focusPoint.z *= r;
  setLens(current);
  applyLimits($("#chk-free").checked);
  requestFrame(300);
}

const infoName = $("#info-name");
function renderSceneTitle(e) {
  infoName.textContent = e.name;
  $("#scene-info").title = origNameHint(e);
}
const origNameHint = (e) => (e.original_name && e.original_name !== e.name ? t("orig_name", { name: e.original_name }) : "");

function renderSceneMeta(e) {
  if (!e) return;
  const loc = getLocale();
  const meta = [];
  if (e.is_sphere) {
    const al = { da360: "DA360", overlap: t("align_overlap"), none: t("align_none") }[e.settings_360?.alignment] || "";
    meta.push(al ? `360° · ${al}` : "360°");
  } else {
    if (e.stitch_files?.length > 1) meta.push(t("stitch_badge", { n: e.stitch_files.length }));
    if (e.focal_source === "geocalib" && e.focal_35mm) {
      meta.push(`${e.focal_35mm.toLocaleString(loc, { maximumFractionDigits: 1 })} mm (est.)`);
    }
  }
  if (e.width) meta.push(`${e.width} × ${e.height}`);
  if (e.n_gaussians) meta.push(`${(e.n_gaussians / 1e6).toLocaleString(loc, { minimumFractionDigits: 2, maximumFractionDigits: 2 })} M splats`);
  if (e.seconds) meta.push(`${e.seconds.toLocaleString(loc)} s`);
  $("#info-meta").textContent = meta.join(" · ");
}

let comparingPrev = false;
function updateCompareBtn() {
  const show = !!current?.has_prev;
  $("#btn-compare").classList.toggle("hidden", !show);
  $("#btn-compare").classList.toggle("active-cmp", show && comparingPrev);
  $("#compare-label").textContent = comparingPrev ? t("compare_after") : t("compare_before");
}

async function swapSplatFile(filename) {
  if (!current) return;
  const id = current.id;
  const m = new SplatMesh({ url: `/library/${id}/${filename}?v=${Date.now()}`, extSplats: true, covSplats: true });
  m.quaternion.set(1, 0, 0, 0);
  m.scale.z = current.depth;
  try {
    await m.initialized;
    if (!current || current.id !== id) { m.dispose?.(); return; }
    if (mesh) { scene.remove(mesh); mesh.dispose?.(); }
    scene.add(m);
    mesh = m;
    requestFrame(400);
  } catch (err) {
    m.dispose?.();
    showToast(t("splat_open_err"), true);
  }
}

$("#btn-compare").onclick = () => {
  if (!current?.has_prev || exporting) return;
  comparingPrev = !comparingPrev;
  updateCompareBtn();
  swapSplatFile(comparingPrev ? "splat_prev.spz" : (current.splat || "splat.spz"));
};

async function showScene(e) {
  setPreview(null);
  comparingPrev = false;
  current = {
    ...e, depth: 1, focal_px: e.focal_px || e.width,
    depth_min: e.depth_min || 1, depth_focus: e.depth_focus || 2, depth_max: e.depth_max || 10,
  };
  rollAngle = 0;
  $("#empty-state").classList.add("hidden");
  $("#scene-info").classList.remove("hidden");
  setDockMode(dockMode);
  renderSceneTitle(e);
  renderSceneMeta(e);
  updateCompareBtn();
  if (document.body.classList.contains("show-info")) loadSceneInfo(e.id);
  $("#focal-warn").classList.toggle("hidden", e.focal_source !== "no_exif");
  updateSelectionUI();

  if (mesh) {
    scene.remove(mesh);
    mesh.dispose?.();
    mesh = null;
  }
  $("#loading-overlay").classList.remove("hidden");
  $("#loading-overlay .spinner").classList.remove("hidden");
  $("#loading-text").textContent = t("loading_scene");
  const splatFile = e.splat || "splat.ply";
  const m = new SplatMesh({
    url: `/library/${e.id}/${splatFile}?v=${Date.now()}`,
    extSplats: true, covSplats: true,
    onProgress: (ev) => {
      if (mesh === m && ev.total) $("#loading-text").textContent = t("loading_scene_pct", { pct: Math.round((ev.loaded / ev.total) * 100) });
    },
  });
  m.quaternion.set(1, 0, 0, 0);
  scene.add(m);
  mesh = m;
  resetView(current);
  stretchDepth(e.depth);
  focusPoint.set(0, 0, -current.depth_focus);
  setBlur(0);
  abViews.a = abViews.b = null;
  renderAB();
  for (const sel of ["#field-depth", "#field-backdrop", "#btn-enhance"]) $(sel).classList.toggle("hidden", e.is_sphere);
  $("#btn-settings360").classList.toggle("hidden", !e.is_sphere);
  const ps = e.settings_photo || {};
  $("#btn-enhance").classList.toggle("active-fx", !e.is_sphere && (!!ps.clean_edges || (ps.enhance && ps.enhance !== "none") || (ps.deblur && ps.deblur !== "none")));
  backdrop.load(e.is_sphere ? null : `/api/backdrop/${e.id}`, () => requestFrame(300));
  updateBackdropVisibility();
  depthSlider.value = Math.round(100 * Math.log(e.depth) / Math.log(DEPTH_MAX));
  updateRangeFill(depthSlider);
  try {
    await m.initialized;
    if (mesh !== m) { m.dispose?.(); return; }
    requestFrame(500);
  } catch (err) {
    if (mesh !== m) { m.dispose?.(); return; }
    console.error(err);
    showToast(t("splat_open_err"), true);
  }
  if (mesh === m) $("#loading-overlay").classList.add("hidden");
}

function hideViewer() {
  if (exporting) return;
  current = null;
  comparingPrev = false;
  updateCompareBtn();
  if (document.body.classList.contains("show-info")) renderInfoSidebar(null);
  backdrop.load(null);
  updateBackdropVisibility();
  setPreview(null);
  if (mesh) { scene.remove(mesh); mesh.dispose?.(); mesh = null; }
  renderer.render(scene, camera);
  requestFrame(200);
  $("#empty-state").classList.remove("hidden");
  $("#scene-info").classList.add("hidden");
  setDockMode(dockMode === "video" || dockMode === "settings360" ? "normal" : dockMode);
  $("#loading-overlay").classList.add("hidden");
}

// ---------------------------------------------------------------------------
// Camera trajectories
// ---------------------------------------------------------------------------
function cameraPath(motion, t, e, strength = 1) {
  const dmin = e.depth_min || 1;
  if (motion === "ab") {
    if (isLoop()) t = 1 - Math.abs(2 * t - 1);
    const u = t * t * (3 - 2 * t), { a, b } = abViews;
    return { eye: a.eye.clone().lerp(b.eye, u), quat: quatOfView(a).slerp(quatOfView(b), u) };
  }
  if (e.is_sphere) {
    const r = 0.1 * dmin * strength;
    const s = Math.sin(2 * Math.PI * t), c = Math.cos(2 * Math.PI * t);
    if (motion === "orbit") {
      const a = 2 * Math.PI * t;
      return { eye: new THREE.Vector3(r * Math.sin(a), 0, -r * Math.cos(a)), lookAt: new THREE.Vector3(Math.sin(a) * 10, 0, -Math.cos(a) * 10) };
    }
    if (motion === "pan") {
      const a = (0.5 - 0.5 * Math.cos(Math.PI * t) - 0.5) * 2.2 * Math.min(1.5, strength);
      return { eye: new THREE.Vector3(r * Math.sin(a), 0, 0), lookAt: new THREE.Vector3(Math.sin(a) * 10, 0, -Math.cos(a) * 10) };
    }
    if (motion === "circle") {
      return { eye: new THREE.Vector3(r * 1.4 * s, r * 0.5 * (c - 1), -r * 1.4 * (1 - c)), lookAt: new THREE.Vector3(0, 0, -10) };
    }
    const a = 0.5 * Math.sin(2 * Math.PI * t) * Math.min(1.5, strength);
    return { eye: new THREE.Vector3(r * s, r * 0.4 * Math.sin(4 * Math.PI * t), 0), lookAt: new THREE.Vector3(Math.sin(a) * 10, 0, -Math.cos(a) * 10) };
  }
  const f = e.focal_px || e.width;
  const diag = Math.hypot(e.width / f, e.height / f);
  const lat = 0.08 * diag * dmin * strength;
  const zoom = 0.15 * dmin * strength;
  const s = Math.sin(2 * Math.PI * t), c = Math.cos(2 * Math.PI * t);
  let x = 0, y = 0, z = 0;
  if (motion === "orbit") { x = lat * s; z = zoom * (1 - c) / 2; }
  else if (motion === "pan") { const u = 0.5 - 0.5 * Math.cos(Math.PI * t); x = lat * (2 * u - 1); }
  else if (motion === "circle") { x = lat * s; y = lat * (c - 1) * 0.6; }
  else if (motion === "sway") {
    if (t < 0.5) x = lat * Math.sin(4 * Math.PI * t);
    else y = lat * 0.7 * Math.sin(4 * Math.PI * (t - 0.5));
  }
  return new THREE.Vector3(x, -y, -z);
}

const abViews = { a: null, b: null };
const quatOfView = (v) => new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().lookAt(v.eye, v.lookAt, axisY))
  .multiply(new THREE.Quaternion().setFromAxisAngle(axisZ, v.roll));

function placeCamera(pose) {
  const pos = pose.eye ?? pose;
  if (pose.quat) {
    camera.position.copy(pos);
    camera.quaternion.copy(pose.quat);
    return;
  }
  const lookAt = pose.lookAt ?? focus;
  camera.position.copy(pos);
  camera.up.set(0, 1, 0);
  camera.lookAt(lookAt);
  camera.rotateZ(rollAngle);
}

// ---------------------------------------------------------------------------
// API & notifications
// ---------------------------------------------------------------------------
async function api(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let msg = `Error ${r.status}`;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(translateBackendText(msg));
  }
  return r.json();
}

let toastTimer = null;
function showToast(text, isError = false) {
  const el = $("#toast");
  el.textContent = text;
  el.classList.toggle("error", isError);
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), isError ? 7000 : 3500);
}

// ---------------------------------------------------------------------------
// Engine status & library state
// ---------------------------------------------------------------------------
let entries = [];
let folders = [];
let appMode = location.hash === "#360" ? "360" : "normal"; // normal (Photos, default) | 360
const is360Mode = () => appMode === "360";
const modeEntries = () => entries.filter((e) => (is360Mode() ? e.is_sphere : !e.is_sphere));
let activeFolder = localStorage.getItem("folder") ?? "*"; // "*" all, "" unfiled, or folder name
let editingName = false;
const visibleEntries = () => (activeFolder === "*" ? modeEntries() : modeEntries().filter((e) => e.folder === activeFolder));
let selectedId = null;
let checkedIds = new Set();
let rangeAnchor = null;
let lastStatus = null;
let validExts = null;
let chosenEngine = null;
let engineSig = "";

function fmtEta(sec) {
  if (sec == null || !Number.isFinite(sec) || sec < 0) return "";
  if (sec === 0) return t("almost_done");
  const s = Math.max(1, Math.round(sec));
  if (s < 60) return `~${s} s`;
  const m = Math.floor(s / 60), rem = s % 60;
  return rem ? `~${m} min ${rem} s` : `~${m} min`;
}

function renderEngineStatus(s) {
  if (!s) return;
  const el = $("#engine-status");
  const ready = s.status === "ready";
  const detail = translateBackendText(s.detail);
  const busyText = detail && s.detail !== s.notice ? detail : t("processing");
  const etaStr = fmtEta(s.queued ? s.eta_total : s.eta);
  const txt = !ready
    ? detail || t("starting")
    : !s.current
      ? t("ready_gpu", { gpu: s.gpu })
      : [busyText, etaStr, s.queued ? t("queued_count", { n: s.queued }) : ""].filter(Boolean).join(" · ");
  el.className = `status ${s.status === "error" ? "error" : ready && !s.current ? "" : "busy"}`;
  el.title = [s.gpu, detail, s.mock ? "" : t("engine_status_tip")].filter(Boolean).join("\n");
  el.innerHTML = `<i></i><span>${escHtml(txt)}</span>`;
}

const fmtDate = (ts, opts = { day: "numeric", month: "short" }) => new Date(ts * 1000).toLocaleString(getLocale(), opts);

function renderList() {
  const list = $("#scene-list");
  const vis = visibleEntries();
  if (!vis.length) {
    list.innerHTML = `<div class="empty-list">${modeEntries().length
      ? t("empty_folder")
      : is360Mode()
        ? t("empty_360_list")
        : t("empty_photos_list")}</div>`;
    return;
  }
  list.innerHTML = "";
  for (const e of vis) {
    const card = document.createElement("div");
    card.className = "card" + (checkedIds.has(e.id) ? " sel" : "");
    card.dataset.id = e.id;
    card.draggable = true;
    card.title = [e.name, origNameHint(e), fmtDate(e.created, { dateStyle: "long", timeStyle: "short" })].filter(Boolean).join("\n");
    const vidLabel = e.videos?.length ? `${e.videos.length} ${e.videos.length > 1 ? t("video_plural") : t("video_singular")}` : "";
    let sub = [fmtDate(e.created), activeFolder === "*" && e.folder, vidLabel].filter(Boolean).map(escHtml).join(" · ");
    if (e.status === "queued") sub = t("queued");
    else if (e.status === "processing") sub = `<span class="amber">${t("processing")}</span>`;
    else if (e.status === "error") sub = `<span class="err" title="${escHtml(translateBackendText(e.error))}">Error</span><button type="button" data-retry="${e.id}">${t("retry")}</button><button type="button" data-remove="${e.id}">${t("remove")}</button>`;
    card.innerHTML = `<img src="/library/${e.id}/thumb.jpg" alt="" loading="lazy" draggable="false" onerror="this.onerror=null;this.src='data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22/>'">
      <div class="txt"><span class="name truncate">${escHtml(e.name)}</span><span class="sub truncate">${sub}</span></div>`;
    list.appendChild(card);
  }
}

function updateSelectionUI() {
  document.querySelectorAll(".card").forEach((c) => c.classList.toggle("sel", checkedIds.has(c.dataset.id)));
  const n = idsToDelete().length;
  $("#delete-count").textContent = n > 1 ? n : "";
  $("#btn-delete").ariaLabel = n > 1 ? t("delete_n_scenes", { n }) : t("delete_from_lib");
  $("#btn-delete").title = t("delete_tip", { label: $("#btn-delete").ariaLabel });
  cancelConfirm();
}

function selectSingle(id) {
  checkedIds = new Set([id]);
  rangeAnchor = id;
  if (dockMode === "saved") setDockMode("normal");
  openScene(id);
}

// Mouse wheel over the library list steps through scenes (debounced so fast scrolling stays smooth).
let wheelOpenTimer = null;
let lastWheelStep = 0;
$("#scene-list").addEventListener("wheel", (ev) => {
  if (exporting || editingName || !ev.deltaY) return;
  const vis = visibleEntries();
  if (vis.length < 2) return;
  ev.preventDefault();
  const now = performance.now();
  if (now - lastWheelStep < 70) return;
  lastWheelStep = now;
  const idx = vis.findIndex((e) => e.id === selectedId);
  const nextIdx = idx < 0 ? 0 : Math.min(vis.length - 1, Math.max(0, idx + Math.sign(ev.deltaY)));
  if (nextIdx === idx) return;
  const next = vis[nextIdx];
  selectedId = next.id;
  checkedIds = new Set([next.id]);
  rangeAnchor = next.id;
  updateSelectionUI();
  document.querySelector(`.card[data-id="${CSS.escape(next.id)}"]`)?.scrollIntoView({ block: "nearest" });
  clearTimeout(wheelOpenTimer);
  wheelOpenTimer = setTimeout(() => { if (selectedId === next.id) openScene(next.id); }, 140);
}, { passive: false });

function idsToDelete() {
  return checkedIds.size ? [...checkedIds] : (current ? [current.id] : []);
}

function escHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

$("#scene-list").addEventListener("click", async (ev) => {
  const retryBtn = ev.target.closest("[data-retry]");
  if (retryBtn) {
    ev.stopPropagation();
    try { await api(`/api/retry/${retryBtn.dataset.retry}`, { method: "POST" }); } catch (err) { showToast(err.message, true); }
    refresh();
    return;
  }
  const rmBtn = ev.target.closest("[data-remove]");
  if (rmBtn) {
    ev.stopPropagation();
    try {
      await api(`/api/library/${rmBtn.dataset.remove}`, { method: "DELETE" });
      if (selectedId === rmBtn.dataset.remove) { selectedId = null; hideViewer(); }
    } catch (err) { showToast(err.message, true); }
    refresh();
    return;
  }
  const card = ev.target.closest(".card");
  if (!card) return;
  const id = card.dataset.id;
  if (ev.shiftKey && rangeAnchor) {
    const ids = visibleEntries().map((e) => e.id);
    const [a, b] = [ids.indexOf(rangeAnchor), ids.indexOf(id)].sort((x, y) => x - y);
    if (a >= 0) ids.slice(a, b + 1).forEach((x) => checkedIds.add(x));
    updateSelectionUI();
  } else if (ev.ctrlKey || ev.metaKey) {
    if (!checkedIds.size && selectedId) checkedIds.add(selectedId);
    checkedIds.has(id) ? checkedIds.delete(id) : checkedIds.add(id);
    rangeAnchor = id;
    updateSelectionUI();
  } else selectSingle(id);
});

function openScene(id) {
  selectedId = id;
  updateSelectionUI();
  const e = entries.find((x) => x.id === id);
  if (!e || exporting) return;
  if (e.status === "ready") showScene(e);
  else {
    hideViewer();
    $("#empty-state").classList.add("hidden");
    $("#loading-overlay").classList.remove("hidden");
    const etaCur = lastStatus?.current === e.id ? fmtEta(lastStatus.eta) : "";
    $("#loading-text").textContent = e.status === "error" ? `Error: ${translateBackendText(e.error)}` : (etaCur ? `${t("generating_3d")} (${etaCur})` : t("generating_3d"));
    $("#loading-overlay .spinner").classList.toggle("hidden", e.status === "error");
  }
}

let listSig = "";
let lastLibV = null;
let lastEngineNotice = "";
let refreshing = false;
async function refresh() {
  if (refreshing) return;
  refreshing = true;
  try {
    const s = await api("/api/status");
    renderEngineStatus(s);
    lastStatus = s;
    if (s.current && s.current === selectedId && !$("#loading-overlay").classList.contains("hidden")) {
      const etaCur = fmtEta(s.eta);
      const det = translateBackendText(s.detail);
      const label = det && s.detail !== s.notice ? det : t("generating_3d");
      $("#loading-text").textContent = etaCur ? `${label} (${etaCur})` : label;
    }
    for (const sel of ["#btn-spx", "#btn-sog"]) $(sel).classList.toggle("hidden", !s.gsbox);
    if (!validExts && Array.isArray(s.extensions) && s.extensions.length) {
      validExts = new Set(s.extensions.map((x) => x.toLowerCase()));
      const acc = ["image/*", ...s.extensions].join(",");
      $("#file-picker").accept = acc;
      $("#stitch-picker").accept = acc;
    }
    if (s.notice && s.notice !== lastEngineNotice) showToast(translateBackendText(s.notice), true);
    lastEngineNotice = s.notice;
    if (!$("#engine-modal").classList.contains("hidden")) renderEngineModal();
    if (editingName || (s.lib_v != null && s.lib_v === lastLibV && listSig)) return;
    const [list, flds] = await Promise.all([api("/api/library"), api("/api/folders")]);
    lastLibV = s.lib_v ?? null;
    const nextSig = JSON.stringify([flds, list.map((e) => [e.id, e.status, e.videos?.length, e.folder, e.is_sphere, e.seconds, e.n_gaussians, e.has_da360_map, e.has_prev, e.settings_360, e.settings_photo])]);
    if (nextSig !== listSig && !editingName) {
      const entryKey = (e) => JSON.stringify([e.status, e.seconds, e.n_gaussians, e.has_prev, e.settings_360, e.settings_photo]);
      const prev = new Map(entries.map((e) => [e.id, entryKey(e)]));
      listSig = nextSig;
      entries = list;
      folders = flds;
      if (activeFolder !== "*" && activeFolder !== "" && !folders.includes(activeFolder)) activeFolder = "*";
      const vis = new Set(visibleEntries().map((e) => e.id));
      for (const id of checkedIds) if (!vis.has(id)) checkedIds.delete(id);
      renderFolders();
      renderList();
      updateSelectionUI();
      const sel = entries.find((e) => e.id === selectedId);
      if (sel && entryKey(sel) !== prev.get(sel.id)) openScene(sel.id);
      if (selectedId && !sel) { selectedId = null; hideViewer(); }
    }
  } catch (err) {
    console.warn(err);
  } finally {
    refreshing = false;
  }
}
setInterval(refresh, 1200);
refresh().then(() => {
  const first = visibleEntries().find((e) => e.status === "ready");
  if (first && !selectedId) selectSingle(first.id);
});

// ---------------------------------------------------------------------------
// Folders (real subfolders in library/)
// ---------------------------------------------------------------------------
const svgIcon = (d) => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${d}"/></svg>`;
const FOLDER_ICON = svgIcon("M3.5 7A1.5 1.5 0 0 1 5 5.5h4.3l2 2H19A1.5 1.5 0 0 1 20.5 9v8.5A1.5 1.5 0 0 1 19 19H5a1.5 1.5 0 0 1-1.5-1.5z");
const MIME_SCENES = "application/x-sharpsplat-scenes";

function renderFolders() {
  const count = (f) => modeEntries().filter((e) => f === "*" || e.folder === f).length || "";
  const rows = folders.length ? [["*", t("all_folders")], ["", t("unfiled")], ...folders.map((f) => [f, f])] : [];
  $("#folders").innerHTML = rows.map(([k, label]) => `
    <div class="folder-row${k === activeFolder ? " sel" : ""}" data-folder="${escHtml(k)}"${k === "*" ? "" : " data-drop"}>
      ${FOLDER_ICON}<span class="name truncate">${escHtml(label)}</span><span class="count">${count(k)}</span>
      ${folders.includes(k) ? `<button class="mini" data-rename-folder title="${escHtml(t("rename"))}">${svgIcon("M4.5 19.5l1-4L16 5l3 3L8.5 18.5zM13.5 7.5l3 3")}</button><button class="mini" data-delete-folder title="${escHtml(t("delete_empty_folder"))}">${svgIcon("M6 6l12 12M18 6 6 18")}</button>` : ""}
    </div>`).join("");
}

function switchFolder(k) {
  activeFolder = k;
  localStorage.setItem("folder", k);
  checkedIds.clear();
  renderFolders();
  renderList();
  if (!visibleEntries().some((e) => e.id === selectedId)) {
    const first = visibleEntries().find((e) => e.status === "ready") ?? visibleEntries()[0];
    if (first) selectSingle(first.id); else { selectedId = null; hideViewer(); updateSelectionUI(); }
  } else updateSelectionUI();
}

function inlineRename(row, initial, onSave, maxLen = 60) {
  editingName = true;
  const nameEl = row.querySelector(".name");
  const input = document.createElement("input");
  input.type = "text";
  input.value = initial;
  input.maxLength = maxLen;
  nameEl.replaceWith(input);
  input.focus();
  input.select();
  let done = false;
  const finish = async (commit) => {
    if (done) return;
    done = true;
    input.replaceWith(nameEl);
    const val = input.value.trim();
    if (commit && val && val !== initial) {
      try { await onSave(val); } catch (err) { showToast(err.message, true); }
    }
    editingName = false;
    listSig = "";
    await refresh();
    renderFolders();
  };
  input.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") finish(true);
    if (ev.key === "Escape") finish(false);
  });
  input.addEventListener("blur", () => finish(true));
}

$("#btn-rename").onclick = () => {
  if (!current || exporting || editingName) return;
  const e = current;
  inlineRename($("#scene-info"), e.name, async (name) => {
    const r = await api(`/api/library/${e.id}`, jsonReq("PATCH", { name }));
    e.name = r.name;
    e.original_name = r.original_name;
    if (current?.id === e.id) renderSceneTitle(e);
  }, 120);
};

const jsonReq = (method, body) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

$("#btn-new-folder").onclick = () => {
  if (editingName) return;
  const row = document.createElement("div");
  row.className = "folder-row";
  row.innerHTML = `${FOLDER_ICON}<span class="name"></span>`;
  $("#folders").prepend(row);
  inlineRename(row, "", async (name) => {
    const r = await api("/api/folders", jsonReq("POST", { name }));
    showToast(t("folder_created", { name: r.name }));
  });
};

$("#folders").addEventListener("click", async (ev) => {
  const row = ev.target.closest(".folder-row");
  if (!row || editingName) return;
  const k = row.dataset.folder;
  if (ev.target.closest("[data-rename-folder]")) {
    inlineRename(row, k, async (next) => {
      const r = await api(`/api/folders/${encodeURIComponent(k)}`, jsonReq("PATCH", { name: next }));
      if (activeFolder === k) { activeFolder = r.name; localStorage.setItem("folder", activeFolder); }
    });
  } else if (ev.target.closest("[data-delete-folder]")) {
    try {
      await api(`/api/folders/${encodeURIComponent(k)}`, { method: "DELETE" });
      if (activeFolder === k) switchFolder("*");
      refresh();
    } catch (err) { showToast(err.message, true); }
  } else if (k !== undefined) switchFolder(k);
});

$("#scene-list").addEventListener("dragstart", (ev) => {
  const card = ev.target.closest(".card");
  if (!card) return;
  const ids = checkedIds.has(card.dataset.id) ? [...checkedIds] : [card.dataset.id];
  ev.dataTransfer.setData(MIME_SCENES, JSON.stringify(ids));
  ev.dataTransfer.effectAllowed = "move";
});
$("#folders").addEventListener("dragover", (ev) => {
  const row = ev.target.closest("[data-drop]");
  if (!row || !ev.dataTransfer.types.includes(MIME_SCENES)) return;
  ev.preventDefault();
  ev.dataTransfer.dropEffect = "move";
  document.querySelectorAll(".folder-row.drop-target").forEach((f) => f !== row && f.classList.remove("drop-target"));
  row.classList.add("drop-target");
});
$("#folders").addEventListener("dragleave", (ev) => {
  const row = ev.target.closest("[data-drop]");
  if (row && !row.contains(ev.relatedTarget)) row.classList.remove("drop-target");
});
$("#folders").addEventListener("drop", async (ev) => {
  const row = ev.target.closest("[data-drop]");
  const raw = ev.dataTransfer.getData(MIME_SCENES);
  if (!row || !raw) return;
  ev.preventDefault();
  row.classList.remove("drop-target");
  const ids = JSON.parse(raw), folder = row.dataset.folder;
  try {
    await api("/api/move", jsonReq("POST", { ids, folder }));
    const fLabel = folder || t("unfiled");
    showToast(ids.length > 1 ? t("moved_n", { n: ids.length, folder: fLabel }) : t("moved_1", { folder: fLabel }));
    refresh();
  } catch (err) { showToast(err.message, true); }
});

// ---------------------------------------------------------------------------
// File uploads & drag-and-drop
// ---------------------------------------------------------------------------
async function uploadFiles(fileList) {
  const all = [...fileList];
  const extOf = (n) => { const i = n.lastIndexOf("."); return i >= 0 ? n.slice(i).toLowerCase() : ""; };
  const summarize = (xs) => xs.length > 3 ? `${xs.slice(0, 3).join(", ")} +${xs.length - 3}` : xs.join(", ");
  const valid = validExts ? all.filter((f) => validExts.has(extOf(f.name))) : all;
  const skipped = validExts ? all.filter((f) => !validExts.has(extOf(f.name))).map((f) => f.name) : [];
  if (!valid.length) {
    showToast(skipped.length ? t("unsupported_fmt", { list: summarize(skipped) }) : t("not_a_photo"), true);
    return;
  }
  const fd = new FormData();
  valid.forEach((f) => fd.append("files", f, f.name));
  showToast(valid.length > 1 ? t("uploading_n", { n: valid.length }) : t("uploading_1"));
  try {
    const targetFolder = activeFolder === "*" ? "" : activeFolder;
    const r = await api(`/api/upload?folder=${encodeURIComponent(targetFolder)}&mode=${appMode}`, { method: "POST", body: fd });
    await refresh();
    const inMode = r.created.filter((x) => (is360Mode() ? x.is_sphere : !x.is_sphere));
    if (inMode.length) selectSingle(inMode[0].id);
    else if (r.created.length && !is360Mode()) showToast(t("pano_added_hint"));
    const failed = [...skipped, ...r.rejected];
    if (failed.length) {
      showToast(t(is360Mode() ? "rejected_360" : "rejected_normal", { list: summarize(failed) }), true);
    }
  } catch (err) {
    showToast(t("upload_err", { err: err.message }), true);
  }
}
$("#file-picker").addEventListener("change", (ev) => { uploadFiles(ev.target.files); ev.target.value = ""; });

let dragDepth = 0;
const isFileDrag = (ev) => ev.dataTransfer?.types?.includes("Files");
window.addEventListener("dragenter", (ev) => { if (!isFileDrag(ev)) return; ev.preventDefault(); dragDepth++; $("#drop-overlay").classList.remove("hidden"); });
window.addEventListener("dragleave", (ev) => { if (isFileDrag(ev) && --dragDepth <= 0) { dragDepth = 0; $("#drop-overlay").classList.add("hidden"); } });
window.addEventListener("dragover", (ev) => { if (isFileDrag(ev)) ev.preventDefault(); });
window.addEventListener("drop", (ev) => {
  ev.preventDefault();
  dragDepth = 0;
  $("#drop-overlay").classList.add("hidden");
  if (ev.dataTransfer?.files?.length) uploadFiles(ev.dataTransfer.files);
});

// ---------------------------------------------------------------------------
// Morphing bottom dock
// ---------------------------------------------------------------------------
const dock = $("#dock"), controlsFace = $(".controls");
let dockMode = "normal"; // normal | confirm | video | settings360 | recording | saved
function setDockMode(m) {
  if (m !== "normal" || !current) {
    blurPanel.hidePopover();
    enhancePanel.hidePopover();
  }
  dockMode = dock.dataset.mode = m;
  dock.classList.toggle("hidden", !current && m === "normal");
  for (const face of dock.children) face.classList.toggle("active", face.dataset.face.split(" ").includes(m));
  renderAB();
  resizeDock();
}
function resizeDock() {
  if (dock.classList.contains("hidden")) return;
  const active = dockMode === "confirm" ? controlsFace : dock.querySelector(".active");
  if (!active || !active.offsetWidth) return;
  dock.style.width = `${dockMode === "confirm" ? Math.max(active.offsetWidth, 400) : active.offsetWidth}px`;
  dock.style.height = `${active.offsetHeight}px`;
}
const dockObserver = new ResizeObserver(resizeDock);
for (const face of dock.children) if (face.id !== "confirm-bar") dockObserver.observe(face);

const setSidebarHidden = (hide) => { document.body.classList.toggle("no-sidebar", hide); localStorage.setItem("hideSidebar", hide ? "1" : ""); };
setSidebarHidden(!!localStorage.getItem("hideSidebar"));
$("#btn-hide-list").onclick = () => setSidebarHidden(true);
$("#btn-show-list").onclick = () => setSidebarHidden(false);

$("#btn-reset-view").onclick = () => { if (!current) return; rollAngle = 0; resetView(current, true); };
$("#chk-free").checked = localStorage.getItem("defaultFree") !== "0";
$("#chk-free").onchange = (ev) => { if (!ev.target.checked) pressed.clear(); applyLimits(ev.target.checked); };
const updateBackdropVisibility = () => { backdrop.mesh.visible = $("#chk-backdrop").checked && !!current && !current.is_sphere; requestFrame(300); };
$("#chk-backdrop").checked = !localStorage.getItem("noBackdrop");
$("#chk-backdrop").onchange = (ev) => { localStorage.setItem("noBackdrop", ev.target.checked ? "" : "1"); updateBackdropVisibility(); };

const DEPTH_MAX = 2.5;
const depthSlider = $("#rng-depth");
depthSlider.oninput = () => { if (current) stretchDepth(DEPTH_MAX ** (depthSlider.value / 100)); };
depthSlider.onchange = async () => {
  if (!current) return;
  const { id, depth } = current;
  const e = entries.find((x) => x.id === id);
  if (e) e.depth = depth;
  try { await api(`/api/library/${id}`, jsonReq("PATCH", { depth })); } catch (err) { showToast(t("depth_save_err", { err: err.message }), true); }
};
depthSlider.ondblclick = () => { depthSlider.value = 0; for (const t of ["input", "change"]) depthSlider.dispatchEvent(new Event(t)); };
depthSlider.addEventListener("pointerup", () => depthSlider.blur());
function updateRangeFill(r) { r.style.setProperty("--p", `${((r.value - r.min) / (r.max - r.min)) * 100}%`); }
for (const r of document.querySelectorAll("input[type=range]")) {
  r.addEventListener("input", () => updateRangeFill(r));
  updateRangeFill(r);
}

const blurPanel = $("#blur-panel"), blurSlider = $("#rng-blur");
const enhancePanel = $("#enhance-panel");
function setBlur(v) {
  blurSlider.value = v;
  updateRangeFill(blurSlider);
  blurAmount = v / 100;
  $("#btn-blur").classList.toggle("active-fx", v > 0);
  requestFrame(300);
}
blurSlider.oninput = () => setBlur(Number(blurSlider.value));
blurSlider.addEventListener("pointerup", () => blurSlider.blur());
$("#export-menu").addEventListener("beforetoggle", () => { blurPanel.hidePopover(); enhancePanel.hidePopover(); });
enhancePanel.addEventListener("beforetoggle", (ev) => {
  if (ev.newState === "open") {
    blurPanel.hidePopover();
    const ps = current?.settings_photo || {};
    $("#chk-p-clean").checked = !!ps.clean_edges;
    setSegmented("opt-p-enhance", ps.enhance || "none");
    setSegmented("opt-p-deblur", ps.deblur || "none");
  }
});
for (const g of ["opt-p-enhance", "opt-p-deblur"]) {
  $(`#${g}`).addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (b) setSegmented(g, b.dataset.v);
  });
}
$("#btn-p-reset").onclick = () => {
  $("#chk-p-clean").checked = false;
  setSegmented("opt-p-enhance", "none");
  setSegmented("opt-p-deblur", "none");
};
$("#btn-p-apply").onclick = async () => {
  if (!current || current.is_sphere) return;
  const cfg = { clean_edges: $("#chk-p-clean").checked, enhance: getSegmented("opt-p-enhance"), deblur: getSegmented("opt-p-deblur") };
  try {
    await api(`/api/reprocess/${current.id}`, jsonReq("POST", cfg));
    enhancePanel.hidePopover();
    showToast(t("reprocessing_photo"));
    refresh();
  } catch (err) {
    showToast(err.message, true);
  }
};

// ---------------------------------------------------------------------------
// Image, stereo, HTML, and splat exports
// ---------------------------------------------------------------------------
function outputDims(e, side, byHeight = false) {
  const aspect = e.is_sphere ? 16 / 9 : e.width / e.height;
  let h = byHeight || aspect < 1 ? side : side / aspect, w = h * aspect;
  const k = Math.min(1, (renderer.capabilities.maxTextureSize || 4096) / Math.max(w, h));
  return [w, h].map((x) => Math.round(x * k / 2) * 2);
}
function lockRenderSize(w, h) {
  const dpr = renderer.getPixelRatio();
  animating = false;
  renderer.setPixelRatio(1);
  renderer.setSize(w, h, false);
  return () => { renderer.setPixelRatio(dpr); animating = true; resizeViewer(); };
}
function stereoCameras(view, w, h) {
  const d = current.is_sphere ? current.depth_focus : Math.max(controls.getDistance(), current.depth_min);
  const sep = Math.min(d / 30, current.depth_min / 15);
  const shiftPx = (sep / 2 / d) * (h / 2) / Math.tan(THREE.MathUtils.degToRad(view.fov / 2));
  return [-1, 1].map((s) => {
    const c = view.clone();
    c.translateX(s * sep / 2);
    c.setViewOffset(w, h, -s * shiftPx, 0, w, h);
    return c;
  });
}
async function saveSnapshot(stereo) {
  if (!current || exporting) return;
  const e = current, [w, h] = outputDims(e, 3840), view = eye.clone();
  view.aspect = w / h;
  view.updateProjectionMatrix();
  const cams = stereo ? stereoCameras(view, w, h) : [view];
  const sheet = new OffscreenCanvas(w * cams.length, h), ctx = sheet.getContext("2d");
  showToast(t("preparing_image"));
  exporting = true;
  lockUI(true);
  const restore = lockRenderSize(w, h);
  try {
    for (const [i, c] of cams.entries()) {
      const t0 = performance.now();
      await drawExact(c);
      ctx.drawImage(canvas, i * w, 0);
      await gpuCooldown(t0);
    }
  } catch (err) {
    showToast(t("image_err", { err: err.message }), true);
    return;
  } finally {
    exporting = false;
    lockUI(false);
    restore();
    if (selectedId !== e.id) selectedId ? openScene(selectedId) : hideViewer();
  }
  try {
    const blob = await sheet.convertToBlob({ type: "image/png" });
    const r = await api(`/api/image/${e.id}?stereo=${stereo}`, { method: "POST", body: blob });
    if (r.file) showToast(t("saved_f", { file: r.file }));
  } catch (err) { showToast(t("image_save_err", { err: err.message }), true); }
}
$("#btn-snapshot").onclick = () => saveSnapshot(false);
$("#btn-stereo").onclick = () => saveSnapshot(true);
$("#export-menu").onclick = (ev) => ev.currentTarget.hidePopover();

$("#btn-html").onclick = async () => {
  if (!current) return;
  const e = current;
  const splatFile = e.splat || "splat.ply";
  const btn = $("#btn-html");
  btn.disabled = true;
  showToast(t("preparing_html"));
  try {
    const r = await fetch(`/library/${e.id}/${splatFile}`);
    if (!r.ok) throw new Error(t("splat_read_err"));
    const bytes = new Uint8Array(await r.arrayBuffer());
    const spz = splatFile.endsWith(".spz")
      ? bytes
      : (await transcodeSpz({ inputs: [{ fileBytes: bytes, pathOrUrl: splatFile }], maxSh: 0 })).fileBytes;
    const res = await api(`/api/html/${e.id}?backdrop=${$("#chk-backdrop").checked}`, { method: "POST", body: spz });
    if (res.file) showToast(t("saved_m", { file: res.file }));
  } catch (err) {
    showToast(t("export_err", { err: err.message }), true);
  } finally {
    btn.disabled = false;
  }
};
$("#btn-reveal").onclick = () => current && api(`/api/reveal/${current.id}`, { method: "POST" }).catch((err) => showToast(err.message, true));
async function exportSplatFormat(fmt) {
  if (!current) return;
  showToast(t("exporting_fmt", { fmt }));
  try {
    const r = await api(`/api/export_splat/${current.id}?format=${fmt}`, { method: "POST" });
    if (r.file) showToast(t("saved_m", { file: r.file }));
  } catch (err) {
    showToast(t("export_err", { err: err.message }), true);
  }
}
$("#btn-ply").onclick = () => exportSplatFormat("ply");
$("#btn-spx").onclick = () => exportSplatFormat("spx");
$("#btn-sog").onclick = () => exportSplatFormat("sog");

$("#btn-supersplat").onclick = (ev) => {
  if (!current) return;
  ev.stopPropagation();
  $("#export-menu").hidePopover();
  $("#confirm-title").textContent = t("supersplat_q");
  $("#confirm-detail").textContent = t("supersplat_detail");
  askConfirm(t("open_web"), openSuperSplat);
};
function openSuperSplat() {
  cancelConfirm();
  api(`/api/supersplat/${current.id}`, { method: "POST" }).catch((err) => showToast(err.message, true));
  showToast(t("supersplat_toast"));
}

// ---------------------------------------------------------------------------
// Two-step confirmation & deletion
// ---------------------------------------------------------------------------
function cancelConfirm() { if (dockMode === "confirm") setDockMode("normal"); }
function promptDelete() {
  const ids = idsToDelete();
  if (!ids.length) return;
  const e = entries.find((x) => x.id === ids[0]);
  $("#confirm-title").textContent = ids.length > 1 ? t("delete_q_n", { n: ids.length }) : t("delete_q_1", { name: e?.name ?? "" });
  $("#confirm-detail").textContent = ids.length > 1 ? t("delete_detail_n") : t("delete_detail_1");
  askConfirm(t("delete"), deleteSelected);
}
let onConfirm = null;
function askConfirm(label, action) {
  onConfirm = action;
  $("#btn-confirm-yes").textContent = label;
  $("#btn-confirm-yes").classList.toggle("danger", action === deleteSelected);
  $("#btn-confirm-yes").classList.toggle("solid", action !== deleteSelected);
  $("#btn-confirm-yes").title = action === deleteSelected ? "Ctrl+W" : "";
  setDockMode("confirm");
  $("#btn-confirm-no").focus();
}
async function deleteSelected() {
  const ids = idsToDelete();
  cancelConfirm();
  const errs = [], deleted = new Set();
  for (const id of ids) {
    try { await api(`/api/library/${id}`, { method: "DELETE" }); deleted.add(id); }
    catch (err) { errs.push(err.message); }
  }
  const vis = visibleEntries();
  const firstIdx = vis.findIndex((e) => deleted.has(e.id));
  const rest = vis.filter((e) => !deleted.has(e.id));
  const next = vis.slice(Math.max(0, firstIdx)).find((e) => !deleted.has(e.id)) ?? rest.at(-1);
  if (deleted.size) {
    checkedIds.clear();
    if (next) selectSingle(next.id); else { selectedId = null; hideViewer(); }
  }
  if (errs.length) showToast(t("delete_err", { n: errs.length, err: errs[0] }), true);
  refresh();
}
$("#btn-delete").onclick = (ev) => { ev.stopPropagation(); promptDelete(); };
$("#btn-confirm-yes").onclick = () => onConfirm();
$("#btn-confirm-no").onclick = cancelConfirm;
window.addEventListener("click", (ev) => { if (!ev.target.closest("#confirm-bar")) cancelConfirm(); });

// ---------------------------------------------------------------------------
// Video export
// ---------------------------------------------------------------------------
const getSegmented = (group) => $(`#${group} .active`).dataset.v;
function setSegmented(id, val) {
  for (const b of document.querySelectorAll(`#${id} button`)) {
    b.classList.toggle("active", String(b.dataset.v) === String(val));
  }
}
for (const g of ["vid-motion", "vid-dur", "vid-res"]) {
  $(`#${g}`).addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    setSegmented(g, b.dataset.v);
    renderAB();
    if (preview) missingAB() ? stopPreview() : startPreview();
  });
}
$("#vid-strength").addEventListener("input", () => { if (preview) startPreview(); });
$("#vid-speed").addEventListener("input", () => { updateSpeedLabel(); if (preview) startPreview(); });

function setPreview(p) {
  preview = p;
  $("#vid-preview").textContent = p ? t("stop") : t("preview");
  renderAB();
}
function startPreview() {
  setPreview({ motion: getSegmented("vid-motion"), dur: videoDuration(), strength: Number($("#vid-strength").value), start: performance.now() });
}
function stopPreview() {
  if (preview && current) preview.motion === "ab" ? jumpToView(abViews.b) : resetView(current);
  setPreview(null);
}

const inABMode = () => dockMode === "video" && getSegmented("vid-motion") === "ab";
const isLoop = () => getSegmented("vid-motion") === "ab" && $("#vid-loop").checked;
const videoSpeed = () => Number($("#vid-speed")?.value || 1);
const videoDuration = () => Math.max(1, Number(getSegmented("vid-dur")) * (isLoop() ? 2 : 1) / videoSpeed());
function updateSpeedLabel() {
  const spd = videoSpeed(), dur = videoDuration();
  const loc = getLocale();
  $("#vid-speed-val").textContent = `${spd.toLocaleString(loc)}× (${dur.toLocaleString(loc, { maximumFractionDigits: 1 })} s)`;
}
$("#vid-loop").onchange = () => { updateSpeedLabel(); if (preview) startPreview(); };
const missingAB = () => getSegmented("vid-motion") === "ab" && !(abViews.a && abViews.b);
function renderAB() {
  updateSpeedLabel();
  const ab = getSegmented("vid-motion") === "ab";
  $("#field-ab").classList.toggle("hidden", !ab);
  $("#vid-strength").parentElement.classList.toggle("hidden", ab);
  $("#vid-set-a").textContent = abViews.a ? t("set_a_done") : t("set_a");
  $("#vid-set-b").textContent = abViews.b ? t("set_b_done") : t("set_b");
  $("#vid-set-a").disabled = $("#vid-set-b").disabled = !!preview;
  for (const x of ["#vid-set-a", "#vid-set-b"]) $(x).title = t("ab_btn_tip");
  for (const x of ["#vid-preview", "#vid-create"]) { $(x).disabled = missingAB(); $(x).title = missingAB() ? t("ab_need_both") : ""; }
  $("#crop-frame").classList.toggle("hidden", !inABMode() || !current);
  if (current) $("#crop-frame").style.aspectRatio = `${current.width} / ${current.height}`;
}
function jumpToView(v) {
  setLens(current);
  camera.up.set(0, 1, 0);
  camera.position.copy(v.eye);
  controls.target.copy(v.lookAt);
  rollAngle = v.roll;
  applyLimits($("#chk-free").checked);
  controls.update();
  smoothFollow(Infinity);
  requestFrame(400);
}
for (const k of ["a", "b"]) $(`#vid-set-${k}`).onclick = () => {
  abViews[k] = { eye: camera.position.clone(), lookAt: controls.target.clone(), roll: rollAngle };
  renderAB();
};

$("#btn-video").onclick = () => { if (current) setDockMode("video"); };
$("#vid-preview").onclick = () => (preview ? stopPreview() : startPreview());
$("#vid-close").onclick = () => { stopPreview(); setDockMode("normal"); };
$("#vid-cancel").onclick = () => { if (exporting) cancelExport = true; else setDockMode("normal"); };

let exporting = false;
let cancelExport = false;
const lockUI = (locked) => { $(".sidebar").inert = controlsFace.inert = locked; canvas.style.pointerEvents = locked ? "none" : ""; };

$("#vid-create").onclick = async () => {
  if (!current || exporting) return;
  const e = current;
  const motion = getSegmented("vid-motion");
  const dur = videoDuration();
  const strength = Number($("#vid-strength").value);
  const [w, h] = outputDims(e, Number(getSegmented("vid-res")), true);
  const fps = 30;
  const totalFrames = Math.round(dur * fps);

  exporting = true;
  lockUI(true);
  cancelExport = false;
  setPreview(null);
  $("#vid-cancel").textContent = t("cancel");
  $("#vid-progress > div").style.width = 0;
  $("#vid-msg").textContent = t("creating_video");
  setDockMode("recording");
  let finalMode = "video";

  const restore = lockRenderSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();

  let sessionId = null;
  let pendingSend = Promise.resolve();
  try {
    sessionId = (await api(`/api/video/${e.id}/start`, jsonReq("POST", { fps, name: motion }))).session;
    for (let i = 0; i < totalFrames; i++) {
      if (cancelExport) throw new Error("cancelled");
      const t0 = performance.now();
      const u = motion === "pan" || (motion === "ab" && !isLoop()) ? i / (totalFrames - 1) : i / totalFrames;
      placeCamera(cameraPath(motion, u, e, strength));
      await drawExact(camera);
      const blob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", 0.93));
      await gpuCooldown(t0);
      await pendingSend;
      pendingSend = api(`/api/video/${sessionId}/frame`, { method: "POST", body: blob });
      $("#vid-progress > div").style.width = `${((i + 1) / totalFrames) * 100}%`;
      $("#vid-msg").textContent = t("creating_video_pct", { pct: Math.round(((i + 1) / totalFrames) * 100) });
    }
    await pendingSend;
    $("#vid-msg").textContent = t("finishing_video");
    const r = await api(`/api/video/${sessionId}/finish`, { method: "POST" });
    $("#vid-msg").textContent = t("video_saved");
    $("#vid-msg").title = r.file;
    $("#vid-cancel").textContent = t("close");
    finalMode = "saved";
    refresh();
  } catch (err) {
    await pendingSend.catch(() => {});
    if (sessionId) fetch(`/api/video/${sessionId}/cancel`, { method: "POST" });
    if (err.message === "cancelled") { finalMode = "normal"; showToast(t("video_cancelled")); }
    else showToast(t("video_err", { err: err.message }), true);
  } finally {
    exporting = false;
    lockUI(false);
    restore();
    setDockMode(finalMode);
    if (selectedId === e.id) motion === "ab" ? jumpToView(abViews.b) : resetView(e);
    else if (selectedId) openScene(selectedId);
    else hideViewer();
  }
};

// ---------------------------------------------------------------------------
// Compute engine modal
// ---------------------------------------------------------------------------
function fastestOption(s) {
  let best = null;
  for (const o of s.options) {
    const b = s.benchmarks[o.id];
    if (b && b.model != null && (!best || b.model < s.benchmarks[best].model)) best = o.id;
  }
  return best;
}

function formatBench(b) {
  if (!b) return t("unmeasured");
  if (b.running) return t("measuring");
  if (b.error) return `<span class="err">${escHtml(t("does_not_work", { err: b.error }))}</span>`;
  return t("bench_fmt", { sec: b.model < 10 ? b.model.toFixed(2) : Math.round(b.model), load: Math.round(b.load) });
}

function renderEngineModal() {
  const s = lastStatus;
  if (!s) return;
  if (chosenEngine === null) chosenEngine = s.choice;
  const busy = ["starting", "loading", "preparing", "benchmarking", "downloading"].includes(s.status);
  const missing = s.missing_models || [];
  const sig = JSON.stringify([s.options, s.benchmarks, s.device, s.status, s.detail, chosenEngine, missing, getLang()]);
  if (sig === engineSig) return;
  engineSig = sig;
  const fastest = fastestOption(s);
  const rows = [{ id: "auto", name: t("auto"), note: s.options[0] ? t("now_opt", { name: s.options[0].name }) : "" }, ...s.options];
  $("#engine-list").innerHTML = rows.map((o) => `
    <label class="engine-opt${o.id === chosenEngine ? " sel" : ""}" data-id="${o.id}">
      <input type="radio" name="engine"${o.id === chosenEngine ? " checked" : ""}>
      <span class="txt">
        <span class="truncate">${escHtml(o.name)}</span>
        <span class="sub">${o.id === "auto" ? escHtml(o.note) : formatBench(s.benchmarks[o.id])}
          ${o.id === s.device ? t("in_use") : ""}${o.id === fastest ? t("fastest_tag") : ""}</span>
      </span>
      ${o.id === "auto" ? "" : `<button class="btn subtle small" data-bench="${o.id}"${busy ? " disabled" : ""}>${t("measure")}</button>`}
    </label>`).join("");
  $("#eng-bench").disabled = busy || !s.options.length;
  $("#eng-use").disabled = busy;
  $("#eng-download").classList.toggle("hidden", !missing.length);
  $("#eng-download").disabled = busy;
  $("#engine-msg").textContent = busy
    ? translateBackendText(s.detail)
    : missing.length
      ? t("missing_models_msg", { n: missing.length })
      : (fastest ? t("fastest_hint") : "");
}

async function runBenchmark(ids) {
  try {
    await api("/api/benchmark", jsonReq("POST", { options: ids }));
    showToast(t("bench_toast"));
  } catch (err) {
    showToast(err.message, true);
  }
}

$("#engine-status").onclick = () => {
  if (lastStatus?.mock) { showToast(t("mock_no_engine")); return; }
  chosenEngine = null;
  engineSig = "";
  $("#engine-modal").classList.remove("hidden");
  renderEngineModal();
};
$("#eng-close").onclick = () => { $("#engine-modal").classList.add("hidden"); chosenEngine = null; };
$("#eng-bench").onclick = () => runBenchmark(lastStatus.options.map((o) => o.id));
$("#eng-download").onclick = async () => {
  try {
    await api("/api/download_models", { method: "POST" });
    showToast(t("downloading_toast"));
    refresh();
  } catch (err) {
    showToast(err.message, true);
  }
};
$("#engine-list").onclick = (ev) => {
  const b = ev.target.closest("[data-bench]");
  if (b) { ev.preventDefault(); runBenchmark([b.dataset.bench]); return; }
  const row = ev.target.closest(".engine-opt");
  if (row) { chosenEngine = row.dataset.id; renderEngineModal(); }
};
$("#eng-use").onclick = async () => {
  try {
    await api("/api/engine", jsonReq("POST", { option: chosenEngine }));
    showToast(t("switching_engine"));
    $("#eng-close").click();
  } catch (err) {
    showToast(err.message, true);
  }
};

// ---------------------------------------------------------------------------
// Photos / 360 mode switch & 360 settings panel
// ---------------------------------------------------------------------------
const BASE_360_SETTINGS = {
  alignment: "da360", sides: 6, poles: true, overlap: 10, pole_cutoff: 0,
  grid: 8, detail: 0, enhance: "none", deblur: "none", clean_edges: false,
};

function renderAppMode() {
  const is360 = is360Mode();
  document.body.classList.toggle("mode-360", is360);
  for (const b of document.querySelectorAll("#app-mode button")) {
    const act = b.dataset.mode === appMode;
    b.classList.toggle("active", act);
    b.setAttribute("aria-selected", String(act));
  }
  $("#add-label").textContent = is360 ? t("add_360") : t("add_photos");
  $("#empty-title").textContent = is360 ? t("empty_title_360") : t("empty_title_photos");
  $("#empty-desc").innerHTML = is360 ? t("empty_desc_360") : t("empty_desc_photos");
  $("#btn-empty-360").classList.toggle("hidden", !is360);
  $("#drop-overlay").textContent = is360 ? t("drop_360") : t("drop_photos");
}

function switchAppMode(next) {
  if (exporting || next === appMode) return;
  appMode = next;
  if (dockMode === "video") stopPreview();
  if (dockMode === "video" || dockMode === "settings360" || dockMode === "confirm") setDockMode("normal");
  checkedIds.clear();
  renderAppMode();
  renderFolders();
  renderList();
  const first = visibleEntries().find((e) => e.status === "ready") ?? visibleEntries()[0];
  if (first) selectSingle(first.id);
  else { selectedId = null; hideViewer(); updateSelectionUI(); }
}

$("#app-mode").addEventListener("click", (ev) => {
  const b = ev.target.closest("button[data-mode]");
  if (b) switchAppMode(b.dataset.mode);
});
renderAppMode();

function sync360Visibility() {
  const al = getSegmented("s360-align");
  const hasDA = !!lastStatus?.da360;
  const btnDA = $("#s360-align button[data-v=da360]");
  btnDA.disabled = !hasDA;
  btnDA.title = hasDA ? t("da360_tip_ok") : t("da360_tip_missing");
  if (!hasDA && al === "da360") setSegmented("s360-align", "overlap");
  $("#s360-da360-row").classList.toggle("hidden", getSegmented("s360-align") !== "da360");
  const cut = Number($("#s360-cutoff").value);
  $("#s360-grid-val").textContent = $("#s360-grid").value;
  $("#s360-detail-val").textContent = `${$("#s360-detail").value} %`;
  $("#s360-cutoff-val").textContent = `${cut} %`;
  $("#s360-poles").disabled = cut > 0;
  if (cut > 0) $("#s360-poles").checked = false;
  $("#s360-map").classList.toggle("hidden", !(current?.is_sphere && current?.has_da360_map));
  $("#s360-apply").textContent = current?.is_sphere ? t("reprocess_360") : t("save_defaults");
  resizeDock();
}

function populate360Panel(cfg) {
  const d = { ...BASE_360_SETTINGS, ...(cfg || {}) };
  setSegmented("s360-align", !lastStatus?.da360 && d.alignment === "da360" ? "overlap" : d.alignment);
  setSegmented("s360-sides", d.sides);
  setSegmented("s360-enhance", d.enhance);
  setSegmented("s360-deblur", d.deblur);
  $("#s360-grid").value = d.grid;
  $("#s360-detail").value = d.detail;
  $("#s360-cutoff").value = d.pole_cutoff;
  $("#s360-poles").checked = !!d.poles && Number(d.pole_cutoff) === 0;
  $("#s360-clean").checked = !!d.clean_edges;
  for (const id of ["#s360-grid", "#s360-detail", "#s360-cutoff"]) updateRangeFill($(id));
  sync360Visibility();
}

function read360Panel() {
  const cut = Number($("#s360-cutoff").value);
  return {
    alignment: getSegmented("s360-align"),
    sides: Number(getSegmented("s360-sides")),
    poles: cut === 0 && $("#s360-poles").checked,
    overlap: 10,
    pole_cutoff: cut,
    grid: Number($("#s360-grid").value),
    detail: Number($("#s360-detail").value),
    enhance: getSegmented("s360-enhance"),
    deblur: getSegmented("s360-deblur"),
    clean_edges: $("#s360-clean").checked,
  };
}

for (const g of ["s360-align", "s360-sides", "s360-enhance", "s360-deblur"]) {
  $(`#${g}`).addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b || b.disabled) return;
    setSegmented(g, b.dataset.v);
    sync360Visibility();
  });
}
for (const id of ["#s360-grid", "#s360-detail", "#s360-cutoff"]) $(id).addEventListener("input", sync360Visibility);
$("#s360-poles").addEventListener("change", sync360Visibility);

function open360Panel() {
  populate360Panel(current?.is_sphere && Object.keys(current.settings_360 || {}).length ? current.settings_360 : lastStatus?.settings_360);
  setDockMode("settings360");
}
$("#btn-settings360").onclick = open360Panel;
$("#btn-empty-360").onclick = open360Panel;
$("#s360-close").onclick = () => setDockMode("normal");
$("#s360-reset").onclick = () => populate360Panel(BASE_360_SETTINGS);
$("#s360-map").onclick = () => {
  if (!current?.has_da360_map) return;
  $("#map-img").src = `/library/${current.id}/da360_depth.jpg?t=${Date.now()}`;
  $("#map-modal").classList.remove("hidden");
};
$("#map-close").onclick = () => $("#map-modal").classList.add("hidden");
$("#map-modal").onclick = (ev) => { if (ev.target === $("#map-modal")) $("#map-modal").classList.add("hidden"); };
$("#s360-apply").onclick = async () => {
  const cfg = read360Panel();
  try {
    if (current?.is_sphere) {
      await api(`/api/reprocess360/${current.id}`, jsonReq("POST", cfg));
      setDockMode("normal");
      showToast(t("reprocessing_360"));
      refresh();
    } else {
      await api("/api/settings360", jsonReq("POST", cfg));
      setDockMode("normal");
      showToast(t("saved_360_defaults"));
      refresh();
    }
  } catch (err) {
    showToast(err.message, true);
  }
};

// ---------------------------------------------------------------------------
// Right Info Sidebar (EXIF, 3D stats & 100% offline GPS minimap)
// ---------------------------------------------------------------------------
const infoCache = new Map();
let lastInfoData = null;

function offlineWorldMapSvg(lat, lon) {
  const px = ((lon + 180) / 360) * 360;
  const py = ((90 - lat) / 180) * 180;
  // Simplified equirectangular continent silhouettes (100% offline, zero external tiles).
  const land = [
    "M20,38 L52,25 L95,28 L122,42 L114,68 L94,82 L75,78 L66,68 L52,65 L40,52 Z", // North America
    "M96,90 L118,92 L134,114 L126,144 L112,162 L103,152 L104,126 L94,108 Z", // South America
    "M166,30 L204,26 L214,44 L198,56 L174,56 L166,44 Z", // Europe
    "M164,60 L204,60 L218,84 L212,118 L194,140 L182,136 L176,108 L158,86 Z", // Africa
    "M210,24 L298,26 L326,46 L312,78 L286,92 L262,84 L244,92 L226,76 L210,58 Z", // Asia
    "M286,112 L322,112 L332,136 L312,148 L286,140 Z", // Australia
    "M120,16 L154,14 L148,30 L124,28 Z", // Greenland
  ].join(" ");
  return `<svg class="gps-map" viewBox="0 0 360 180" aria-hidden="true">
    <path d="M0,45 H360 M0,90 H360 M0,135 H360 M90,0 V180 M180,0 V180 M270,0 V180" stroke="rgba(255,255,255,.08)" stroke-width="0.7"/>
    <path d="${land}" fill="rgba(255,255,255,.16)" stroke="rgba(255,255,255,.24)" stroke-width="0.6"/>
    <line x1="${px.toFixed(1)}" y1="0" x2="${px.toFixed(1)}" y2="180" stroke="rgba(154,141,255,.35)" stroke-width="0.7" stroke-dasharray="3 3"/>
    <line x1="0" y1="${py.toFixed(1)}" x2="360" y2="${py.toFixed(1)}" stroke="rgba(154,141,255,.35)" stroke-width="0.7" stroke-dasharray="3 3"/>
    <circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="9" fill="rgba(154,141,255,.28)"/>
    <circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="4" fill="#9a8dff" stroke="#fff" stroke-width="1.4"/>
  </svg>`;
}

function fmtSize(bytes) {
  if (!bytes) return "";
  return bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.round(bytes / 1e3)} KB`;
}

function kvRow(label, val) {
  return val ? `<div class="info-kv"><span>${escHtml(label)}</span><span>${escHtml(val)}</span></div>` : "";
}

function renderInfoSidebar(data) {
  lastInfoData = data;
  const box = $("#info-content");
  if (!data?.entry) {
    box.innerHTML = `<p class="muted">${escHtml(t("info_select_scene"))}</p>`;
    return;
  }
  const e = data.entry, p = data.photo || {}, loc = getLocale();
  const srcMap = {
    exif_35mm: t("info_focal_exif"), exif_sensor: t("info_focal_exif"), exif_approx: t("info_focal_exif"),
    geocalib: t("info_focal_geocalib"), no_exif: t("info_focal_default"), sphere: t("info_focal_sphere"),
  };
  const focalStr = e.is_sphere
    ? t("info_focal_sphere")
    : `${(e.focal_35mm || 30).toLocaleString(loc, { maximumFractionDigits: 1 })} mm (${srcMap[e.focal_source] || e.focal_source || ""})`;
  const depthStr = e.depth_max ? `${e.depth_min.toFixed(1)} – ${e.depth_focus.toFixed(1)} – ${e.depth_max.toFixed(1)} m` : "";
  const splatStr = e.n_gaussians ? e.n_gaussians.toLocaleString(loc) : "";
  const expStr = [p.aperture, p.shutter, p.iso ? `ISO ${p.iso}` : ""].filter(Boolean).join(" · ");
  const fileStr = [p.format, fmtSize(p.size_bytes)].filter(Boolean).join(" · ");
  const camRows = [
    kvRow(t("info_camera"), p.camera),
    kvRow(t("info_lens"), p.lens),
    kvRow(t("info_exposure"), expStr),
    kvRow(t("info_taken"), p.taken),
    kvRow(t("info_dims"), e.width ? `${e.width} × ${e.height}` : ""),
    kvRow(t("info_file"), fileStr),
  ].filter(Boolean).join("");

  let gpsHtml = `<p class="info-note">${escHtml(t("info_no_gps"))}</p>`;
  if (p.gps) {
    const { lat, lon, alt } = p.gps;
    const coord = `${Math.abs(lat).toFixed(5)}° ${lat >= 0 ? "N" : "S"}, ${Math.abs(lon).toFixed(5)}° ${lon >= 0 ? "E" : "W"}`;
    gpsHtml = `
      ${offlineWorldMapSvg(lat, lon)}
      ${kvRow("GPS", coord)}
      ${alt != null ? kvRow(t("info_altitude"), `${alt.toLocaleString(loc)} m`) : ""}
      <button id="btn-open-map" class="btn subtle small" type="button">${escHtml(t("info_open_map"))}</button>
      <span class="info-note">${escHtml(t("info_offline_note"))}</span>`;
  }

  box.innerHTML = `
    <div class="info-sec">
      <h3>${escHtml(t("info_sec_3d"))}</h3>
      ${kvRow(t("info_focal"), focalStr)}
      ${kvRow(t("info_splats"), splatStr)}
      ${kvRow(t("info_depth"), depthStr)}
      ${kvRow(t("info_time"), e.seconds ? `${e.seconds.toLocaleString(loc)} s` : "")}
    </div>
    <div class="info-sec">
      <h3>${escHtml(t("info_sec_cam"))}</h3>
      ${camRows || `<p class="info-note">${escHtml(t("info_no_exif"))}</p>`}
    </div>
    <div class="info-sec">
      <h3>${escHtml(t("info_sec_gps"))}</h3>
      ${gpsHtml}
    </div>`;

  const mapBtn = $("#btn-open-map");
  if (mapBtn) mapBtn.onclick = () => api(`/api/open_map/${e.id}`, { method: "POST" }).catch((err) => showToast(err.message, true));
}

async function loadSceneInfo(id) {
  if (!id) { renderInfoSidebar(null); return; }
  if (infoCache.has(id)) {
    const cached = infoCache.get(id);
    const live = entries.find((x) => x.id === id) || current;
    renderInfoSidebar({ ...cached, entry: live || cached.entry });
    return;
  }
  try {
    const data = await api(`/api/info/${id}`);
    infoCache.set(id, data);
    if (current?.id === id || selectedId === id) renderInfoSidebar(data);
  } catch (err) {
    renderInfoSidebar(null);
  }
}

function setInfoOpen(open) {
  document.body.classList.toggle("show-info", open);
  if (open) loadSceneInfo(current?.id || selectedId);
  resizeViewer();
}
$("#btn-info").onclick = () => setInfoOpen(!document.body.classList.contains("show-info"));
$("#btn-info-close").onclick = () => setInfoOpen(false);

// ---------------------------------------------------------------------------
// Multi-photo panorama stitch modal (Case A: 2-8 same-spot overlapping photos)
// ---------------------------------------------------------------------------
let stitchFiles = [];
function renderStitchList() {
  const box = $("#stitch-list");
  if (!stitchFiles.length) {
    box.innerHTML = `<p class="muted" style="font-size:12px">${escHtml(t("stitch_empty"))}</p>`;
  } else {
    box.innerHTML = stitchFiles.map((f, i) => `
      <div class="stitch-item">
        <span class="truncate">${i + 1}. ${escHtml(f.name)}</span>
        <button type="button" data-stitch-rm="${i}" aria-label="${escHtml(t("remove"))}">${svgIcon("M6 6l12 12M18 6 6 18")}</button>
      </div>`).join("");
  }
  $("#stitch-go").disabled = stitchFiles.length < 2 || stitchFiles.length > 8;
}
function addStitchFiles(fileList) {
  const extOf = (n) => { const i = n.lastIndexOf("."); return i >= 0 ? n.slice(i).toLowerCase() : ""; };
  for (const f of [...fileList]) {
    if (validExts && !validExts.has(extOf(f.name))) { showToast(t("unsupported_fmt", { list: f.name }), true); continue; }
    if (stitchFiles.length >= 8) { showToast(t("stitch_limit"), true); break; }
    stitchFiles.push(f);
  }
  renderStitchList();
}
$("#btn-stitch").onclick = () => { stitchFiles = []; renderStitchList(); $("#stitch-modal").classList.remove("hidden"); };
$("#stitch-close").onclick = () => { $("#stitch-modal").classList.add("hidden"); stitchFiles = []; };
$("#stitch-modal").onclick = (ev) => { if (ev.target === $("#stitch-modal")) $("#stitch-close").click(); };
$("#stitch-clear").onclick = () => { stitchFiles = []; renderStitchList(); };
$("#stitch-picker").addEventListener("change", (ev) => { addStitchFiles(ev.target.files); ev.target.value = ""; });
$("#stitch-list").addEventListener("click", (ev) => {
  const b = ev.target.closest("[data-stitch-rm]");
  if (!b) return;
  stitchFiles.splice(Number(b.dataset.stitchRm), 1);
  renderStitchList();
});
$("#stitch-modal").addEventListener("dragover", (ev) => { if (isFileDrag(ev)) { ev.preventDefault(); ev.stopPropagation(); } });
$("#stitch-modal").addEventListener("drop", (ev) => {
  if (!isFileDrag(ev)) return;
  ev.preventDefault(); ev.stopPropagation(); dragDepth = 0; $("#drop-overlay").classList.add("hidden");
  if (ev.dataTransfer?.files?.length) addStitchFiles(ev.dataTransfer.files);
});
$("#stitch-go").onclick = async () => {
  if (stitchFiles.length < 2) return;
  const fd = new FormData();
  stitchFiles.forEach((f) => fd.append("files", f, f.name));
  const targetFolder = activeFolder === "*" ? "" : activeFolder;
  $("#stitch-go").disabled = true;
  try {
    showToast(t("stitch_toast", { n: stitchFiles.length }));
    const e = await api(`/api/stitch?folder=${encodeURIComponent(targetFolder)}`, { method: "POST", body: fd });
    $("#stitch-close").click();
    await refresh();
    selectSingle(e.id);
  } catch (err) {
    showToast(err.message, true);
    renderStitchList();
  }
};

// ---------------------------------------------------------------------------
// App Settings modal (Library folder, Default Photo Enhance, Viewer defaults)
// ---------------------------------------------------------------------------
let origLibDir = "";
for (const g of ["set-p-enhance", "set-p-deblur"]) {
  $(`#${g}`).addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (b) setSegmented(g, b.dataset.v);
  });
}
$("#btn-settings").onclick = async () => {
  try {
    const s = await api("/api/settings");
    origLibDir = s.library_dir || "";
    $("#set-lib-dir").value = origLibDir;
    const ps = s.settings_photo || {};
    $("#set-p-clean").checked = !!ps.clean_edges;
    setSegmented("set-p-enhance", ps.enhance || "none");
    setSegmented("set-p-deblur", ps.deblur || "none");
    $("#set-free").checked = localStorage.getItem("defaultFree") !== "0";
    $("#set-backdrop").checked = !localStorage.getItem("noBackdrop");
    $("#settings-modal").classList.remove("hidden");
  } catch (err) {
    showToast(err.message, true);
  }
};
$("#set-close").onclick = () => $("#settings-modal").classList.add("hidden");
$("#settings-modal").onclick = (ev) => { if (ev.target === $("#settings-modal")) $("#set-close").click(); };
$("#set-lib-pick").onclick = async () => {
  try {
    const r = await api("/api/pick_folder", { method: "POST" });
    if (r.path) $("#set-lib-dir").value = r.path;
    else showToast(t("settings_pick_headless"));
  } catch (err) {
    showToast(err.message, true);
  }
};
$("#set-save").onclick = async () => {
  const newDir = $("#set-lib-dir").value.trim();
  const body = {
    settings_photo: {
      clean_edges: $("#set-p-clean").checked,
      enhance: getSegmented("set-p-enhance"),
      deblur: getSegmented("set-p-deblur"),
    },
  };
  const dirChanged = newDir && newDir !== origLibDir;
  if (dirChanged) body.library_dir = newDir;
  $("#set-save").disabled = true;
  try {
    const res = await api("/api/settings", jsonReq("POST", body));
    localStorage.setItem("defaultFree", $("#set-free").checked ? "1" : "0");
    localStorage.setItem("noBackdrop", $("#set-backdrop").checked ? "" : "1");
    $("#chk-free").checked = $("#set-free").checked;
    $("#chk-backdrop").checked = $("#set-backdrop").checked;
    applyLimits($("#chk-free").checked);
    updateBackdropVisibility();
    $("#set-close").click();
    if (dirChanged) {
      infoCache.clear();
      checkedIds.clear();
      selectedId = null;
      hideViewer();
      lastLibV = null;
      listSig = "";
      activeFolder = "*";
      localStorage.setItem("folder", "*");
      await refresh();
      const first = visibleEntries().find((e) => e.status === "ready");
      if (first) selectSingle(first.id);
      showToast(t("settings_lib_switched", { dir: res.library_dir }));
    } else {
      showToast(t("settings_saved"));
    }
  } catch (err) {
    showToast(err.message, true);
  } finally {
    $("#set-save").disabled = false;
  }
};

// ---------------------------------------------------------------------------
// Language switcher (ES / EN)
// ---------------------------------------------------------------------------
function refreshLanguageUI() {
  applyDomTranslations();
  renderAppMode();
  renderFolders();
  renderList();
  renderEngineStatus(lastStatus);
  if (!$("#engine-modal").classList.contains("hidden")) renderEngineModal();
  if (current) { renderSceneTitle(current); renderSceneMeta(current); }
  updateCompareBtn();
  if (document.body.classList.contains("show-info")) renderInfoSidebar(lastInfoData);
  if (!$("#stitch-modal").classList.contains("hidden")) renderStitchList();
  updateSelectionUI();
  renderAB();
  sync360Visibility();
  resizeDock();
}
$("#btn-lang").onclick = () => {
  setLang(getLang() === "es" ? "en" : "es");
  refreshLanguageUI();
};
applyDomTranslations();
renderAppMode();

// ---------------------------------------------------------------------------
// Keyboard shortcuts & lifecycle
// ---------------------------------------------------------------------------
window.addEventListener("keydown", (ev) => {
  if (ev.target.matches?.("input[type=text]")) return;
  fastMove = ev.shiftKey;
  const mapOpen = !$("#map-modal").classList.contains("hidden");
  const engineOpen = !$("#engine-modal").classList.contains("hidden");
  const stitchOpen = !$("#stitch-modal").classList.contains("hidden");
  const settingsOpen = !$("#settings-modal").classList.contains("hidden");
  const inVideo = dockMode === "video" || exporting;
  if (ev.key === "Escape" && settingsOpen) { $("#set-close").click(); return; }
  if (ev.key === "Escape" && stitchOpen) { $("#stitch-close").click(); return; }
  if (ev.key === "Escape" && mapOpen) { $("#map-close").click(); return; }
  if (ev.key === "Escape" && dockMode === "confirm") { cancelConfirm(); return; }
  if (ev.ctrlKey && ev.code === "KeyW") {
    ev.preventDefault();
    if (!ev.repeat && !inVideo && !engineOpen && !mapOpen && !stitchOpen && !settingsOpen) {
      dockMode === "confirm" && onConfirm === deleteSelected ? deleteSelected() : promptDelete();
    }
    return;
  }
  if (ev.key === "Escape" && engineOpen) $("#eng-close").click();
  else if (ev.key === "Escape" && dockMode === "video") $("#vid-close").click();
  else if (ev.key === "Escape" && dockMode === "settings360") $("#s360-close").click();
  else if (ev.key === "Escape") { blurPanel.hidePopover(); enhancePanel.hidePopover(); $("#help-panel").hidePopover(); if (document.body.classList.contains("show-info")) setInfoOpen(false); }
  if (ev.target.matches?.("input[type=range]") && ev.code.startsWith("Arrow")) return;
  if (!(ev.code in moveKeys) || !current || !$("#chk-free").checked || (inVideo && !(inABMode() && !preview)) || engineOpen || mapOpen || stitchOpen || settingsOpen) return;
  ev.preventDefault();
  pressed.add(ev.code);
});
window.addEventListener("keyup", (ev) => {
  fastMove = ev.shiftKey;
  if (pressed.delete(ev.code) && ev.code.startsWith("Alt")) ev.preventDefault();
});
window.addEventListener("blur", () => { fastMove = false; pressed.clear(); });
window.addEventListener("pagehide", () => navigator.sendBeacon("/api/bye"));
