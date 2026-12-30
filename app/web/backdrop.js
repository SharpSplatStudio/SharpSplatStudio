// Scene backdrop: heavily blurred photo (/api/backdrop) rendered at infinity behind splats
// instead of black in gaps and outside photo edges. Shared by the main viewer and exported HTML.
import * as THREE from "three";

export function createBackdrop(scene) {
  const uniforms = { photo: { value: null }, halfFov: { value: new THREE.Vector2(1, 1) } };
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
    uniforms, depthTest: false, depthWrite: false,
    vertexShader: `
      varying vec3 dir;
      void main() {
        gl_Position = vec4(position.xy, 0., 1.);
        vec4 v = inverse(projectionMatrix) * vec4(position.xy, 1., 1.);
        dir = mat3(inverse(viewMatrix)) * (v.xyz / v.w);
      }`,
    fragmentShader: `
      uniform sampler2D photo; uniform vec2 halfFov; varying vec3 dir;
      void main() {
        vec3 d = normalize(dir);
        float limit = atan(halfFov.x), side = clamp(atan(d.x, -d.z), -limit, limit);
        vec2 u = .5 + .5 * vec2(tan(side), d.y / max(length(d.xz), 1e-4) / cos(side)) / halfFov;
        vec3 c = texture2D(photo, u).rgb * smoothstep(-.1, .5, -d.z);
        c += (fract(52.9829 * fract(dot(gl_FragCoord.xy, vec2(.06711, .00584)))) - .5) / 255.;
        gl_FragColor = vec4(c, 1.);
      }`,
  }));
  mesh.frustumCulled = false;
  mesh.renderOrder = -1;
  mesh.visible = false;
  scene.add(mesh);
  return {
    mesh,
    setLens(e) { uniforms.halfFov.value.set(e.width, e.height).divideScalar(2 * (e.focal_px || e.width)); },
    load(url, onLoad) {
      uniforms.photo.value?.dispose();
      uniforms.photo.value = url ? new THREE.TextureLoader().load(url, onLoad) : null;
    },
  };
}
