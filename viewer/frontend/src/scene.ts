/** Shared Three.js setup, reused by both views.
 *
 *  Right-handed lab frame with +z up, the physics convention rather than the
 *  graphics one. Three.js defaults to +y up, so this file sets `camera.up`
 *  and rotates the ground grid. That is the ENTIRE divergence: `camera.up` is
 *  a supported Three.js setting that OrbitControls honours, and GridHelper is
 *  a decoration that is always built in its own XZ plane and rotated into
 *  place.
 *
 *  No axis swap or sign flip is applied to any data. A physics position
 *  [x,y,z] is still placed at Three.js (x,y,z) unchanged; only the camera's
 *  idea of "up" differs. Anything that permuted components would be a bug,
 *  not a convention.
 */

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";

/** Lab-frame vertical. The single place the viewer states which axis is up. */
export const UP = new THREE.Vector3(0, 0, 1);

/** Breathing room around a framed scene. 1.0 would touch the canvas edges. */
const FRAMING_MARGIN = 1.08;

export interface Stage {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  renderer: THREE.WebGLRenderer;
  controls: OrbitControls;
  /** Clear everything previously added by a view. */
  clearContent(): void;
  content: THREE.Group;
  frameTo(radius: number): void;
  render(): void;
  dispose(): void;
}

export function createStage(canvas: HTMLCanvasElement): Stage {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  // Metal reflections produce values well above 1.0. Clipping them loses the
  // ball's colour in the bright areas; tone mapping rolls them off instead.
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0f1117);

  const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1000);
  // Set before OrbitControls is constructed so its first update agrees.
  camera.up.copy(UP);
  camera.position.set(3, -4, 2);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;

  // Low ambient: the environment below supplies most of the fill, and the
  // two together overexpose textured surfaces to flat white.
  scene.add(new THREE.AmbientLight(0xffffff, 0.12));
  // Modest: a directional light is a point at infinity, so on a metal it
  // reflects as a single hard highlight. Most of the illumination comes from
  // the environment below, which has area and reads far softer.
  const key = new THREE.DirectionalLight(0xffffff, 0.55);
  key.position.set(4, -5, 6);
  scene.add(key);

  // Metals need something to reflect. Metalness replaces diffuse shading with
  // reflection, so a metallic surface lit only by an ambient and a key light
  // renders nearly black. A procedurally generated room supplies reflections
  // without touching the background, which stays dark.
  const pmrem = new THREE.PMREMGenerator(renderer);
  const environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = environment;
  scene.environmentIntensity = 0.85;
  pmrem.dispose();

  // Reference frame: ground grid plus world axes at the origin.
  // GridHelper only ever builds in its own XZ plane, so rotate it into x-y.
  const grid = new THREE.GridHelper(10, 20, 0x3a4255, 0x232838);
  grid.rotation.x = Math.PI / 2;
  (grid.material as THREE.Material).transparent = true;
  (grid.material as THREE.Material).opacity = 0.5;
  scene.add(grid);
  scene.add(new THREE.AxesHelper(1.2));

  const content = new THREE.Group();
  scene.add(content);

  function resize(): void {
    const parent = canvas.parentElement;
    if (!parent) return;
    const { clientWidth: w, clientHeight: h } = parent;
    if (w === 0 || h === 0) return;
    // Re-read here, not just at construction: devicePixelRatio changes when the window moves
    // between displays of different density, and a stale ratio renders soft or at 4x the cost.
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  const observer = new ResizeObserver(resize);
  if (canvas.parentElement) observer.observe(canvas.parentElement);
  resize();

  return {
    scene,
    camera,
    renderer,
    controls,
    content,
    clearContent() {
      content.clear();
    },
    /** Place the camera so a sphere of `radius` metres just fills the view. */
    frameTo(radius: number) {
      const r = Math.max(radius, 1e-3);
      // Fit against whichever axis is tighter. Only the vertical field of
      // view is fixed; the horizontal one follows from the aspect ratio, so a
      // canvas taller than it is wide is limited horizontally instead.
      const vertical = (camera.fov * Math.PI) / 360;
      const horizontal = Math.atan(Math.tan(vertical) * camera.aspect);
      // Distance at which a sphere of radius r subtends that half-angle: the
      // view edge is tangent to the sphere, hence sine rather than tangent.
      const distance = (r * FRAMING_MARGIN) / Math.sin(Math.min(vertical, horizontal));
      // Three-quarter view from in front (-y) and above (+z), since z is up.
      camera.position.set(distance * 0.55, distance * -0.72, distance * 0.42);
      controls.target.set(0, 0, 0);
      camera.near = Math.max(0.01, distance / 1000);
      camera.far = distance * 20;
      camera.updateProjectionMatrix();
      controls.update();
    },
    render() {
      controls.update();
      renderer.render(scene, camera);
    },
    dispose() {
      observer.disconnect();
      controls.dispose();
      environment.dispose();
      renderer.dispose();
    },
  };
}
