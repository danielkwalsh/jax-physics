/** Shared Three.js setup, reused by both views.
 *
 *  Three.js and our physics convention agree: right-handed, +x right, +y up,
 *  +z toward the viewer. No axis swap or sign flip is applied anywhere, so a
 *  physics position [x,y,z] is placed at Three.js (x,y,z) unchanged. Only a
 *  uniform metres-to-scene scale is used, and that is display-only.
 */

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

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

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0f1117);

  const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1000);
  camera.position.set(3, 2, 4);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;

  scene.add(new THREE.AmbientLight(0xffffff, 0.6));
  const key = new THREE.DirectionalLight(0xffffff, 1.1);
  key.position.set(4, 6, 5);
  scene.add(key);

  // Reference frame: ground grid plus world axes at the origin.
  const grid = new THREE.GridHelper(10, 20, 0x3a4255, 0x232838);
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
    /** Pull the camera back far enough that `radius` metres stay in frame. */
    frameTo(radius: number) {
      const r = Math.max(radius, 0.5);
      const distance = (r * 2.4) / Math.tan((camera.fov * Math.PI) / 360);
      camera.position.set(distance * 0.55, distance * 0.42, distance * 0.72);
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
      renderer.dispose();
    },
  };
}
