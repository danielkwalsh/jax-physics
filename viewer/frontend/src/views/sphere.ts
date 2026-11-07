/** Rigid-sphere view — SCAFFOLD ONLY.
 *
 *  There are no rotational dynamics here and none are synthesised. The view
 *  establishes the visual representation and the quaternion conventions so
 *  that a real JAX trajectory can be dropped in later via setTrajectory().
 *
 *  What works today: a static POSE PREVIEW from directly supplied values.
 *  That is not a simulation and is labelled as such in the UI.
 */

import * as THREE from "three";
import type { Stage } from "../scene";
import { button, el, vectorField } from "../dom";
import { assertUnitQuaternion, normalizeQuaternion, quatNorm, slerp, toThreeOrder } from "../quaternion";
import { lowerBound } from "../playback";
import type { QuatWXYZ, Vec3 } from "../types";

/** The trajectory shape the student will eventually produce in JAX.
 *  Mirrors viewer/backend/sphere.py::SphereTrajectory. */
export interface SphereTrajectory {
  times: number[];
  positions: Vec3[];
  orientations: QuatWXYZ[]; // [w, x, y, z]
}

export class SphereView {
  readonly id = "sphere";
  readonly panel = el("div", { class: "panel-body" });

  private sphere: THREE.Mesh | null = null;
  private trajectory: SphereTrajectory | null = null;

  private readonly position = vectorField("position (m)", [0, 0.6, 0]);
  private readonly quaternion = vectorField("orientation [w, x, y, z]", [1, 0, 0, 0], 0.05);
  private readonly status = el("p", { class: "status" }, ["pose preview — not a simulation"]);

  constructor(private readonly stage: Stage) {
    this.panel.append(
      el("h2", {}, ["Rigid sphere"]),
      el("p", { class: "warn" }, [
        "Scaffold. The dynamics are yours to implement — see src/jax_physics/sphere_stuff.py.",
      ]),
      el("h3", {}, ["Pose preview"]),
      el("p", { class: "hint" }, [
        "Sets a single static orientation. No integration happens; nothing moves on its own.",
      ]),
      this.position.row,
      this.quaternion.row,
      el("div", { class: "buttons" }, [
        button("Apply pose", () => this.applyPose()),
        button("Normalise", () => this.normalise()),
        button("Run simulation", () => void this.attemptSimulate()),
      ]),
      this.status,
      el("h3", {}, ["Conventions"]),
      el("ul", { class: "conventions" }, [
        el("li", {}, ["world frame right-handed, +x right, +y up, +z toward you"]),
        el("li", {}, ["quaternion [w, x, y, z], unit norm, body → world (active)"]),
        el("li", {}, ["angular velocity in the body frame, rad/s"]),
        el("li", {}, ["Three.js uses (x, y, z, w); conversion lives in src/quaternion.ts"]),
      ]),
    );

    this.build();
    this.applyPose();
  }

  private build(): void {
    this.stage.clearContent();
    // Asymmetric markings so any change in orientation is obvious.
    this.sphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.6, 64, 48),
      new THREE.MeshStandardMaterial({ map: asymmetricTexture(), roughness: 0.55 }),
    );
    // Body axes, so the body frame is visible against the world axes.
    this.sphere.add(new THREE.AxesHelper(0.95));
    this.stage.content.add(this.sphere);
    this.stage.frameTo(1.4);
  }

  private readQuaternion(): QuatWXYZ {
    const q = this.quaternion.read() as QuatWXYZ;
    return assertUnitQuaternion(q);
  }

  private applyPose(): void {
    if (!this.sphere) return;
    try {
      const q = this.readQuaternion();
      const p = this.position.read();
      this.sphere.position.set(p[0], p[1], p[2]);
      // Physics [w,x,y,z] -> Three.js (x,y,z,w). Never reorder inline.
      this.sphere.quaternion.set(...toThreeOrder(q));
      this.setStatus(`pose preview — not a simulation · |q| = ${quatNorm(q).toFixed(6)}`, "ok");
    } catch (error) {
      this.setStatus(error instanceof Error ? error.message : String(error), "error");
    }
  }

  private normalise(): void {
    const raw = this.quaternion.read() as QuatWXYZ;
    try {
      const unit = normalizeQuaternion(raw);
      const inputs = this.quaternion.row.querySelectorAll("input");
      unit.forEach((c, i) => ((inputs[i] as HTMLInputElement).value = c.toFixed(6)));
      this.applyPose();
    } catch (error) {
      this.setStatus(error instanceof Error ? error.message : String(error), "error");
    }
  }

  /** Honest wiring: the request is real and will start working the moment
   *  src/jax_physics/sphere_stuff.py is implemented. Until then the backend
   *  answers 501 and we say so rather than animating something invented. */
  private async attemptSimulate(): Promise<void> {
    this.setStatus("requesting sphere trajectory…", "busy");
    const position = this.position.read();
    const orientation = this.quaternion.read();
    try {
      const response = await fetch("http://127.0.0.1:8000/api/sphere", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          position0: position,
          velocity0: [0, 0, 0],
          orientation0: orientation,
          angular_velocity0: [0, 0, 0],
          duration: 10,
          dt: 0.01,
        }),
      });
      const body = await response.json().catch(() => ({}));

      if (response.status === 501) {
        this.setStatus(
          `not implemented yet — write src/jax_physics/sphere_stuff.py (${body.detail ?? ""})`,
          "error",
        );
        return;
      }
      if (!response.ok) {
        this.setStatus(`backend rejected the request: ${body.detail ?? response.statusText}`, "error");
        return;
      }

      this.setTrajectory({
        times: body.times,
        positions: body.positions,
        orientations: body.orientations,
      });
      this.showAt(body.times[0]);
      this.setStatus(`trajectory received — ${body.times.length} samples`, "ok");
    } catch (error) {
      // A rejected fetch cannot tell "server is down" apart from "server
      // replied but the browser blocked it". Ask /api/health before blaming
      // the former, otherwise this reports the wrong cause.
      const reachable = await fetch("http://127.0.0.1:8000/api/health")
        .then((r) => r.ok)
        .catch(() => false);
      this.setStatus(
        reachable
          ? `backend is up but the request failed — check its terminal for a traceback (${error})`
          : "no Python backend running — start it with: uv run --group viewer " +
              "uvicorn viewer.backend.server:app --port 8000",
        "error",
      );
    }
  }

  /** Accept a real trajectory once the student produces one. Unused today. */
  setTrajectory(trajectory: SphereTrajectory | null): void {
    this.trajectory = trajectory;
  }

  /** Display-only pose lookup with SLERP between supplied samples.
   *  Interpolation smooths rendering; it is not integration. */
  showAt(time: number): void {
    if (!this.trajectory || !this.sphere) return;
    const { times, positions, orientations } = this.trajectory;
    const i = lowerBound(times, time);
    const j = Math.min(i + 1, times.length - 1);
    const span = times[j] - times[i];
    const alpha = span > 0 ? (time - times[i]) / span : 0;

    const q = alpha > 0 ? slerp(orientations[i], orientations[j], alpha) : orientations[i];
    const p = positions[i];
    this.sphere.position.set(p[0], p[1], p[2]);
    this.sphere.quaternion.set(...toThreeOrder(q));
  }

  onFrame(_wallClockDelta: number): void {
    // Nothing animates: there is no sphere model yet, and none is invented.
  }

  private setStatus(text: string, kind: "ok" | "busy" | "error"): void {
    this.status.textContent = text;
    this.status.className = `status ${kind}`;
  }

  dispose(): void {
    this.stage.clearContent();
  }
}

/** Four coloured quadrants plus a dot grid, so rotation is unmistakable. */
function asymmetricTexture(): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size / 2;
  const ctx = canvas.getContext("2d")!;

  const bands = ["#2b3550", "#c2604a", "#3f7f6a", "#b9a14e"];
  bands.forEach((colour, i) => {
    ctx.fillStyle = colour;
    ctx.fillRect((i * size) / 4, 0, size / 4, size / 2);
  });

  ctx.fillStyle = "#f2f4f8";
  ctx.font = "bold 92px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("+Z", size * 0.125, size * 0.25);
  ctx.fillText("+X", size * 0.375, size * 0.25);
  ctx.fillText("−Z", size * 0.625, size * 0.25);
  ctx.fillText("−X", size * 0.875, size * 0.25);

  // Single white cap marker so the poles are distinguishable too.
  ctx.beginPath();
  ctx.arc(size * 0.5, 18, 26, 0, Math.PI * 2);
  ctx.fill();

  return new THREE.CanvasTexture(canvas);
}
