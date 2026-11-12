/** Rigid-sphere view.
 *
 *  All motion comes from src/jax_physics/sphere_stuff.py via the Python
 *  backend. Nothing here synthesises rotation: with no trajectory loaded the
 *  view shows a static POSE PREVIEW, labelled as such.
 *
 *  Playback is separate from simulation, as on the oscillator tab. The frame
 *  loop only reads a trajectory that JAX already produced.
 */

import * as THREE from "three";
import type { Stage } from "../scene";
import { button, el, scalarField, vectorField } from "../dom";
import { assertUnitQuaternion, normalizeQuaternion, quatNorm, slerp, toThreeOrder } from "../quaternion";
import { lowerBound, PlaybackClock } from "../playback";
import type { QuatWXYZ, Trajectory, Vec3 } from "../types";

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
  private clock: PlaybackClock | null = null;

  private readonly position = vectorField("initial position x₀ (m)", [0, 0, 0.6]);
  private readonly velocity = vectorField("initial velocity v₀ (m/s)", [0, 0, 0]);
  private readonly quaternion = vectorField("initial orientation q₀ [w, x, y, z]", [1, 0, 0, 0], 0.05);
  // Lab frame, rad/s. A nonzero value here is what makes the sphere spin:
  // q̇ = ½ [0, ω] ⊗ q, so ω = 0 means the orientation never changes.
  private readonly omega = vectorField("initial angular velocity ω₀ (rad/s, lab)", [0, 0, 2], 0.1);
  private readonly duration = scalarField("duration (s)", 10, 0.5, 0.1);
  private readonly dt = scalarField("integration dt (s)", 0.01, 0.001, 0.0001);
  // A fixed model parameter, not state: it goes to SphereParams, and the
  // value the backend echoes back is what the sphere is drawn at.
  private readonly radius = scalarField("radius (m)", 0.5, 0.05, 0.01);
  private renderRadius = 0.5;
  private readonly speedInput = el("input", {
    type: "range", min: "0.1", max: "3", step: "0.1", value: "1",
  });
  private readonly status = el("p", { class: "status" }, ["pose preview — not a simulation"]);
  private readonly timeLabel = el("p", { class: "time" }, ["t = —"]);
  private readonly playButton = button("Start", () => this.togglePlay());

  constructor(private readonly stage: Stage) {
    this.playButton.disabled = true;
    this.speedInput.addEventListener("input", () => {
      if (this.clock) this.clock.speed = Number(this.speedInput.value);
    });

    this.panel.append(
      el("h2", {}, ["Rigid sphere"]),
      el("p", { class: "hint" }, [
        "Motion is computed by your JAX code in src/jax_physics/sphere_stuff.py.",
      ]),
      this.position.row,
      this.velocity.row,
      this.quaternion.row,
      this.omega.row,
      this.duration.row,
      this.dt.row,
      this.radius.row,
      el("label", { class: "field" }, [el("span", {}, ["playback speed"]), this.speedInput]),
      el("div", { class: "buttons" }, [
        button("Run simulation", () => void this.attemptSimulate()),
        this.playButton,
        button("Reset", () => this.reset()),
      ]),
      el("div", { class: "buttons" }, [
        button("Apply pose", () => this.applyPose()),
        button("Normalise", () => this.normalise()),
      ]),
      el("p", { class: "hint" }, [
        "“Apply pose” just previews q₀ as a static orientation. It is not a simulation.",
      ]),
      this.timeLabel,
      this.status,
      el("h3", {}, ["Conventions"]),
      el("ul", { class: "conventions" }, [
        el("li", {}, ["lab frame right-handed, +z up, +x right, +y into the screen"]),
        el("li", {}, ["+z up is the physics convention; Three.js defaults to +y and is reconfigured"]),
        el("li", {}, ["quaternion [w, x, y, z], unit norm, body → lab (active)"]),
        el("li", {}, ["angular velocity in the lab frame, rad/s"]),
        el("li", {}, ["“lab” is the fixed frame the scene is drawn in; the renderer calls it “world”"]),
        el("li", {}, ["Three.js uses (x, y, z, w); conversion lives in src/quaternion.ts"]),
      ]),
    );

    this.build();
    this.applyPose();
  }

  private build(): void {
    this.stage.clearContent();
    // Checkerboard so any change in orientation is obvious.
    this.sphere = new THREE.Mesh(
      new THREE.SphereGeometry(this.renderRadius, 64, 48),
      new THREE.MeshStandardMaterial({ map: checkerTexture(), roughness: 0.55 }),
    );
    // Body axes, so the body frame is visible against the fixed lab axes.
    this.sphere.add(new THREE.AxesHelper(this.renderRadius * 1.6));
    this.stage.content.add(this.sphere);
    this.stage.frameTo(this.renderRadius * 2.4);
  }

  /** Adopt a new drawn size. Callers that rebuild anyway pass rebuild=false. */
  private setRenderRadius(radius: number, rebuild = true): void {
    if (!Number.isFinite(radius) || radius <= 0 || radius === this.renderRadius) return;
    this.renderRadius = radius;
    if (rebuild) this.build();
  }

  private readQuaternion(): QuatWXYZ {
    const q = this.quaternion.read() as QuatWXYZ;
    return assertUnitQuaternion(q);
  }

  private applyPose(): void {
    if (!this.sphere) return;
    try {
      // Preview the radius too, so the field is not inert until a run.
      this.setRenderRadius(this.radius.read());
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

  /** Fetch one trajectory. This is the only place simulation happens.
   *  The backend answers 501 while sphere_stuff.py is unimplemented, and we
   *  say so rather than animating something invented. */
  private async attemptSimulate(): Promise<void> {
    this.setStatus("requesting sphere trajectory…", "busy");
    this.playButton.disabled = true;
    try {
      const response = await fetch("http://127.0.0.1:8000/api/sphere", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          position0: this.position.read(),
          velocity0: this.velocity.read(),
          orientation0: this.quaternion.read(),
          angular_velocity0: this.omega.read(),
          duration: this.duration.read(),
          dt: this.dt.read(),
          radius: this.radius.read(),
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
      // PlaybackClock needs velocities for its own sampling; the sphere view
      // reads orientation out of the trajectory itself, via showAt().
      this.clock = new PlaybackClock({
        times: body.times,
        positions: body.positions,
        velocities: body.velocities,
        meta: body.meta,
      } as Trajectory);
      this.clock.speed = Number(this.speedInput.value);
      // Draw at the radius the model actually ran with, not the input field.
      this.setRenderRadius(body.meta?.radius ?? this.radius.read(), false);
      this.drawPath(body.positions);
      this.playButton.disabled = false;
      this.playButton.textContent = "Start";
      this.showAt(body.times[0]);
      this.updateTimeLabel();
      const drift = body.meta?.max_quaternion_drift ?? 0;
      this.setStatus(
        `trajectory received — ${body.times.length} samples, dt = ${body.meta?.dt} s` +
          `  ·  max |q| drift ${drift.toExponential(1)}`,
        "ok",
      );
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

  private togglePlay(): void {
    if (!this.clock) return;
    this.clock.toggle();
    this.playButton.textContent = this.clock.playing ? "Pause" : "Resume";
  }

  private reset(): void {
    this.clock?.reset();
    this.playButton.textContent = "Start";
    if (this.clock) this.showAt(this.clock.time);
    this.updateTimeLabel();
  }

  /** Advances playback only; it never touches the integrator. */
  onFrame(wallClockDelta: number): void {
    if (!this.clock) return;
    const wasPlaying = this.clock.playing;
    this.clock.advance(wallClockDelta);
    if (wasPlaying && !this.clock.playing) {
      this.playButton.textContent = "Start";
    }
    this.showAt(this.clock.time);
    this.updateTimeLabel();
  }

  private updateTimeLabel(): void {
    if (!this.clock) return;
    this.timeLabel.textContent = `t = ${this.clock.time.toFixed(3)} s / ${this.clock.end.toFixed(2)} s`;
  }

  /** The path the sphere's centre travels, so translation is readable. */
  private drawPath(positions: Vec3[]): void {
    this.build();
    let extent = this.renderRadius;
    for (const p of positions) extent = Math.max(extent, Math.hypot(p[0], p[1], p[2]));
    if (positions.length > 1) {
      this.stage.content.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(positions.map((p) => new THREE.Vector3(...p))),
          new THREE.LineBasicMaterial({ color: 0x3d5a8a }),
        ),
      );
    }
    this.stage.frameTo(extent + this.renderRadius * 1.6);
  }

  private setStatus(text: string, kind: "ok" | "busy" | "error"): void {
    this.status.textContent = text;
    this.status.className = `status ${kind}`;
  }

  dispose(): void {
    this.stage.clearContent();
  }
}

/** Squares around the equator. Even, so the wrap seam lands on a cell edge. */
const CHECKER_COLUMNS = 16;
/** Squares pole to pole. Even, so the equator lands on a cell edge too. */
const CHECKER_ROWS = 8;

/** Black and white checkerboard, so rotation reads off the moving cells.
 *
 *  An even count in each direction matters: SphereGeometry's u wraps once
 *  around, so an odd column count would butt two same-coloured cells together
 *  at the seam and leave a visible stripe.
 *
 *  A checkerboard is rotationally symmetric in a way the old four-colour
 *  texture was not — a turn of two cells about the polar axis looks identical
 *  to no turn at all. The body AxesHelper is what keeps absolute orientation
 *  unambiguous.
 */
function checkerTexture(): THREE.CanvasTexture {
  const cell = 64;
  const canvas = document.createElement("canvas");
  canvas.width = CHECKER_COLUMNS * cell;
  canvas.height = CHECKER_ROWS * cell;
  const ctx = canvas.getContext("2d")!;

  for (let row = 0; row < CHECKER_ROWS; row++) {
    for (let column = 0; column < CHECKER_COLUMNS; column++) {
      ctx.fillStyle = (row + column) % 2 === 0 ? "#f4f6fa" : "#15181f";
      ctx.fillRect(column * cell, row * cell, cell, cell);
    }
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  // Crisp cell edges: smoothing a hard-edged checker only muddies it.
  texture.magFilter = THREE.NearestFilter;
  texture.anisotropy = 8;
  return texture;
}
