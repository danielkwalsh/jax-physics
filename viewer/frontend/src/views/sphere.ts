/** Rigid-sphere view.
 *
 *  All motion comes from src/jax_physics/sphere_on_turntable.py via the Python
 *  backend. Nothing here synthesises rotation: with no trajectory loaded the
 *  view shows a static POSE PREVIEW, labelled as such.
 *
 *  Playback is separate from simulation, as on the oscillator tab. The frame
 *  loop only reads a trajectory that JAX already produced.
 */

import * as THREE from "three";
import ballTextureUrl from "../textures/red_and_yellow_RD.png";
import type { Stage } from "../scene";
import { button, detailText, el, rangeField, scalarField, speedField, vectorField } from "../dom";
import { assertUnitQuaternion, normalizeQuaternion, quatNorm, slerp, toThreeOrder } from "../quaternion";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { OmegaPlot, TRACES, type TraceName } from "../omegaPlot";
import { lowerBound, PlaybackClock } from "../playback";
import type { QuatWXYZ, Trajectory, Vec3 } from "../types";

/** The trajectory shape the student will eventually produce in JAX.
 *  Mirrors viewer/backend/sphere.py::SphereTrajectory. */
export interface SphereTrajectory {
  times: number[];
  positions: Vec3[];
  orientations: QuatWXYZ[]; // [w, x, y, z]
  /** Turntable rotation about +z, radians, one per sample. */
  turntableAngles: number[];
  /** Ball angular velocity in the lab frame, rad/s, one per sample. Drawn as an arrow; never integrated here. */
  angularVelocities: Vec3[];
}

/** Sizes the simulation was run with. Never chosen by the renderer: every
 *  field here is echoed back in the response meta, so what is drawn matches
 *  what was integrated. The defaults only cover the pose preview. */
interface Geometry {
  ballRadius: number;
  turntableRadius: number;
  turntableThickness: number;
  /** Centre of the disk in the lab frame, from the student's params. */
  turntablePosition: Vec3;
}

/** The small-turntable experiment. These are also the panel's default values, so the
 *  "Turntable preset" button restores them after the fields have been edited. */
const BALL_RADIUS = 0.02;

/** Slider range of each sine-series coefficient (rad/s). The number of modes is the length of the preset's list. */
const MODE_LIMIT = 3;

const TURNTABLE_PRESET = {
  // Resting on the table top (z = 0): the centre sits one radius above it.
  position: [0.2, 0, BALL_RADIUS],
  velocity: [0, 0, 0],
  quaternion: [1, 0, 0, 0],
  omega: [100, 0, 0],
  turntableAngle: 0,
  duration: 10,
  dt: 0.001,
  ballRadius: BALL_RADIUS,
  ballMass: 0.024,
  turntableRadius: 0.32,
  turntableThickness: 0.01,
  turntableSpin: 9,
  // The control drive runs from t_c = 0 to t_end = 8 s: an affine ramp from the start spin to the final spin, plus
  // the sine series over the same span. The spin then holds the final value for the last 2 s of the run. The coefficients are what an optimiser run produced for the
  // previous drive, kept to the three decimals the sliders display; they are a starting point, not an optimum.
  modulate: true,
  controlStart: 0,
  controlEnd: 8,
  controlStartOmega: 10,
  controlFinalOmega: 9,
  modes: [
    -0.515, 0.108, 0.766, 0.574, 0.48, 0.458, 0.356, 0.279, 0.109, 0.038,
    -0.031, -0.153, -0.22, -0.325, -0.316, -0.353, -0.47, -0.378, -0.223, -0.427,
  ],
  // Where the optimiser tries to steer the ball: back to where it started, resting on the table.
  targetPosition: [0.2, 0, BALL_RADIUS],
  optimiserIterations: 1000,
};

/** Sine-series modes offered for the turntable spin. */
const MODE_COUNT = TURNTABLE_PRESET.modes.length;

const DEFAULT_GEOMETRY: Geometry = {
  ballRadius: TURNTABLE_PRESET.ballRadius,
  turntableRadius: TURNTABLE_PRESET.turntableRadius,
  turntableThickness: TURNTABLE_PRESET.turntableThickness,
  turntablePosition: [0, 0, -TURNTABLE_PRESET.turntableThickness / 2],
};

export class SphereView {
  readonly id = "sphere";
  readonly panel = el("div", { class: "panel-body" });

  private sphere: THREE.Mesh | null = null;
  private turntable: THREE.Group | null = null;
  // Display-only: where the optimiser is asked to put the ball's centre. Follows the target-position field.
  private targetMarker: THREE.Group | null = null;
  // Display-only arrow at the ball centre along the simulated ball omega. Direction and length come from the
  // backend's ball_angular_velocities; the renderer only scales the length to fit the scene.
  private omegaArrow: THREE.ArrowHelper | null = null;
  private omegaMax = 0;
  private readonly omegaToggle = el("input", { type: "checkbox" });
  private trajectory: SphereTrajectory | null = null;
  private clock: PlaybackClock | null = null;

  private readonly position = vectorField("initial ball position x₀ (m)", TURNTABLE_PRESET.position);
  private readonly velocity = vectorField("initial velocity v₀ (m/s)", TURNTABLE_PRESET.velocity);
  private readonly quaternion = vectorField("initial orientation q₀ [w, x, y, z]", TURNTABLE_PRESET.quaternion, 0.05);
  // Lab frame, rad/s. A nonzero value here is what makes the sphere spin:
  // q̇ = ½ [0, ω] ⊗ q, so ω = 0 means the orientation never changes.
  private readonly omega = vectorField("initial angular velocity ω₀ (rad/s, lab)", TURNTABLE_PRESET.omega, 0.1);
  private readonly duration = scalarField("duration (s)", TURNTABLE_PRESET.duration, 0.5, 0.1);
  private readonly dt = scalarField("integration dt (s)", TURNTABLE_PRESET.dt, 0.001, 0.0001);
  // Fixed model parameters, not state: these go to TurntableParams, and the
  // values the backend echoes back are what the scene is drawn at.
  private readonly ballRadius = scalarField("ball radius (m)", TURNTABLE_PRESET.ballRadius, 0.05, 0.01);
  // Affects the dynamics only; nothing about the ball is drawn differently.
  private readonly ballMass = scalarField("ball mass (kg)", TURNTABLE_PRESET.ballMass, 0.05, 0.001);
  private readonly turntableRadius = scalarField("turntable radius (m)", TURNTABLE_PRESET.turntableRadius, 0.1, 0.01);
  private readonly turntableThickness = scalarField("turntable thickness (m)", TURNTABLE_PRESET.turntableThickness, 0.01, 0.001);
  private readonly turntableSpin = scalarField("turntable ω (rad/s, +z)", TURNTABLE_PRESET.turntableSpin, 0.1);
  // Optional control of the spin from t_c: an affine ramp plus a sine series. Off means the request omits it entirely,
  // so the backend runs the plain constant-spin model rather than a series whose coefficients happen to be zero.
  private readonly modulationToggle = el("input", { type: "checkbox" });
  private readonly controlStart = scalarField("start t_c (s)", TURNTABLE_PRESET.controlStart, 1, 0);
  private readonly controlEnd = scalarField("end t_end (s)", TURNTABLE_PRESET.controlEnd, 1, 0.001);
  private readonly controlStartOmega = scalarField("start spin ω_start (rad/s)", TURNTABLE_PRESET.controlStartOmega, 0.1);
  private readonly controlFinalOmega = scalarField("final spin ω_end (rad/s)", TURNTABLE_PRESET.controlFinalOmega, 0.1);
  private readonly modes = Array.from({ length: MODE_COUNT }, (_, i) =>
    rangeField(`mode ${i + 1}: b${i + 1} (rad/s)`, -MODE_LIMIT, MODE_LIMIT, 0.05, TURNTABLE_PRESET.modes[i], 3),
  );
  private readonly modulation = el("fieldset", { class: "modulation" });
  // The optimiser tunes the mode coefficients to steer the ball to a target; it only fills the sliders.
  private readonly targetPosition = vectorField("optimiser target position (m)", TURNTABLE_PRESET.targetPosition);
  private readonly iterations = scalarField("optimiser iterations", TURNTABLE_PRESET.optimiserIterations, 10, 1);
  private optimiseButton: HTMLButtonElement | null = null;
  private readonly turntableAngle = scalarField("initial turntable angle (rad)", TURNTABLE_PRESET.turntableAngle, 0.1);
  private geometry: Geometry = { ...DEFAULT_GEOMETRY };
  private readonly speed = speedField((speed) => {
    if (this.clock) this.clock.speed = speed;
  });
  private readonly status = el("p", { class: "status" }, ["pose preview — not a simulation"]);
  private readonly timeLabel = el("p", { class: "time" }, ["t = —"]);
  private readonly omegaPlot = new OmegaPlot();
  private paths: Record<TraceName, Vec3[]> | null = null;
  private pathLines: Line2[] = [];
  private readonly playButton = button("Start", () => this.togglePlay());

  constructor(private readonly stage: Stage) {
    this.playButton.disabled = true;
    this.modulationToggle.checked = TURNTABLE_PRESET.modulate; // before buildModulation reads it to enable the fieldset

    this.panel.append(
      el("h2", {}, ["Rigid sphere"]),
      el("p", { class: "hint" }, [
        "Motion is computed by your JAX code in src/jax_physics/sphere_on_turntable.py.",
      ]),
      this.position.row,
      this.velocity.row,
      this.quaternion.row,
      this.omega.row,
      this.turntableAngle.row,
      this.duration.row,
      this.dt.row,
      this.ballRadius.row,
      this.ballMass.row,
      this.turntableRadius.row,
      this.turntableThickness.row,
      this.turntableSpin.row,
      this.buildModulation(),
      this.speed.row,
      el("label", { class: "field toggle" }, [el("span", {}, ["show ball ω vector"]), this.omegaToggle]),
      el("div", { class: "buttons" }, [
        button("Run simulation", () => void this.attemptSimulate()),
        this.playButton,
        button("Reset", () => this.reset()),
      ]),
      el("div", { class: "buttons" }, [
        button("Apply pose", () => this.applyPose()),
        button("Normalise", () => this.normalise()),
      ]),
      el("div", { class: "buttons" }, [button("Turntable preset", () => this.applyPreset())]),
      el("p", { class: "hint" }, [
        "“Apply pose” just previews q₀ as a static orientation. It is not a simulation.",
      ]),
      this.timeLabel,
      this.status,
      this.omegaPlot.element,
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

    // "input" bubbles up from the three number inputs inside the row.
    this.targetPosition.row.addEventListener("input", () => this.updateTargetMarker());
    this.omegaPlot.onVisibilityChange = () => this.drawPaths();
    this.omegaToggle.checked = true;
    this.omegaToggle.addEventListener("change", () => {
      if (this.clock) this.showAt(this.clock.time);
    });
    this.build();
    this.frameToApparatus();
    this.applyPose();
  }

  /** The opt-in block. Its inputs are inert while the checkbox is off (a disabled fieldset disables them all). */
  private buildModulation(): HTMLElement {
    this.modulation.append(
      el("p", { class: "hint" }, [
        "Before t_c the spin is the constant above. From t_c to t_end, with τ = t − t_c and L = t_end − t_c: " +
          "spin = ω_start + (ω_end − ω_start) τ/L + Σ bₖ sin(kπτ/L). The sines vanish at both ends, so the spin " +
          "starts at ω_start and reaches ω_end at t_end, then holds ω_end. The optimiser fits both spins and the " +
          "bₖ; t_c and t_end are fixed. Computed by your JAX code.",
      ]),
      this.controlStart.row,
      this.controlEnd.row,
      this.controlStartOmega.row,
      this.controlFinalOmega.row,
      ...this.modes.map((mode) => mode.row),
      el("div", { class: "buttons" }, [button("Zero all modes", () => this.zeroModes())]),
    );
    const sync = () => {
      this.modulation.disabled = !this.modulationToggle.checked;
    };
    this.modulationToggle.addEventListener("change", sync);
    sync();
    this.optimiseButton = button("Optimise coefficients", () => void this.attemptOptimise());
    return el("div", {}, [
      el("label", { class: "field toggle" }, [el("span", {}, ["modulate turntable spin"]), this.modulationToggle]),
      this.modulation,
      // Outside the fieldset on purpose: optimising switches modulation on, so it works from the off state.
      this.targetPosition.row,
      this.iterations.row,
      el("div", { class: "buttons" }, [this.optimiseButton]),
    ]);
  }

  /** All modes to zero, and the sliders back to their default range. */
  private zeroModes(): void {
    this.modes.forEach((mode) => {
      mode.setLimits(-MODE_LIMIT, MODE_LIMIT);
      mode.write(0);
    });
  }

  /** The fields every backend request carries: the initial state and the fixed model parameters. */
  private baseRequest(): Record<string, unknown> {
    return {
      position0: this.position.read(),
      velocity0: this.velocity.read(),
      orientation0: this.quaternion.read(),
      angular_velocity0: this.omega.read(),
      turntable_angle0: this.turntableAngle.read(),
      duration: this.duration.read(),
      dt: this.dt.read(),
      ball_radius: this.ballRadius.read(),
      ball_mass: this.ballMass.read(),
      turntable_radius: this.turntableRadius.read(),
      turntable_thickness: this.turntableThickness.read(),
      turntable_angular_velocity: this.turntableSpin.read(),
    };
  }

  /** Ask the model's optimiser for coefficients that steer the ball to the target, then put them in the sliders.
   *  The sliders start the search, the result replaces them, and nothing is simulated or clamped here. */
  private async attemptOptimise(): Promise<void> {
    this.setStatus("optimising coefficients…", "busy");
    if (this.optimiseButton) this.optimiseButton.disabled = true;
    try {
      const response = await fetch("http://127.0.0.1:8000/api/sphere/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...this.baseRequest(),
          control_coefficients: this.modes.map((mode) => mode.read()),
          t_control: this.controlStart.read(),
          t_control_end: this.controlEnd.read(),
          control_start_omega: this.controlStartOmega.read(),
          control_final_omega: this.controlFinalOmega.read(),
          target_position: this.targetPosition.read(),
          num_iterations: Math.round(this.iterations.read()),
        }),
      });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) {
        this.setStatus(`optimiser failed: ${detailText(body.detail, response.statusText)}`, "error");
        return;
      }
      const found: unknown = body.control_coefficients;
      const foundStartOmega: unknown = body.control_start_omega;
      const foundFinalOmega: unknown = body.control_final_omega;
      const losses: unknown = body.losses;
      if (
        typeof foundStartOmega !== "number" || !Number.isFinite(foundStartOmega) ||
        typeof foundFinalOmega !== "number" || !Number.isFinite(foundFinalOmega) ||
        !Array.isArray(found) || found.length !== this.modes.length || !found.every(Number.isFinite) ||
        !Array.isArray(losses) || losses.length === 0
      ) {
        this.setStatus("optimiser response was malformed", "error");
        return;
      }

      // Widen, never clamp: a coefficient outside the slider range must still reach the simulation as found.
      const largest = Math.max(...found.map(Math.abs));
      const widened = largest > MODE_LIMIT;
      const limit = widened ? Math.ceil(largest * 1.1 * 10) / 10 : MODE_LIMIT;
      this.modes.forEach((mode, i) => {
        mode.setLimits(-limit, limit);
        mode.write(found[i]);
      });
      this.controlStartOmega.write(foundStartOmega);
      this.controlFinalOmega.write(foundFinalOmega);
      this.modulationToggle.checked = true;
      this.modulation.disabled = false;

      const first = losses[0] as number;
      const last = losses[losses.length - 1] as number;
      this.setStatus(
        `optimised: loss ${first.toPrecision(4)} → ${last.toPrecision(4)} over ${losses.length} iterations` +
          `; ω_start = ${foundStartOmega.toPrecision(4)}, ω_end = ${foundFinalOmega.toPrecision(4)}` +
          (widened ? `; sliders widened to ±${limit}` : "") +
          ". Press Run to simulate.",
        "ok",
      );
    } catch (error) {
      this.setStatus(error instanceof Error ? error.message : String(error), "error");
    } finally {
      if (this.optimiseButton) this.optimiseButton.disabled = false;
    }
  }

  /** Extra request fields; empty when modulation is off, so the plain model is what runs. */
  private modulationPayload(): Record<string, unknown> {
    if (!this.modulationToggle.checked) return {};
    return {
      control_coefficients: this.modes.map((mode) => mode.read()),
      t_control: this.controlStart.read(),
      t_control_end: this.controlEnd.read(),
      control_start_omega: this.controlStartOmega.read(),
      control_final_omega: this.controlFinalOmega.read(),
    };
  }

  /** Fill every input from TURNTABLE_PRESET and preview them. Does not run a simulation. */
  private applyPreset(): void {
    const p = TURNTABLE_PRESET;
    this.position.write(p.position);
    this.velocity.write(p.velocity);
    this.quaternion.write(p.quaternion);
    this.omega.write(p.omega);
    this.turntableAngle.write(p.turntableAngle);
    this.duration.write(p.duration);
    this.dt.write(p.dt);
    this.ballRadius.write(p.ballRadius);
    this.ballMass.write(p.ballMass);
    this.turntableRadius.write(p.turntableRadius);
    this.turntableThickness.write(p.turntableThickness);
    this.turntableSpin.write(p.turntableSpin);
    this.modulationToggle.checked = p.modulate;
    this.modulation.disabled = !p.modulate;
    this.controlStart.write(p.controlStart);
    this.controlEnd.write(p.controlEnd);
    this.controlStartOmega.write(p.controlStartOmega);
    this.controlFinalOmega.write(p.controlFinalOmega);
    this.modes.forEach((mode, i) => {
      mode.setLimits(-MODE_LIMIT, MODE_LIMIT);
      mode.write(p.modes[i]);
    });
    this.targetPosition.write(p.targetPosition);
    this.updateTargetMarker(); // programmatic writes do not fire "input"
    this.iterations.write(p.optimiserIterations);
    this.applyPose(); // previews the new sizes, re-framing because the apparatus changed
  }

  private build(): void {
    this.stage.clearContent();
    const { ballRadius, turntableRadius, turntableThickness, turntablePosition } = this.geometry;

    // Irregular pattern so any change in orientation is visible.
    this.sphere = new THREE.Mesh(
      new THREE.SphereGeometry(ballRadius, 64, 48),
      new THREE.MeshStandardMaterial({ map: ballMap(), roughness: 0.55 }),
    );
    // Body axes, so the body frame is visible against the fixed lab axes.
    this.sphere.add(new THREE.AxesHelper(ballRadius * 1.6));
    this.stage.content.add(this.sphere);

    // CylinderGeometry's axis is +y, so lay it down onto the lab's +z. The
    // turntable then spins about its own local y, which is the lab's z.
    const disk = new THREE.Mesh(
      new THREE.CylinderGeometry(turntableRadius, turntableRadius, turntableThickness, 128),
      // Material order is [side, top, bottom]. The rim gets plain steel: the
      // brushing is concentric in UV space, which is right for the caps and
      // meaningless once wrapped around the edge.
      [steelMaterial(false), steelMaterial(true), steelMaterial(true)],
    );
    disk.rotation.x = Math.PI / 2;
    this.turntable = new THREE.Group();
    this.turntable.add(disk);
    this.turntable.position.set(...turntablePosition);
    this.stage.content.add(this.turntable);

    this.buildTargetMarker();
    this.buildOmegaArrow();
  }

  /** White, drawn through the ball so it stays visible while its root is inside the sphere. Hidden until
   *  showAt() places it, because with no trajectory there is no omega to show. */
  private buildOmegaArrow(): void {
    const colour = 0xffffff;
    this.omegaArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 1, colour);
    this.omegaArrow.visible = false;
    this.omegaArrow.renderOrder = 10;
    for (const part of [this.omegaArrow.line, this.omegaArrow.cone]) {
      const material = part.material as THREE.Material;
      material.depthTest = false;
    }
    this.stage.content.add(this.omegaArrow);
  }

  /** A green wireframe sphere the size of the ball, with a dot at its centre: where the optimiser wants the ball.
   *  It is never moved by playback, and the optimiser neither reads nor writes it. */
  private buildTargetMarker(): void {
    const { ballRadius } = this.geometry;
    const colour = 0x4ade80;
    this.targetMarker = new THREE.Group();
    this.targetMarker.add(
      new THREE.Mesh(
        new THREE.SphereGeometry(ballRadius, 20, 14),
        new THREE.MeshBasicMaterial({ color: colour, wireframe: true, transparent: true, opacity: 0.55 }),
      ),
      new THREE.Mesh(
        new THREE.SphereGeometry(ballRadius * 0.18, 16, 12),
        new THREE.MeshBasicMaterial({ color: colour }),
      ),
    );
    this.stage.content.add(this.targetMarker);
    this.updateTargetMarker();
  }

  /** Move the marker to the target-position field. A half-typed or non-finite value hides it instead of
   *  placing it at NaN. */
  private updateTargetMarker(): void {
    if (!this.targetMarker) return;
    const p = this.targetPosition.read();
    const valid = p.length === 3 && p.every(Number.isFinite);
    this.targetMarker.visible = valid;
    if (valid) this.targetMarker.position.set(p[0], p[1], p[2]);
  }

  /** Point the camera at the apparatus. Deliberately not called on a run: a
   *  run reuses whatever view the user has orbited to. */
  private frameToApparatus(): void {
    const { ballRadius, turntableRadius, turntablePosition } = this.geometry;
    // The true extent of the apparatus; frameTo supplies the margin.
    this.stage.frameTo(Math.max(Math.hypot(...turntablePosition) + turntableRadius, ballRadius));
  }

  /** Adopt new drawn sizes. Callers that rebuild anyway pass rebuild=false. */
  private setGeometry(geometry: Partial<Geometry>, rebuild = true): void {
    const next = { ...this.geometry, ...geometry };
    if (JSON.stringify(next) === JSON.stringify(this.geometry)) return;
    this.geometry = next;
    if (rebuild) {
      // A size change is a deliberate edit to the apparatus, so re-frame.
      this.build();
      this.frameToApparatus();
    }
  }

  /** Read the geometry fields, for previewing before a run. */
  private geometryFromInputs(): Partial<Geometry> {
    const thickness = this.turntableThickness.read();
    return {
      ballRadius: this.ballRadius.read(),
      turntableRadius: this.turntableRadius.read(),
      turntableThickness: thickness,
      // Mirrors the student's turntable_position property so the preview
      // matches. After a run the real value arrives in meta and wins.
      turntablePosition: [0, 0, -thickness / 2],
    };
  }

  /** Display-only: rotate the disk about the lab +z axis. */
  private setTurntableAngle(angle: number): void {
    if (this.turntable) this.turntable.rotation.z = angle;
  }

  private readQuaternion(): QuatWXYZ {
    const q = this.quaternion.read() as QuatWXYZ;
    return assertUnitQuaternion(q);
  }

  private applyPose(): void {
    if (!this.sphere) return;
    try {
      // Preview the geometry too, so the fields are not inert until a run.
      this.setGeometry(this.geometryFromInputs());
      this.setTurntableAngle(this.turntableAngle.read());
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
   *  The backend answers 501 while sphere_on_turntable.py is unimplemented, and we
   *  say so rather than animating something invented. */
  private async attemptSimulate(): Promise<void> {
    this.setStatus("requesting sphere trajectory…", "busy");
    this.playButton.disabled = true;
    try {
      const response = await fetch("http://127.0.0.1:8000/api/sphere", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...this.baseRequest(), ...this.modulationPayload() }),
      });
      const body = await response.json().catch(() => ({}));

      if (response.status === 501) {
        this.setStatus(
          `not implemented yet — write src/jax_physics/sphere_on_turntable.py (${body.detail ?? ""})`,
          "error",
        );
        return;
      }
      if (!response.ok) {
        this.setStatus(`backend rejected the request: ${detailText(body.detail, response.statusText)}`, "error");
        return;
      }

      // The spin the model actually applied, sampled by the backend. A missing or mismatched array is an error,
      // never something to patch over.
      if (!Array.isArray(body.turntable_angular_velocities) || !Array.isArray(body.turntable_angular_velocities_constant)) {
        this.setStatus(
          "backend response is missing turntable_angular_velocities or turntable_angular_velocities_constant",
          "error",
        );
        return;
      }
      this.omegaPlot.set(body.times, body.turntable_angular_velocities, body.turntable_angular_velocities_constant);
      const omegas: unknown = body.ball_angular_velocities;
      if (
        !Array.isArray(omegas) || omegas.length !== body.times.length ||
        !omegas.every((w) => Array.isArray(w) && w.length === 3 && w.every(Number.isFinite))
      ) {
        this.setStatus("backend response has a missing or malformed ball_angular_velocities", "error");
        return;
      }

      this.setTrajectory({
        times: body.times,
        positions: body.ball_positions,
        orientations: body.ball_orientations,
        turntableAngles: body.turntable_angles,
        angularVelocities: body.ball_angular_velocities,
      });
      // PlaybackClock needs velocities for its own sampling; the sphere view
      // reads orientation out of the trajectory itself, via showAt().
      this.clock = new PlaybackClock({
        times: body.times,
        positions: body.ball_positions,
        velocities: body.ball_velocities,
        meta: body.meta,
      } as Trajectory);
      this.clock.speed = this.speed.read();
      // Draw at the sizes the model actually ran with, not the input fields.
      this.setGeometry(
        {
          ballRadius: body.meta?.ball_radius,
          turntableRadius: body.meta?.turntable_radius,
          turntableThickness: body.meta?.turntable_thickness,
          turntablePosition: body.meta?.turntable_position,
        },
        false,
      );
      if (!Array.isArray(body.ball_positions_constant) || body.ball_positions_constant.length < 2) {
        this.setStatus("backend response is missing ball_positions_constant", "error");
        return;
      }
      this.paths = { fourier: body.ball_positions, constant: body.ball_positions_constant };
      this.build();
      this.drawPaths();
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
    this.omegaMax = trajectory ? Math.max(...trajectory.angularVelocities.map((w) => Math.hypot(...w))) : 0;
  }

  /** Display-only pose lookup with SLERP between supplied samples.
   *  Interpolation smooths rendering; it is not integration. */
  showAt(time: number): void {
    if (!this.trajectory || !this.sphere) return;
    const { times, positions, orientations, turntableAngles } = this.trajectory;
    const i = lowerBound(times, time);
    const j = Math.min(i + 1, times.length - 1);
    const span = times[j] - times[i];
    const alpha = span > 0 ? (time - times[i]) / span : 0;

    const q = alpha > 0 ? slerp(orientations[i], orientations[j], alpha) : orientations[i];
    const p = positions[i];
    this.sphere.position.set(p[0], p[1], p[2]);
    this.sphere.quaternion.set(...toThreeOrder(q));
    // Lerp between integrated angles. Display-only smoothing, like the SLERP
    // above: the angles themselves came from the simulation.
    const angle = turntableAngles[i] + alpha * (turntableAngles[j] - turntableAngles[i]);
    this.setTurntableAngle(angle);
    this.showOmegaArrow(i, j, alpha);
    this.omegaPlot.setTime(time);
  }

  /** Lerp the simulated omega between samples (display-only, like the SLERP) and aim the arrow with it. The longest
   *  omega in the run is drawn four ball radii long; lengths are proportional to |ω| and are not a unit. */
  private showOmegaArrow(i: number, j: number, alpha: number): void {
    const arrow = this.omegaArrow;
    if (!arrow || !this.trajectory || !this.sphere) return;
    const wi = this.trajectory.angularVelocities[i];
    const wj = this.trajectory.angularVelocities[j];
    const w = new THREE.Vector3(...wi).lerp(new THREE.Vector3(...wj), alpha);
    const speed = w.length();
    arrow.visible = this.omegaToggle.checked && speed > 0 && this.omegaMax > 0;
    if (!arrow.visible) return;
    const length = (speed / this.omegaMax) * 4 * this.geometry.ballRadius;
    arrow.position.copy(this.sphere.position);
    arrow.setDirection(w.divideScalar(speed));
    arrow.setLength(length, Math.min(0.4 * length, this.geometry.ballRadius), Math.min(0.2 * length, 0.5 * this.geometry.ballRadius));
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

  /** The paths the sphere's centre travels, one per drive, coloured like the ω(t) plot. Which are shown follows
   *  the plot's toggle. The ball itself animates the applied (Fourier-enhanced) run. */
  private drawPaths(): void {
    for (const line of this.pathLines) {
      this.stage.content.remove(line);
      line.geometry.dispose();
      (line.material as THREE.Material).dispose();
    }
    this.pathLines = [];
    if (!this.paths) return;
    for (const trace of this.omegaPlot.visible()) {
      // Line2, not THREE.Line: a plain GL line is always one pixel wide, which vanishes against the pale platter.
      const geometry = new LineGeometry();
      geometry.setPositions(this.paths[trace].flat());
      const material = new LineMaterial({ color: TRACES[trace].colour, linewidth: PATH_WIDTH_PX });
      const line = new Line2(geometry, material);
      // LineMaterial needs the drawing-buffer size to turn pixels into clip space; it does not read it itself.
      const size = new THREE.Vector2();
      line.onBeforeRender = (renderer) => {
        renderer.getDrawingBufferSize(size);
        material.resolution.set(size.x, size.y);
      };
      this.pathLines.push(line);
      this.stage.content.add(line);
    }
  }

  private setStatus(text: string, kind: "ok" | "busy" | "error"): void {
    this.status.textContent = text;
    this.status.className = `status ${kind}`;
  }

  dispose(): void {
    this.stage.clearContent();
  }
}

/** Width of the ball-centre paths, in pixels of the drawing buffer. */
const PATH_WIDTH_PX = 4;

/** How heavily the platter is marked at the hub and at the rim, on 0..1.
 *
 *  The two ends are joined by a quadratic in radius, so most of the change
 *  happens near the centre and the outer disc stays fairly even. Equal values
 *  give uniform brushing; a larger centre than rim inverts the gradient.
 */
const MARKING_AT_CENTRE = 0.2;
const MARKING_AT_RIM = 1.0;

let cachedSteelRoughness: THREE.Texture | null = null;

/** Roughness map for the turntable: circular brushing plus stray scratches.
 *
 *  A roughness map, not a colour map. Steel's appearance comes from how
 *  sharply it reflects rather than from pigment, so varying roughness over a
 *  flat colour reads as metal where painting grey streaks would read as grey
 *  paint. MeshStandardMaterial samples the green channel, so greyscale is fine.
 *
 *  Arcs are concentric about the canvas centre because CylinderGeometry maps
 *  each cap as a disc cut from the middle of the UV square. That puts the
 *  brushing marks on circles about the spin axis, which is how a real
 *  turntable platter is finished.
 */
function steelRoughnessMap(): THREE.Texture {
  if (cachedSteelRoughness) return cachedSteelRoughness;

  const size = 1024;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  const centre = size / 2;

  // Dark values are smooth, so the base reflects sharply and the scratches
  // dull it in streaks. A compromise value: too dark concentrates the key
  // light into a harsh hot spot, too light washes the brushing out entirely,
  // because a rough surface reflects everything diffusely enough that
  // variation in roughness stops being visible.
  ctx.fillStyle = "#454545";
  ctx.fillRect(0, 0, size, size);

  // Marking strength at a given radius, interpolated quadratically between
  // the two endpoints above. Scales the alpha of every stroke, so it changes
  // how deep the scratches cut, not how wide they are.
  const marking = (radius: number) => {
    const t = radius / centre;
    return MARKING_AT_CENTRE + (MARKING_AT_RIM - MARKING_AT_CENTRE) * t * t;
  };

  // Circular brushing: many partial arcs at random radii. Both the count and
  // the contrast have to be high to survive being spread over a metre-wide
  // disc, especially at this line width.
  for (let i = 0; i < 10000; i++) {
    const radius = Math.random() * centre;
    const start = Math.random() * Math.PI * 2;
    const sweep = 0.05 + Math.random() * 0.8;
    const shade = Math.random() < 0.5 ? 255 : 0;
    const alpha = (0.08 + Math.random() * 0.34) * marking(radius);
    ctx.beginPath();
    ctx.arc(centre, centre, radius, start, start + sweep);
    ctx.strokeStyle = `rgba(${shade},${shade},${shade},${alpha})`;
    ctx.lineWidth = 0.25 + Math.random();
    ctx.stroke();
  }

  // Stray deeper scratches. Position and heading are drawn independently, so
  // these cut across the brushing at arbitrary angles instead of all pointing
  // out from the centre.
  for (let i = 0; i < 40; i++) {
    const bearing = Math.random() * Math.PI * 2;
    const radius = Math.random() * centre;
    const heading = Math.random() * Math.PI * 2;
    const length = 20 + Math.random() * 120;
    const x = centre + Math.cos(bearing) * radius;
    const y = centre + Math.sin(bearing) * radius;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + Math.cos(heading) * length, y + Math.sin(heading) * length);
    ctx.strokeStyle = `rgba(255,255,255,${(0.08 + Math.random() * 0.12) * marking(radius)})`;
    ctx.lineWidth = 0.3 + Math.random() * 0.5;
    ctx.stroke();
  }

  cachedSteelRoughness = new THREE.CanvasTexture(canvas);
  // Linear data, not colour: a roughness map must not be gamma-decoded.
  cachedSteelRoughness.colorSpace = THREE.NoColorSpace;
  cachedSteelRoughness.anisotropy = 8;
  return cachedSteelRoughness;
}

/** Brushed steel. Shared across rebuilds for the same reason as the ball map. */
function steelMaterial(brushed: boolean): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color: 0xc2c8d0,
    metalness: 0.8,
    // Multiplied by the map where there is one, so 1.0 lets the map decide.
    roughness: brushed ? 1.0 : 0.45,
    roughnessMap: brushed ? steelRoughnessMap() : null,
    // The same canvas again, read as height rather than roughness. Roughness
    // alone vanishes wherever the reflection saturates, because blurring a
    // uniformly bright sky still gives a uniformly bright result. Tilting the
    // normal makes each scratch reflect a different direction, so the grain
    // survives head-on into the highlight. Small scale: this is a finish, not
    // a relief.
    bumpMap: brushed ? steelRoughnessMap() : null,
    bumpScale: 1.0,
    // Pulls the mirror contribution back from clipping so there is headroom
    // for that variation to show.
    envMapIntensity: 0.4,
  });
}

let cachedBallMap: THREE.Texture | null = null;

/** Equirectangular reaction-diffusion map for the ball.
 *
 *  Loaded once and shared. `build()` reruns on every geometry change and
 *  after every simulation, and re-decoding a megabyte of PNG each time would
 *  stall a frame for no benefit.
 *
 *  The source is 2:1, which is what SphereGeometry's UV wants, and wraps
 *  seamlessly in u — its first and last columns differ no more than any two
 *  neighbouring columns do, so there is no seam to hide.
 */
function ballMap(): THREE.Texture {
  if (!cachedBallMap) {
    // load() returns the texture immediately and fills it in when the image
    // arrives, flipping needsUpdate itself. Nothing here has to wait.
    cachedBallMap = new THREE.TextureLoader().load(ballTextureUrl);
    cachedBallMap.colorSpace = THREE.SRGBColorSpace;
    cachedBallMap.wrapS = THREE.RepeatWrapping;
    // Default linear filtering, unlike the checkerboard: these are smooth
    // gradients, and NearestFilter exists to keep hard cell edges crisp.
    cachedBallMap.anisotropy = 8;
  }
  return cachedBallMap;
}

