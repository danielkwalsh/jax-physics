/** Rigid-sphere view.
 *
 *  All motion comes from src/jax_physics/sphere_on_turntable.py, compiled to ONNX by
 *  viewer/export_model.py and run in the browser. No server is involved. Nothing here
 *  synthesises rotation: with no trajectory loaded the view shows a static POSE PREVIEW,
 *  labelled as such.
 *
 *  Playback is separate from simulation, as on the oscillator tab. The frame
 *  loop only reads a trajectory that JAX already produced.
 */

import * as THREE from "three";
import ballTextureUrl from "../textures/red_and_yellow_RD.png";
import type { Stage } from "../scene";
import { button, el, rangeField, scalarField, speedField, vectorField } from "../dom";
import { SphereOnnxBackend, type SphereRunRequest, type SphereRun } from "../backends/sphereOnnx";
import { maxAngularSpeed } from "../contract";
import { assertUnitQuaternion, slerp, toThreeOrder } from "../quaternion";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { OmegaPlot, TRACES, type TraceName } from "../omegaPlot";
import { lowerBound, PlaybackClock } from "../playback";
import type { QuatWXYZ, Vec3 } from "../types";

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

/** The small-turntable experiment; the tuned controls are revealed only by the preset. */
const BALL_RADIUS = 0.02;

/** Slider range of each sine-series coefficient (rad/s). The number of modes is the length of the preset's list. */
const MODE_LIMIT = 3;

const TURNTABLE_PRESET = {
  // Resting on the table top (z = 0): the centre sits one radius above it.
  position: [0.25, 0, BALL_RADIUS],
  velocity: [0, 0, 0],
  quaternion: [1, 0, 0, 0],
  omega: [100, 0, 0],
  turntableAngle: 0,
  duration: 15,
  dt: 0.001,
  ballRadius: BALL_RADIUS,
  ballMass: 0.024,
  turntableRadius: 0.32,
  turntableThickness: 0.01,
  turntableSpin: 9,
  // The spin holds the constant above until t_c = 1 s. From there to t_end = 8 s it is an affine ramp from the
  // start spin to the final spin plus the sine series over the same span, then holds the final spin for the
  // remaining 7 s. Unlike the earlier placeholder values, these are a converged optimiser run carried at full
  // precision: the sliders quantise to 0.05 for display, so editing one discards the fit for that mode.
  controlStart: 1,
  controlEnd: 8,
  controlStartOmega: 7.002831147765753,
  controlFinalOmega: 13.320634996649451,
  modes: [
    0.4267861779814707, 0.6466074364984237, 0.47081560249513454, 0.4314232098285047,
    0.3796674586216577, 0.33237904805967344, 0.2825093580494175, 0.23877076710150996,
    0.18064025608417317, 0.14894305919815204, 0.08142049838537531, 0.06610400355953058,
    -0.010585795538210575, -0.0069077817631343595, -0.09155864928987241, -0.06622137054941767,
    -0.155936075253201, -0.10360799154448393, -0.18962595731145704, -0.08537853535764264,
  ],
  // Where the fit steers the ball: inward from the 0.25 start, which is the motion the coefficients
  // above were found for. Drawn as a marker; nothing reads it back.
  targetPosition: [0.15, 0, BALL_RADIUS],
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
  // Control of the spin from t_c: an affine ramp plus a sine series. Always sent. An earlier toggle omitted these
  // fields entirely, which made `control_start_omega` None — a different pytree structure and so a different traced
  // graph, which ONNX cannot express as one artifact. A constant spin is now ω_start = ω_end with zero coefficients,
  // which reduces the drive to that constant exactly.
  private readonly controlStart = scalarField("start t_c (s)", TURNTABLE_PRESET.controlStart, 1, 0);
  private readonly controlEnd = scalarField("end t_end (s)", TURNTABLE_PRESET.controlEnd, 1, 0.001);
  private readonly controlStartOmega = scalarField("start spin ω_start (rad/s)", TURNTABLE_PRESET.turntableSpin, 0.1);
  private readonly controlFinalOmega = scalarField("final spin ω_end (rad/s)", TURNTABLE_PRESET.turntableSpin, 0.1);
  private readonly modes = Array.from({ length: MODE_COUNT }, (_, i) =>
    rangeField(`mode ${i + 1}: b${i + 1} (rad/s)`, -MODE_LIMIT, MODE_LIMIT, 0.05, 0, 3),
  );
  // Display-only: the target the preset's coefficients were fitted against, drawn as a marker.
  private readonly targetPosition = vectorField("target position (m)", TURNTABLE_PRESET.targetPosition);
  private readonly backend = new SphereOnnxBackend();
  private readonly turntableAngle = scalarField("initial turntable angle (rad)", TURNTABLE_PRESET.turntableAngle, 0.1);
  private geometry: Geometry = { ...DEFAULT_GEOMETRY };
  private readonly speed = speedField((speed) => {
    if (this.clock) this.clock.speed = speed;
  });
  private readonly status = el("p", { class: "status" }, ["pose preview — not a simulation"]);
  private readonly playbackStatus = el("p", { class: "playback-status", role: "status", "aria-live": "polite" });
  private completedRequest: string | null = null;
  private parametersChanged = true;
  private simulating = false;
  private readonly timeLabel = el("p", { class: "time" }, ["t = —"]);
  private readonly omegaPlot = new OmegaPlot();
  private paths: Record<TraceName, Vec3[]> | null = null;
  private pathLines: Line2[] = [];
  private readonly playButton = button("Play", () => this.togglePlay());
  private readonly runButton = button("Run simulation", () => void this.attemptSimulate());
  private readonly presetButton = button("Reveal optimized solution", () => this.applyPreset());
  private manualAttempts = 0;
  private usingPreset = false;
  private guidanceDismissed = false;
  private lastManual: { request: SphereRunRequest; target: number[]; run: SphereRun } | null = null;
  private readonly restoreButton = button("View my last attempt", () => this.restoreManualAttempt());
  private readonly revealButton = button("Reveal optimized solution", () => this.applyPreset());
  private readonly guidance = el("div", { class: "attempt-guidance", "aria-live": "polite" }, [
    el("p", {}, ["Ready to compare your attempt with an optimized solution?"]),
    el("div", { class: "buttons" }, [this.revealButton, button("Keep experimenting", () => {
      this.guidanceDismissed = true;
      this.guidance.hidden = true;
    })]),
  ]);
  private readonly timeline = el("input", {
    type: "range", min: "0", max: "1", step: "any", value: "0",
    "aria-label": "Simulation time", title: "Drag to pause and explore the computed simulation at a selected time.",
  });
  readonly playbackPanel = el("section", { class: "playback-panel", "aria-label": "Simulation playback" });
  private disposed = false;

  constructor(private readonly stage: Stage) {
    for (const button of [this.presetButton, this.revealButton]) {
      button.title = "Load the default starting conditions and target, together with precomputed controls optimized for that setup. This replaces your current settings.";
    }
    this.timeline.disabled = true;
    this.guidance.hidden = true;
    this.restoreButton.hidden = true;
    const section = (title: string, children: HTMLElement[], open = false) =>
      el("details", { class: "parameter-section", ...(open ? { open: "" } : {}) }, [
        el("summary", {}, [title]), ...children,
      ]);
    this.panel.append(
      el("h2", {}, ["Ball on Turntable"]),
      el("p", { class: "hint" }, [
        "Can you steer the ball to the target and keep it there? Change the controls, then run a simulation to try your idea.",
      ]),
      section("Initial Conditions", [this.position.row, this.velocity.row, this.quaternion.row,
        this.omega.row, this.turntableAngle.row]),
      section("Control Parameters", [this.turntableSpin.row, this.controlStart.row, this.controlEnd.row,
        this.controlStartOmega.row, this.controlFinalOmega.row,
        el("details", { class: "modes" }, [
          el("summary", {}, [`${MODE_COUNT} Fourier sine coefficients bₖ`]),
          ...this.modes.map((mode) => mode.row),
          el("div", { class: "buttons" }, [button("Zero all modes", () => this.zeroModes())]),
        ]), this.targetPosition.row], true),
      section("Simulation Parameters", [this.duration.row, this.dt.row, this.ballRadius.row,
        this.ballMass.row, this.turntableRadius.row, this.turntableThickness.row]),
      el("div", { class: "buttons" }, [this.runButton, this.presetButton, this.restoreButton]),
      this.guidance,
      el("label", { class: "field toggle", title: "Show the ball’s angular velocity in the fixed lab frame." },
        [el("span", {}, ["show ball ω vector"]), this.omegaToggle]),
      this.status,
      this.omegaPlot.element,
    );
    this.playbackPanel.append(
      el("div", { class: "buttons playback-actions" }, [this.playButton]),
      el("div", { class: "playback-timeline" }, [this.timeLabel, this.timeline]),
      this.speed.row,
      this.playbackStatus,
    );
    this.timeline.addEventListener("input", () => {
      if (!this.clock) return;
      this.clock.pause();
      this.clock.seek(Number(this.timeline.value));
      this.showAt(this.clock.time);
      this.updateTimeLabel();
    });
    this.addFieldHelp();
    this.panel.addEventListener("input", (event) => {
      if (event.target instanceof HTMLInputElement && event.target !== this.omegaToggle &&
          !this.omegaPlot.element.contains(event.target) && !this.targetPosition.row.contains(event.target)) {
        this.usingPreset = false;
        this.parametersEdited();
      }
    });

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

  private addFieldHelp(): void {
    const hints: [HTMLElement, string][] = [
      [this.position.row, "Initial ball centre [x, y, z] in metres in the fixed lab frame; z is up. For contact, z equals the ball radius."],
      [this.velocity.row, "Initial ball centre velocity [x, y, z] in metres per second in the fixed lab frame."],
      [this.quaternion.row, "Initial body-to-lab orientation as a unit quaternion [w, x, y, z]. Its squared components must sum to 1."],
      [this.omega.row, "Initial ball spin about the fixed lab x, y and z axes, in radians per second."],
      [this.turntableAngle.row, "Initial rotation of the turntable about the upward +z axis, in radians."],
      [this.duration.row, "Total simulated time in seconds. Changing playback speed does not change this duration."],
      [this.dt.row, "Integration time step in seconds. Smaller steps cost more computation; this is independent of playback speed."],
      [this.ballRadius.row, "Sphere radius in metres, used for its inertia and contact torque. Set the initial centre height to match."],
      [this.ballMass.row, "Sphere mass in kilograms, used for inertia and friction forces."],
      [this.turntableRadius.row, "Disk radius in metres. Outside the disk, the model uses a stationary supporting surface."],
      [this.turntableThickness.row, "Disk thickness in metres. The top stays at z = 0; thickness sets the displayed geometry."],
      [this.turntableSpin.row, "Constant spin before control starts, in radians per second about +z. Also used for the constant-spin comparison."],
      [this.controlStart.row, "Time in seconds when the controlled spin begins. The spin may jump from the constant value to the start spin."],
      [this.controlEnd.row, "Time in seconds when control ends; must be later than the start. The final spin is held afterward."],
      [this.controlStartOmega.row, "Spin at control start in radians per second. During control, a linear ramp connects this to the final spin, plus the sine coefficients."],
      [this.controlFinalOmega.row, "Spin at control end in radians per second, held constant for the rest of the simulation."],
      [this.targetPosition.row, "Goal for the ball centre [x, y, z] in metres, shown by the green marker. Moving it does not change the dynamics or retune the preset."],
      [this.speed.row, "Playback rate: simulated seconds per real second. Changes viewing speed only, without rerunning the simulation."],
      ...this.modes.map((mode, i): [HTMLElement, string] => [mode.row,
        `Amplitude b${i + 1} in rad/s, multiplying sin(${i + 1}πτ/L), where τ is time since control start and L is the control interval. This contribution vanishes at both endpoints.`]),
    ];
    for (const [row, hint] of hints) {
      row.title = hint;
      row.querySelectorAll("input").forEach((input, i) => {
        input.title = hint;
        input.setAttribute("aria-label", `${row.querySelector("span")?.textContent ?? "Parameter"}${row.querySelectorAll("input").length > 1 ? `, component ${i + 1}` : ""}`);
      });
    }
  }

  /** All modes to zero, and the sliders back to their default range. */
  private zeroModes(): void {
    this.usingPreset = false;
    this.modes.forEach((mode) => {
      mode.setLimits(-MODE_LIMIT, MODE_LIMIT);
      mode.write(0);
    });
    this.parametersEdited();
  }

  /** The panel, as one typed request. Plain numbers; the backend owns all validation. */
  private readRequest(): SphereRunRequest {
    return {
      position0: this.position.read() as Vec3,
      velocity0: this.velocity.read() as Vec3,
      orientation0: this.quaternion.read() as QuatWXYZ,
      angularVelocity0: this.omega.read() as Vec3,
      turntableAngle0: this.turntableAngle.read(),
      duration: this.duration.read(),
      dt: this.dt.read(),
      ballRadius: this.ballRadius.read(),
      ballMass: this.ballMass.read(),
      turntableRadius: this.turntableRadius.read(),
      turntableThickness: this.turntableThickness.read(),
      turntableSpin: this.turntableSpin.read(),
      controlStart: this.controlStart.read(),
      controlEnd: this.controlEnd.read(),
      controlStartOmega: this.controlStartOmega.read(),
      controlFinalOmega: this.controlFinalOmega.read(),
      modes: this.modes.map((mode) => mode.read()),
    };
  }

  /** Load the tuned experiment into the form. Keep the last run visible until the next explicit run. */
  private applyPreset(): void {
    this.usingPreset = true;
    this.guidanceDismissed = true;
    this.guidance.hidden = true;
    this.restoreButton.hidden = !this.lastManual;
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
    this.parametersEdited();
    this.setStatus("Tuned preset loaded, including its original starting conditions and target. Run simulation to try it.", "ok");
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
      this.setStatus("Ready. Run simulation to try these parameters.", "ok");
    } catch (error) {
      this.setStatus(error instanceof Error ? error.message : String(error), "error");
    }
  }

  /** Run one trajectory in the browser. This is the only place simulation happens.
   *
   *  The graph is the student's JAX, exported ahead of time; this method only hands it the panel
   *  and hands back what it returns. A run is ~15k integration steps in WASM and takes a second
   *  or two, which is why the work happens in a worker and the button goes busy.
   */
  private async attemptSimulate(autoPlay = false): Promise<void> {
    if (this.simulating) return;
    this.simulating = true;
    this.playbackPanel.setAttribute("aria-busy", "true");
    this.clock?.pause();
    this.panel.querySelectorAll<HTMLElement>(".parameter-section").forEach((section) => { section.inert = true; });
    this.runButton.disabled = true;
    this.presetButton.disabled = true;
    this.revealButton.disabled = true;
    this.restoreButton.disabled = true;
    this.timeline.disabled = true;
    this.setStatus("Simulating…", "busy");
    this.updateTimeLabel();
    this.playButton.disabled = true;
    try {
      const request = this.readRequest();
      const target = this.targetPosition.read();
      const run = await this.backend.simulate(request);
      if (this.disposed) return;

      this.completedRequest = JSON.stringify(request);
      this.parametersChanged = false;
      this.displayRun(run);
      if (autoPlay) this.clock?.play();
      if (!this.usingPreset) {
        this.lastManual = { request, target, run };
        this.manualAttempts += 1;
        this.guidance.hidden = this.guidanceDismissed || this.manualAttempts < 2;
      }
    } catch (error) {
      // ContractError carries a specific message; anything else is a worker or WASM failure.
      this.setStatus(error instanceof Error ? error.message : String(error), "error");
    } finally {
      this.simulating = false;
      this.playbackPanel.setAttribute("aria-busy", "false");
      this.panel.querySelectorAll<HTMLElement>(".parameter-section").forEach((section) => { section.inert = false; });
      this.runButton.disabled = false;
      this.presetButton.disabled = false;
      this.revealButton.disabled = false;
      this.restoreButton.disabled = false;
      this.playButton.disabled = false;
      this.timeline.disabled = !this.clock;
      this.updateTimeLabel();
      if (!this.status.classList.contains("error")) this.updatePlaybackStatus();
    }
  }

  /** Restore the exact inputs and cached result, without computing another trajectory. */
  private restoreManualAttempt(): void {
    if (!this.lastManual) return;
    const { request: p, target, run } = this.lastManual;
    this.position.write(p.position0);
    this.velocity.write(p.velocity0);
    this.quaternion.write(p.orientation0);
    this.omega.write(p.angularVelocity0);
    this.turntableAngle.write(p.turntableAngle0);
    this.duration.write(p.duration);
    this.dt.write(p.dt);
    this.ballRadius.write(p.ballRadius);
    this.ballMass.write(p.ballMass);
    this.turntableRadius.write(p.turntableRadius);
    this.turntableThickness.write(p.turntableThickness);
    this.turntableSpin.write(p.turntableSpin);
    this.controlStart.write(p.controlStart);
    this.controlEnd.write(p.controlEnd);
    this.controlStartOmega.write(p.controlStartOmega);
    this.controlFinalOmega.write(p.controlFinalOmega);
    this.modes.forEach((mode, i) => mode.write(p.modes[i]));
    this.targetPosition.write(target);
    this.usingPreset = false;
    this.completedRequest = JSON.stringify(p);
    this.parametersChanged = false;
    this.displayRun(run);
    this.setStatus("Your last manual attempt is restored. Play or scrub to compare, or keep experimenting.", "ok");
  }

  private displayRun(run: SphereRun): void {
    this.omegaPlot.set(run.times, run.omega, run.omegaConstant);
    this.setTrajectory({
      times: run.times,
      positions: run.positions,
      orientations: run.orientations,
      turntableAngles: run.turntableAngles,
      angularVelocities: run.angularVelocities,
    });
    // PlaybackClock needs velocities for its own sampling; the sphere view
    // reads orientation out of the trajectory itself, via showAt().
    this.clock = new PlaybackClock({
      times: run.times,
      positions: run.positions,
      velocities: run.velocities,
      meta: {
        dt: run.meta.dt,
        duration: run.meta.duration,
        integrator: run.meta.integrator,
        dtype: run.meta.dtype,
        includesInitialState: run.meta.includesInitialState,
        source: run.meta.source,
      },
    });
    this.clock.speed = this.speed.read();
    // Draw at the sizes the model actually ran with, not the input fields.
    this.setGeometry(
      {
        ballRadius: run.meta.ballRadius,
        turntableRadius: run.meta.turntableRadius,
        turntableThickness: run.meta.turntableThickness,
        turntablePosition: run.meta.turntablePosition,
      },
      false,
    );
    this.paths = { fourier: run.positions, constant: run.positionsConstant };
    this.build();
    this.drawPaths();
    this.playButton.disabled = false;
    this.playButton.textContent = "Play";
    this.timeline.min = String(this.clock.start);
    this.timeline.max = String(this.clock.end);
    this.showAt(run.times[0]);
    this.updateTimeLabel();
    this.setStatus(
      `trajectory computed in-browser — ${run.times.length} samples, dt = ${run.meta.dt} s` +
        `  ·  max |q| drift ${run.meta.maxQuaternionDrift.toExponential(1)}`,
      "ok",
    );
    this.timeline.disabled = false;
  }

  /** Accept a real trajectory. displayRun calls this for every run. */
  setTrajectory(trajectory: SphereTrajectory | null): void {
    this.trajectory = trajectory;
    this.omegaMax = trajectory ? maxAngularSpeed(trajectory.angularVelocities) : 0;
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
    if (this.simulating) return;
    if (!this.clock || this.parametersChanged) {
      void this.attemptSimulate(true);
      return;
    }
    this.clock.toggle();
    this.showAt(this.clock.time);
    this.updateTimeLabel();
  }

  /** Advances playback only; it never touches the integrator. */
  onFrame(wallClockDelta: number): void {
    if (!this.clock) return;
    this.clock.advance(wallClockDelta);
    this.showAt(this.clock.time);
    this.updateTimeLabel();
  }

  private updateTimeLabel(): void {
    this.playButton.textContent = this.simulating ? "Simulating…"
      : this.parametersChanged || !this.clock ? "Play"
      : this.clock.playing ? "Pause" : this.clock.finished ? "Replay" : "Play";
    if (!this.clock) return;
    this.timeline.value = String(this.clock.time);
    this.timeline.setAttribute("aria-valuetext", `${this.clock.time.toFixed(3)} seconds`);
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

  private parametersEdited(): void {
    // Compare the actual simulation inputs so reverting an edit reuses the existing run.
    // The visual target, playback speed and trace visibility are deliberately absent.
    this.parametersChanged = JSON.stringify(this.readRequest()) !== this.completedRequest;
    if (this.parametersChanged) this.clock?.pause();
    this.setStatus(this.parametersChanged
      ? "Parameters changed. Press Play or Run simulation to compute a new attempt."
      : "Parameters match the current simulation. Press Play to resume.", "ok");
    this.updateTimeLabel();
  }

  private updatePlaybackStatus(): void {
    this.playbackStatus.className = "playback-status";
    this.playbackStatus.textContent = this.simulating ? "Simulating…"
      : !this.clock ? "Press Play to simulate and start playback."
      : this.parametersChanged ? "Parameters changed · showing previous result. Play will simulate again."
      : "Simulation ready";
  }

  private setStatus(text: string, kind: "ok" | "busy" | "error"): void {
    this.status.textContent = text;
    this.status.className = `status ${kind}`;
    if (kind === "error") {
      this.playbackStatus.className = "playback-status error";
      this.playbackStatus.textContent = `Simulation unavailable: ${text}${this.clock ? " Showing previous result." : ""}`;
    } else {
      this.updatePlaybackStatus();
    }
  }

  dispose(): void {
    this.disposed = true;
    this.clock?.pause();
    this.playbackPanel.remove();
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

