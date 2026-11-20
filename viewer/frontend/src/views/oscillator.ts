/** Oscillator view: requests one trajectory, then plays it back.
 *
 *  Data loading and playback are deliberately separate. `run()` fetches a
 *  trajectory; the frame loop only reads it. Pause/resume never re-simulate.
 */

import * as THREE from "three";
import type { Stage } from "../scene";
import { PlaybackClock } from "../playback";
import { button, el, scalarField, vectorField } from "../dom";
import { OnnxBackend } from "../backends/onnx";
import { HttpBackend } from "../backends/http";
import type { Trajectory, TrajectorySource, Vec3 } from "../types";

const BACKENDS: TrajectorySource[] = [new OnnxBackend(), new HttpBackend()];

export class OscillatorView {
  readonly id = "oscillator";
  readonly panel = el("div", { class: "panel-body" });

  private clock: PlaybackClock | null = null;
  private trajectory: Trajectory | null = null;
  private marker: THREE.Mesh | null = null;
  private framed = false;
  private backend: TrajectorySource = BACKENDS[0];

  private readonly x0 = vectorField("initial position x₀ (m)", [1, 0.5, -0.25]);
  private readonly v0 = vectorField("initial velocity v₀ (m/s)", [0, 0.3, 0]);
  private readonly duration = scalarField("duration (s)", 10, 0.5, 0.1);
  private readonly dt = scalarField("integration dt (s)", 0.01, 0.001, 0.0001);
  private readonly speedInput = el("input", {
    type: "range", min: "0.1", max: "3", step: "0.1", value: "1",
  });
  private readonly backendSelect = el("select");
  private readonly status = el("p", { class: "status" }, ["idle"]);
  private readonly provenance = el("p", { class: "provenance" });
  private readonly timeLabel = el("p", { class: "time" }, ["t = —"]);
  private readonly playButton = button("Start", () => this.togglePlay());
  private readonly resetButton = button("Reset", () => this.reset());

  constructor(private readonly stage: Stage) {
    for (const b of BACKENDS) this.backendSelect.append(el("option", { value: b.id }, [b.label]));
    this.backendSelect.addEventListener("change", () => {
      this.backend = BACKENDS.find((b) => b.id === this.backendSelect.value) ?? BACKENDS[0];
      this.showProvenance();
      this.run();
    });
    this.speedInput.addEventListener("input", () => {
      if (this.clock) this.clock.speed = Number(this.speedInput.value);
    });

    this.panel.append(
      el("h2", {}, ["Harmonic oscillator"]),
      el("p", { class: "hint" }, ["Motion is computed by your JAX code in src/jax_physics/jax_stuff.py."]),
      el("label", { class: "field" }, [el("span", {}, ["backend"]), this.backendSelect]),
      this.provenance,
      this.x0.row,
      this.v0.row,
      this.duration.row,
      this.dt.row,
      el("label", { class: "field" }, [el("span", {}, ["playback speed"]), this.speedInput]),
      el("div", { class: "buttons" }, [button("Run simulation", () => this.run()), this.playButton, this.resetButton]),
      this.timeLabel,
      this.status,
    );

    this.buildMarker();
    this.showProvenance();
    void this.run();
  }

  private buildMarker(): void {
    this.stage.clearContent();
    this.marker = new THREE.Mesh(
      new THREE.SphereGeometry(0.09, 32, 24),
      new THREE.MeshStandardMaterial({ color: 0x6ea8fe, roughness: 0.35, metalness: 0.1 }),
    );
    // A small cross at the world origin, so displacement is readable.
    const origin = new THREE.Mesh(
      new THREE.SphereGeometry(0.03, 16, 12),
      new THREE.MeshBasicMaterial({ color: 0xaab3c5 }),
    );
    this.stage.content.add(this.marker, origin);
  }

  private async showProvenance(): Promise<void> {
    this.provenance.textContent = "…";
    this.provenance.textContent = await this.backend.describe();
  }

  /** Fetch one trajectory. This is the only place simulation happens. */
  async run(): Promise<void> {
    this.setStatus("simulating…", "busy");
    this.playButton.disabled = true;
    try {
      const trajectory = await this.backend.simulate({
        x0: this.x0.read() as Vec3,
        v0: this.v0.read() as Vec3,
        duration: this.duration.read(),
        dt: this.dt.read(),
      });
      this.trajectory = trajectory;
      this.clock = new PlaybackClock(trajectory);
      this.clock.speed = Number(this.speedInput.value);
      this.drawPath(trajectory);
      this.playButton.disabled = false;
      this.playButton.textContent = "Start";
      const note = trajectory.meta.includesInitialState
        ? ""
        : `  ·  first sample at t = ${trajectory.times[0].toFixed(3)} s (contract §4)`;
      this.setStatus(`ready — ${trajectory.times.length} samples, dt = ${trajectory.meta.dt} s${note}`, "ok");
      this.updateMarker();
    } catch (error) {
      this.trajectory = null;
      this.clock = null;
      this.setStatus(error instanceof Error ? error.message : String(error), "error");
    }
  }

  private drawPath(trajectory: Trajectory): void {
    this.buildMarker();
    const points = trajectory.positions.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(points),
      new THREE.LineBasicMaterial({ color: 0x3d5a8a }),
    );
    this.stage.content.add(line);

    // Only the first run frames. The orbit's extent is not known until a
    // trajectory exists, but later runs keep whatever view the user set.
    if (!this.framed) {
      let radius = 0.5;
      for (const p of trajectory.positions) radius = Math.max(radius, Math.hypot(p[0], p[1], p[2]));
      this.stage.frameTo(radius);
      this.framed = true;
    }
  }

  private togglePlay(): void {
    if (!this.clock) return;
    this.clock.toggle();
    this.playButton.textContent = this.clock.playing ? "Pause" : "Resume";
  }

  private reset(): void {
    this.clock?.reset();
    this.playButton.textContent = "Start";
    this.updateMarker();
  }

  /** Called once per animation frame with the wall-clock delta in seconds.
   *  This advances playback only; it never touches the integrator. */
  onFrame(wallClockDelta: number): void {
    if (!this.clock) return;
    const wasPlaying = this.clock.playing;
    this.clock.advance(wallClockDelta);
    if (wasPlaying && !this.clock.playing) {
      this.playButton.textContent = "Start";
      this.setStatus("finished", "ok");
    }
    this.updateMarker();
  }

  private updateMarker(): void {
    if (!this.clock || !this.marker || !this.trajectory) return;
    const { position } = this.clock.sample();
    this.marker.position.set(position[0], position[1], position[2]);
    this.timeLabel.textContent =
      `t = ${this.clock.time.toFixed(3)} s / ${this.clock.end.toFixed(2)} s` +
      `   ·   x = [${position.map((c) => c.toFixed(3)).join(", ")}] m`;
  }

  private setStatus(text: string, kind: "ok" | "busy" | "error"): void {
    this.status.textContent = text;
    this.status.className = `status ${kind}`;
  }

  dispose(): void {
    this.stage.clearContent();
  }
}
