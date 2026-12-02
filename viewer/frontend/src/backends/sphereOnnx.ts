/** Browser-native sphere backend: runs the student's exported JAX graph in WASM.
 *
 *  The artifact in public/models/sphere.onnx is produced by `viewer/export_model.py` from
 *  src/jax_physics/sphere_on_turntable.py, and verified against live JAX at export time to the
 *  tolerance recorded in sphere.json. There is no JavaScript reimplementation of the sphere here
 *  or anywhere else: this file marshals tensors, runs the graph, and checks what comes back.
 *
 *  Nothing is computed on a server. No Python runs for a sphere trajectory.
 */

import { assertSameLength, buildTimes, quaternionDrift, toTupleArray, toVec3Array, validateVec3 } from "../contract";
import { ContractError, type QuatWXYZ, type Vec3 } from "../types";
import type { WorkerRequest, WorkerResponse, WorkerTensor } from "./sphereWorker";

const META_URL = "models/sphere.json";
const MODEL_URL = "models/sphere.onnx";

/** What export_model.py records alongside the graph. Read rather than assumed, so a rebuilt
 *  artifact whose inputs moved is caught here instead of producing a plausible wrong answer. */
interface SphereModelMeta {
  built_at: string;
  source: string;
  input_order: string[];
  output_order: string[];
  mode_count: number;
  dtype: string;
  integrator: string;
  verified_max_abs_error: number;
  tolerance: number;
}

/** The input order this file builds tensors in. Checked against the artifact's own list. */
const EXPECTED_INPUTS = [
  "position0", "velocity0", "orientation0", "angular_velocity0", "turntable_angle0",
  "ball_radius", "ball_mass", "turntable_radius", "turntable_thickness",
  "turntable_angular_velocity", "t_control", "t_control_end",
  "control_start_omega", "control_final_omega", "control_coefficients", "times",
];

/** The output order this file reads. Positions and the rest are per-sample; `turntable_position`
 *  is one vector for the whole run. */
const EXPECTED_OUTPUTS = [
  "positions", "velocities", "orientations", "angular_velocities",
  "turntable_angles", "turntable_omegas", "turntable_position",
];

/** One run's worth of panel settings. Plain numbers; the view owns the widgets. */
export interface SphereRunRequest {
  position0: Vec3;
  velocity0: Vec3;
  orientation0: QuatWXYZ;
  angularVelocity0: Vec3;
  turntableAngle0: number;
  duration: number;
  dt: number;
  ballRadius: number;
  ballMass: number;
  turntableRadius: number;
  turntableThickness: number;
  turntableSpin: number;
  controlStart: number;
  controlEnd: number;
  controlStartOmega: number;
  controlFinalOmega: number;
  modes: number[];
}

export interface SphereRunMeta {
  dt: number;
  duration: number;
  dtype: string;
  integrator: string;
  builtAt: string;
  source: string;
  /** False: lax.scan omits the state at times[0]. Contract §4. */
  includesInitialState: boolean;
  maxQuaternionDrift: number;
  ballRadius: number;
  turntableRadius: number;
  turntableThickness: number;
  /** From the model's own TurntableParams.turntable_position, not recomputed here. */
  turntablePosition: Vec3;
}

export interface SphereRun {
  /** The sample times the states belong to: times[1:], never times[0]. */
  times: number[];
  positions: Vec3[];
  velocities: Vec3[];
  orientations: QuatWXYZ[];
  angularVelocities: Vec3[];
  turntableAngles: number[];
  /** The drive the integrator actually used, at the same samples. */
  omega: number[];
  /** The same drive with the series removed, for comparison. */
  omegaConstant: number[];
  /** The ball's path under that constant drive: a second run of the same graph. */
  positionsConstant: Vec3[];
  meta: SphereRunMeta;
}

/** Decoded outputs of one graph invocation. */
interface RawRun {
  rows: number;
  positions: Vec3[];
  velocities: Vec3[];
  orientations: QuatWXYZ[];
  angularVelocities: Vec3[];
  turntableAngles: number[];
  omega: number[];
  turntablePosition: Vec3;
}

export class SphereOnnxBackend {
  readonly id = "browser-onnx";
  readonly label = "Browser (WASM, exported JAX)";

  private worker: Worker | null = null;
  private meta: Promise<SphereModelMeta> | null = null;
  private nextId = 1;

  async describe(): Promise<string> {
    const meta = await this.getMeta();
    const built = new Date(meta.built_at).toLocaleString();
    return (
      `exported from ${meta.source} at ${built} · ${meta.dtype} · ${meta.integrator} · ` +
      `verified to ${meta.verified_max_abs_error.toExponential(1)}`
    );
  }

  /** One simulation: the requested drive, then the same drive with the series removed so the
   *  view can show what the control actually bought. Both come from the same graph. */
  async simulate(request: SphereRunRequest): Promise<SphereRun> {
    const meta = await this.getMeta();
    if (meta.mode_count !== request.modes.length) {
      throw new ContractError(
        `the exported model takes ${meta.mode_count} Fourier modes, this viewer sends ${request.modes.length}. ` +
          "Re-export after changing MODE_COUNT.",
      );
    }
    const times = this.validate(request);

    const applied = await this.runOnce(this.buildInputs(request, times));
    // Zero coefficients with ω_start = ω_end = the base spin makes every branch of
    // turntable_angular_velocity return that constant, so this is the undriven comparison.
    const constant = await this.runOnce(
      this.buildInputs(
        {
          ...request,
          controlStartOmega: request.turntableSpin,
          controlFinalOmega: request.turntableSpin,
          modes: request.modes.map(() => 0),
        },
        times,
      ),
    );
    if (constant.rows !== applied.rows) {
      throw new ContractError(`the comparison run returned ${constant.rows} rows against ${applied.rows}`);
    }

    return {
      times: alignOrFail(times, applied.rows),
      positions: applied.positions,
      velocities: applied.velocities,
      orientations: applied.orientations,
      angularVelocities: applied.angularVelocities,
      turntableAngles: applied.turntableAngles,
      omega: applied.omega,
      omegaConstant: constant.omega,
      positionsConstant: constant.positions,
      meta: {
        dt: request.dt,
        duration: request.duration,
        dtype: meta.dtype,
        integrator: meta.integrator,
        builtAt: meta.built_at,
        source: this.id,
        includesInitialState: false,
        maxQuaternionDrift: quaternionDrift(applied.orientations),
        ballRadius: request.ballRadius,
        turntableRadius: request.turntableRadius,
        turntableThickness: request.turntableThickness,
        turntablePosition: applied.turntablePosition,
      },
    };
  }

  private getMeta(): Promise<SphereModelMeta> {
    this.meta ??= fetch(new URL(META_URL, document.baseURI))
      .then((response) => {
        if (!response.ok) {
          throw new ContractError(
            `sphere model metadata missing (${response.status}). Run: uv run --with jax2onnx ` +
              "--with onnx --with onnxruntime python viewer/export_model.py",
          );
        }
        return response.json() as Promise<SphereModelMeta>;
      })
      .then((meta) => {
        const inputs = meta.input_order ?? [];
        if (inputs.join(",") !== EXPECTED_INPUTS.join(",")) {
          throw new ContractError(`exported model takes inputs [${inputs}], this viewer sends [${EXPECTED_INPUTS}]`);
        }
        const outputs = meta.output_order ?? [];
        if (outputs.join(",") !== EXPECTED_OUTPUTS.join(",")) {
          throw new ContractError(`exported model returns [${outputs}], this viewer reads [${EXPECTED_OUTPUTS}]`);
        }
        return meta;
      })
      .catch((error) => {
        this.meta = null;
        throw error;
      });
    return this.meta;
  }

  private getWorker(): Worker {
    this.worker ??= new Worker(new URL("./sphereWorker.ts", import.meta.url), { type: "module" });
    return this.worker;
  }

  /** Request checks, all of which raise rather than adjust the request. */
  private validate(request: SphereRunRequest): Float64Array {
    validateVec3("position0", request.position0);
    validateVec3("velocity0", request.velocity0);
    validateVec3("angular_velocity0", request.angularVelocity0);
    if (request.orientation0.length !== 4 || request.orientation0.some((c) => !Number.isFinite(c))) {
      throw new ContractError(`orientation0 must be four finite numbers, got [${request.orientation0}]`);
    }
    for (const [name, value] of [
      ["ball_radius", request.ballRadius], ["ball_mass", request.ballMass],
      ["turntable_radius", request.turntableRadius], ["turntable_thickness", request.turntableThickness],
    ] as const) {
      if (!Number.isFinite(value) || value <= 0) throw new ContractError(`${name} must be positive, got ${value}`);
    }
    for (const [name, value] of [
      ["turntable_angle0", request.turntableAngle0], ["turntable_angular_velocity", request.turntableSpin],
      ["t_control", request.controlStart], ["t_control_end", request.controlEnd],
      ["control_start_omega", request.controlStartOmega], ["control_final_omega", request.controlFinalOmega],
    ] as const) {
      if (!Number.isFinite(value)) throw new ContractError(`${name} must be finite, got ${value}`);
    }
    // The drive divides by t_control_end - t_control, so an empty or reversed window is not a run.
    if (!(request.controlEnd > request.controlStart)) {
      throw new ContractError(
        `t_control_end (${request.controlEnd}) must be greater than t_control (${request.controlStart})`,
      );
    }
    if (!request.modes.every(Number.isFinite)) {
      throw new ContractError("every Fourier coefficient must be finite");
    }
    return buildTimes(request.duration, request.dt);
  }

  private buildInputs(request: SphereRunRequest, times: Float64Array): WorkerTensor[] {
    const scalar = (value: number): WorkerTensor => ({ data: Float64Array.from([value]), dims: [] });
    return [
      { data: Float64Array.from(request.position0), dims: [3] },
      { data: Float64Array.from(request.velocity0), dims: [3] },
      { data: Float64Array.from(request.orientation0), dims: [4] },
      { data: Float64Array.from(request.angularVelocity0), dims: [3] },
      scalar(request.turntableAngle0),
      scalar(request.ballRadius),
      scalar(request.ballMass),
      scalar(request.turntableRadius),
      scalar(request.turntableThickness),
      scalar(request.turntableSpin),
      scalar(request.controlStart),
      scalar(request.controlEnd),
      scalar(request.controlStartOmega),
      scalar(request.controlFinalOmega),
      { data: Float64Array.from(request.modes), dims: [request.modes.length] },
      // Copied: the caller keeps `times` for the second run and for aligning the result.
      { data: Float64Array.from(times), dims: [times.length] },
    ];
  }

  /** Run the graph once and check the shapes of what comes back. */
  private async runOnce(inputs: WorkerTensor[]): Promise<RawRun> {
    const [position, velocity, orientation, angular, angle, omega, turntablePosition] = await this.post(inputs);
    const rows = assertSameLength({
      positions: position.dims[0],
      velocities: velocity.dims[0],
      orientations: orientation.dims[0],
      angular_velocities: angular.dims[0],
      turntable_angles: angle.dims[0],
      turntable_omegas: omega.dims[0],
    });
    for (const [name, tensor, width] of [
      ["positions", position, 3], ["velocities", velocity, 3],
      ["orientations", orientation, 4], ["angular_velocities", angular, 3],
    ] as const) {
      if (tensor.dims[1] !== width) {
        throw new ContractError(`${name} has width ${tensor.dims[1]}, expected ${width}`);
      }
    }
    if (turntablePosition.data.length !== 3) {
      throw new ContractError(`turntable_position has ${turntablePosition.data.length} values, expected 3`);
    }

    const run: RawRun = {
      rows,
      positions: toVec3Array(position.data, rows),
      velocities: toVec3Array(velocity.data, rows),
      orientations: toTupleArray<QuatWXYZ>(orientation.data, rows, 4),
      angularVelocities: toVec3Array(angular.data, rows),
      turntableAngles: Array.from(angle.data),
      omega: Array.from(omega.data),
      turntablePosition: Array.from(turntablePosition.data) as Vec3,
    };
    for (const [name, values] of [
      ["positions", run.positions], ["velocities", run.velocities], ["angular velocities", run.angularVelocities],
    ] as const) {
      values.forEach((v, i) => {
        if (v.some((c) => !Number.isFinite(c))) throw new ContractError(`${name}[${i}] is not finite`);
      });
    }
    for (const [name, values] of [
      ["turntable angles", run.turntableAngles], ["the sampled drive", run.omega],
      ["turntable position", run.turntablePosition],
    ] as const) {
      if (values.some((v) => !Number.isFinite(v))) throw new ContractError(`${name} contains a non-finite entry`);
    }
    return run;
  }

  private post(inputs: WorkerTensor[]): Promise<WorkerTensor[]> {
    const worker = this.getWorker();
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const onMessage = (event: MessageEvent<WorkerResponse>) => {
        if (event.data.id !== id) return;
        worker.removeEventListener("message", onMessage);
        if (event.data.ok && event.data.outputs) resolve(event.data.outputs);
        else reject(new ContractError(event.data.error ?? "the sphere worker failed without a message"));
      };
      worker.addEventListener("message", onMessage);
      const message: WorkerRequest = { id, modelUrl: new URL(MODEL_URL, document.baseURI).toString(), inputs };
      worker.postMessage(message);
    });
  }
}

/** Contract §4, as a sphere-shaped version of `alignTimes`. */
function alignOrFail(times: ArrayLike<number>, rows: number): number[] {
  if (rows !== times.length - 1) {
    throw new ContractError(`expected ${times.length - 1} states for ${times.length} timestamps, got ${rows}`);
  }
  const out: number[] = new Array(rows);
  for (let i = 0; i < rows; i++) out[i] = times[i + 1];
  return out;
}
