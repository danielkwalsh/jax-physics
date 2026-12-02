/** Browser-native backend: runs the student's exported JAX graph in WASM.
 *
 *  The artifact in public/models/oscillator.onnx is produced by
 *  `viewer/export_model.py` from src/jax_physics/harmonic_oscillator.py. There is no
 *  JavaScript reimplementation of the oscillator here or anywhere else —
 *  this file only marshals tensors in and out.
 *
 *  Verified against local JAX to 3.6e-7; see docs/browser_export_feasibility.md.
 */

// The plain-wasm build: we have no use for the WebGPU/JSEP variant, and it
// keeps the runtime to a single .wasm + .mjs pair.
import * as ort from "onnxruntime-web/wasm";
// Let Vite fingerprint and serve the runtime; `?url` keeps it an asset rather
// than something the dev server tries to transform as a module.
import ortWasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import ortMjsUrl from "onnxruntime-web/ort-wasm-simd-threaded.mjs?url";
import { alignTimes, assertTrajectory, buildTimes, toVec3Array, validateVec3 } from "../contract";
import { ContractError, type OscillatorRequest, type Trajectory, type TrajectorySource } from "../types";

// Relative, and resolved against document.baseURI at use. A leading slash would mean the top of
// the domain, which breaks the moment the viewer is mounted somewhere other than the site root.
const MODEL_URL = "models/oscillator.onnx";
const META_URL = "models/oscillator.json";

interface ModelMeta {
  source: string;
  output_order: string[];
  dtype: string;
  integrator: string;
  verified_max_abs_error: number;
}

ort.env.wasm.wasmPaths = { wasm: ortWasmUrl, mjs: ortMjsUrl };
// Single-threaded avoids needing COOP/COEP cross-origin isolation headers.
// 999 steps run in ~27 ms, so there is nothing to gain from threads.
ort.env.wasm.numThreads = 1;
ort.env.logLevel = "error";

export class OnnxBackend implements TrajectorySource {
  readonly id = "browser-onnx";
  readonly label = "Browser (WASM, exported JAX)";

  private session: Promise<ort.InferenceSession> | null = null;
  private meta: Promise<ModelMeta> | null = null;

  private getMeta(): Promise<ModelMeta> {
    this.meta ??= fetch(new URL(META_URL, document.baseURI)).then((r) => {
      if (!r.ok) throw new ContractError(`model metadata missing (${r.status}). Run viewer/export_model.py`);
      return r.json() as Promise<ModelMeta>;
    });
    return this.meta;
  }

  private getSession(): Promise<ort.InferenceSession> {
    this.session ??= ort.InferenceSession.create(new URL(MODEL_URL, document.baseURI).toString(), {
      executionProviders: ["wasm"],
      // 3 = error. The graph optimiser otherwise logs harmless warnings about
      // unused initialisers left behind by the jax2onnx scan lowering.
      logSeverityLevel: 3,
    }).catch(
      (error) => {
        this.session = null;
        throw new ContractError(
          `could not load ${MODEL_URL}. Run: uv run --with jax2onnx --with onnx ` +
            `--with onnxruntime python viewer/export_model.py  (${error})`,
        );
      },
    );
    return this.session;
  }

  async describe(): Promise<string> {
    const meta = await this.getMeta();
    return `exported from ${meta.source} · ${meta.dtype} · ${meta.integrator} · verified to ${meta.verified_max_abs_error.toExponential(1)}`;
  }

  async simulate(request: OscillatorRequest): Promise<Trajectory> {
    validateVec3("x0", request.x0);
    validateVec3("v0", request.v0);
    const times = buildTimes(request.duration, request.dt);

    const [session, meta] = await Promise.all([this.getSession(), this.getMeta()]);

    const feeds: Record<string, ort.Tensor> = {};
    feeds[session.inputNames[0]] = new ort.Tensor("float64", Float64Array.from(request.x0), [3]);
    feeds[session.inputNames[1]] = new ort.Tensor("float64", Float64Array.from(request.v0), [3]);
    feeds[session.inputNames[2]] = new ort.Tensor("float64", times, [times.length]);

    const results = await session.run(feeds);

    // Output NAMES are misleading (loop_out_1 holds positions). Index by the
    // session's declared output ORDER, which matches the exported function's
    // return order. Pinned by test/contract.test.ts.
    const positionsTensor = results[session.outputNames[0]];
    const velocitiesTensor = results[session.outputNames[1]];
    const rows = positionsTensor.dims[0] as number;
    if (positionsTensor.dims[1] !== 3) {
      throw new ContractError(`expected 3 spatial components, got ${positionsTensor.dims[1]}`);
    }

    return assertTrajectory({
      times: alignTimes(times, rows),
      positions: toVec3Array(positionsTensor.data as Float64Array, rows),
      velocities: toVec3Array(velocitiesTensor.data as Float64Array, rows),
      meta: {
        dt: request.dt,
        duration: request.duration,
        integrator: meta.integrator,
        dtype: meta.dtype,
        includesInitialState: false,
        source: this.id,
      },
    });
  }
}
