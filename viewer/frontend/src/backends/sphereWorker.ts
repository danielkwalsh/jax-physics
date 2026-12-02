/** Runs the exported sphere graph off the main thread.
 *
 *  A sphere run is fifteen thousand integration steps and takes on the order of a second in
 *  WASM, which would freeze the page if it ran inline. The worker owns the session so the
 *  model is loaded once and reused across runs.
 *
 *  Nothing here interprets the numbers: it feeds tensors in and posts raw buffers back.
 *  Shape and physics checks belong on the main thread, in contract.ts.
 */

import * as ort from "onnxruntime-web/wasm";
import ortWasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import ortMjsUrl from "onnxruntime-web/ort-wasm-simd-threaded.mjs?url";

ort.env.wasm.wasmPaths = { wasm: ortWasmUrl, mjs: ortMjsUrl };
// Single-threaded avoids needing COOP/COEP cross-origin isolation headers.
ort.env.wasm.numThreads = 1;
ort.env.logLevel = "error";

/** One tensor: a flat buffer plus the dims it should be read with. */
export interface WorkerTensor {
  data: Float64Array;
  dims: number[];
}

export interface WorkerRequest {
  id: number;
  /** Absolute URL of the graph. Resolved on the main thread: a worker's own location sits in
   *  the bundle's asset directory, which is not where the model lives. */
  modelUrl: string;
  /** In the order given by the artifact's `input_order`. */
  inputs: WorkerTensor[];
}

export interface WorkerResponse {
  id: number;
  ok: boolean;
  error?: string;
  /** In the session's declared output order, which is the artifact's `output_order`. */
  outputs?: WorkerTensor[];
}

/** `self` is typed as a Window under the DOM lib, whose postMessage has a different signature.
 *  Narrowing it here is cheaper than pulling the webworker lib into the whole project. */
const post = (message: WorkerResponse, transfer: ArrayBuffer[] = []): void =>
  (self as unknown as { postMessage: (m: WorkerResponse, t: ArrayBuffer[]) => void }).postMessage(message, transfer);

let session: Promise<ort.InferenceSession> | null = null;

function getSession(modelUrl: string): Promise<ort.InferenceSession> {
  session ??= ort.InferenceSession.create(modelUrl, {
    executionProviders: ["wasm"],
    // 3 = error. The graph optimiser otherwise logs harmless warnings about
    // unused initialisers left behind by the jax2onnx scan lowering.
    logSeverityLevel: 3,
  }).catch((error) => {
    session = null;
    throw error;
  });
  return session;
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const { id, modelUrl, inputs } = event.data;
  try {
    const run = await getSession(modelUrl);
    if (inputs.length !== run.inputNames.length) {
      throw new Error(`model wants ${run.inputNames.length} inputs, got ${inputs.length}`);
    }
    const feeds: Record<string, ort.Tensor> = {};
    run.inputNames.forEach((name, i) => {
      feeds[name] = new ort.Tensor("float64", inputs[i].data, inputs[i].dims);
    });
    const results = await run.run(feeds);
    // By declared order, never by name: the generated names (loop_out_1, where_out_2)
    // say nothing about which quantity they hold.
    const outputs = run.outputNames.map((name) => ({
      data: results[name].data as Float64Array,
      dims: results[name].dims as number[],
    }));
    post({ id, ok: true, outputs }, outputs.map((o) => o.data.buffer as ArrayBuffer));
  } catch (error) {
    post({ id, ok: false, error: error instanceof Error ? error.message : String(error) });
  }
};
