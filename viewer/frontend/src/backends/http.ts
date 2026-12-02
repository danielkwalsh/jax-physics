/** Local-Python backend: asks the FastAPI service to run the live JAX code.
 *
 *  Useful for seeing edits to harmonic_oscillator.py without re-exporting, and for
 *  diffing the exported artifact against the real thing. One request returns
 *  one whole trajectory; there is no per-frame streaming, so the browser's
 *  frame rate can never reach the integrator.
 */

import { assertTrajectory } from "../contract";
import { ContractError, type OscillatorRequest, type Trajectory, type TrajectorySource } from "../types";

// Empty by default so requests are same-origin and the dev server proxies /api to the backend
// (see vite.config.ts). That keeps the backend's port in one place and avoids CORS entirely.
// VITE_BACKEND_URL overrides it for a backend somewhere else.
const BASE = import.meta.env?.VITE_BACKEND_URL ?? "";
const START_HINT = "uv run --group viewer uvicorn viewer.backend.server:app --port 8002";

export class HttpBackend implements TrajectorySource {
  readonly id = "python-jax";
  readonly label = "Local Python (live JAX)";

  async describe(): Promise<string> {
    try {
      const response = await fetch(`${BASE}/api/health`);
      if (!response.ok) throw new Error(String(response.status));
      const body = await response.json();
      return `live JAX via ${BASE || "the dev-server proxy"} · ${body.simulation}`;
    } catch {
      return `offline — start it with: ${START_HINT}`;
    }
  }

  async simulate(request: OscillatorRequest): Promise<Trajectory> {
    let response: Response;
    try {
      response = await fetch(`${BASE}/api/oscillator`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request),
      });
    } catch (error) {
      throw new ContractError(
        `cannot reach the Python backend at ${BASE || "the dev-server proxy"}. ` +
          `Start it with: ${START_HINT}  (${error})`,
      );
    }

    if (!response.ok) {
      const detail = await response.json().catch(() => ({ detail: response.statusText }));
      throw new ContractError(`backend rejected the request: ${detail.detail ?? response.statusText}`);
    }

    const body = await response.json();
    return assertTrajectory({
      times: body.times,
      positions: body.positions,
      velocities: body.velocities,
      meta: {
        dt: body.meta.dt,
        duration: body.meta.duration,
        integrator: body.meta.integrator,
        dtype: body.meta.dtype,
        includesInitialState: body.meta.includes_initial_state,
        source: this.id,
      },
    });
  }
}
