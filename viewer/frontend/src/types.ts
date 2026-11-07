/** Shapes crossing the simulation/viewer boundary.
 *  Mirrors docs/simulation_viewer_contract.md. Plain numbers only. */

export type Vec3 = [number, number, number];

/** Unit quaternion in PHYSICS order [w, x, y, z]. Never hand this to Three.js. */
export type QuatWXYZ = [number, number, number, number];

export interface TrajectoryMeta {
  dt: number;
  duration: number;
  integrator: string;
  dtype: string;
  /** False today: lax.scan omits the state at times[0]. Contract §4. */
  includesInitialState: boolean;
  source: string;
}

export interface Trajectory {
  times: number[]; // (N,)   seconds, strictly increasing
  positions: Vec3[]; // (N,3) metres
  velocities: Vec3[]; // (N,3) metres/second
  meta: TrajectoryMeta;
}

export interface OscillatorRequest {
  x0: Vec3;
  v0: Vec3;
  duration: number;
  dt: number;
}

/** A source of trajectories. The viewer talks only to this.
 *  Implemented twice (browser ONNX, local Python) so either can be swapped
 *  out without touching rendering or playback code. */
export interface TrajectorySource {
  readonly id: string;
  readonly label: string;
  /** Human-readable provenance, shown in the UI. */
  describe(): Promise<string>;
  simulate(request: OscillatorRequest): Promise<Trajectory>;
}

export class ContractError extends Error {}
