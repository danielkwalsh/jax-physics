/** Shared contract logic. Both backends use this so they cannot drift apart.
 *  Validation only — nothing here alters simulated values. */

import { ContractError, type QuatWXYZ, type Trajectory, type Vec3 } from "./types";

/** Matches QUATERNION_TOLERANCE in viewer/backend/sphere.py, so both backends reject the same runs. */
const QUATERNION_TOLERANCE = 1e-3;

/** The time grid, built exactly as the student's script does:
 *  `np.arange(0, duration, dt)`. */
export function buildTimes(duration: number, dt: number): Float64Array {
  if (!Number.isFinite(duration) || duration <= 0) {
    throw new ContractError(`duration must be positive and finite, got ${duration}`);
  }
  if (!Number.isFinite(dt) || dt <= 0) {
    throw new ContractError(`dt must be positive and finite, got ${dt}`);
  }
  if (dt >= duration) {
    throw new ContractError(`dt (${dt}) must be smaller than duration (${duration})`);
  }
  const n = Math.ceil(duration / dt);
  if (n > 200_000) throw new ContractError(`requested ${n} steps exceeds the 200000 limit`);

  const times = new Float64Array(n);
  for (let i = 0; i < n; i++) times[i] = i * dt;
  return times;
}

export function validateVec3(name: string, value: Vec3): Vec3 {
  if (value.length !== 3 || value.some((c) => !Number.isFinite(c))) {
    throw new ContractError(`${name} must be three finite numbers, got [${value}]`);
  }
  return value;
}

/** Reshape a flat (N*3) buffer into N triples. */
export function toVec3Array(flat: ArrayLike<number>, rows: number): Vec3[] {
  if (flat.length !== rows * 3) {
    throw new ContractError(`expected ${rows * 3} values for ${rows} rows, got ${flat.length}`);
  }
  const out: Vec3[] = new Array(rows);
  for (let i = 0; i < rows; i++) out[i] = [flat[i * 3], flat[i * 3 + 1], flat[i * 3 + 2]];
  return out;
}

/** Reshape a flat (rows*width) buffer into rows tuples. */
export function toTupleArray<T extends number[]>(flat: ArrayLike<number>, rows: number, width: number): T[] {
  if (flat.length !== rows * width) {
    throw new ContractError(`expected ${rows * width} values for ${rows} rows of ${width}, got ${flat.length}`);
  }
  const out: T[] = new Array(rows);
  for (let i = 0; i < rows; i++) {
    const row = new Array(width) as T;
    for (let k = 0; k < width; k++) row[k] = flat[i * width + k];
    out[i] = row;
  }
  return out;
}

/** Every array describing one run has to cover the same samples. */
export function assertSameLength(counts: Record<string, number>): number {
  const entries = Object.entries(counts);
  const [firstName, rows] = entries[0];
  for (const [name, n] of entries) {
    if (n !== rows) {
      throw new ContractError(`length mismatch: ${firstName} has ${rows} rows, ${name} has ${n}`);
    }
  }
  return rows;
}

/** Worst departure from unit norm across the run. Reports it; never renormalises. */
export function quaternionDrift(orientations: QuatWXYZ[]): number {
  let worst = 0;
  orientations.forEach((q, i) => {
    if (q.length !== 4 || q.some((c) => !Number.isFinite(c))) {
      throw new ContractError(`orientation ${i} is not four finite numbers`);
    }
    worst = Math.max(worst, Math.abs(Math.hypot(...q) - 1));
  });
  if (worst > QUATERNION_TOLERANCE) {
    throw new ContractError(
      `orientations drift off the unit sphere by ${worst.toExponential(3)} (tolerance ` +
        `${QUATERNION_TOLERANCE}); renormalise q inside your integrator`,
    );
  }
  return worst;
}

/** Largest |omega| over a run, used only to scale the arrow that draws it.
 *
 *  A loop rather than Math.max(...speeds). buildTimes above permits 200 000
 *  samples, and the number of arguments a call can take is however many fit
 *  on the JavaScript stack: about 124 000 in node and in a desktop browser,
 *  and far fewer on a phone. The spread this replaces therefore worked on
 *  every machine it was written on and threw "Maximum call stack size
 *  exceeded" on a visitor's handset for an ordinary 15 000-sample run.
 */
export function maxAngularSpeed(angularVelocities: Vec3[]): number {
  let worst = 0;
  for (const w of angularVelocities) {
    const magnitude = Math.hypot(w[0], w[1], w[2]);
    if (magnitude > worst) worst = magnitude;
  }
  return worst;
}

/** Contract §4. The simulator emits N-1 states and state i is at times[i+1],
 *  so the correct pairing drops times[0]. The initial state is NOT invented. */
export function alignTimes(times: ArrayLike<number>, stateCount: number): number[] {
  if (stateCount !== times.length - 1) {
    throw new ContractError(
      `expected ${times.length - 1} states for ${times.length} timestamps, got ${stateCount}`,
    );
  }
  const out: number[] = new Array(stateCount);
  for (let i = 0; i < stateCount; i++) out[i] = times[i + 1];
  return out;
}

/** Final gate before a trajectory reaches the renderer. */
export function assertTrajectory(t: Trajectory): Trajectory {
  const n = t.times.length;
  if (n < 2) throw new ContractError(`trajectory needs at least 2 samples, got ${n}`);
  if (t.positions.length !== n || t.velocities.length !== n) {
    throw new ContractError(
      `length mismatch: ${n} times, ${t.positions.length} positions, ${t.velocities.length} velocities`,
    );
  }
  for (let i = 1; i < n; i++) {
    if (!(t.times[i] > t.times[i - 1])) {
      throw new ContractError(`times must strictly increase; broke at index ${i}`);
    }
  }
  for (const p of t.positions) {
    if (p.length !== 3 || p.some((c) => !Number.isFinite(c))) {
      throw new ContractError("positions contain a non-finite or non-3D entry");
    }
  }
  return t;
}
