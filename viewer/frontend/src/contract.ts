/** Shared contract logic. Both backends use this so they cannot drift apart.
 *  Validation only — nothing here alters simulated values. */

import { ContractError, type Trajectory, type Vec3 } from "./types";

/** The time grid, built exactly as the student's script does:
 *  `np.arange(0, duration, dt)`. */
export function buildTimes(duration: number, dt: number): Float32Array {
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

  const times = new Float32Array(n);
  for (let i = 0; i < n; i++) times[i] = Math.fround(i * dt);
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
