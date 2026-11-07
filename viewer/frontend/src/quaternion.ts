/** The one place that converts between physics and Three.js quaternions.
 *
 *  Physics convention (docs/simulation_viewer_contract.md §7):
 *    [w, x, y, z], unit norm, ACTIVE rotation, body frame -> world frame.
 *  Three.js convention:
 *    (x, y, z, w) — same handedness and meaning, DIFFERENT COMPONENT ORDER.
 *
 *  Never pass a physics quaternion straight into THREE.Quaternion.
 */

import { ContractError, type QuatWXYZ } from "./types";

const UNIT_TOLERANCE = 1e-6;

export function quatNorm(q: QuatWXYZ): number {
  return Math.hypot(q[0], q[1], q[2], q[3]);
}

export function assertUnitQuaternion(q: QuatWXYZ, label = "orientation"): QuatWXYZ {
  if (q.length !== 4 || q.some((c) => !Number.isFinite(c))) {
    throw new ContractError(`${label} must be four finite numbers [w,x,y,z], got [${q}]`);
  }
  const norm = quatNorm(q);
  if (Math.abs(norm - 1) > UNIT_TOLERANCE) {
    throw new ContractError(`${label} must be unit norm, got ${norm.toFixed(9)}`);
  }
  return q;
}

export function normalizeQuaternion(q: QuatWXYZ): QuatWXYZ {
  const norm = quatNorm(q);
  if (norm === 0) throw new ContractError("cannot normalise a zero quaternion");
  return [q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm];
}

/** [w,x,y,z] -> Three.js component order (x,y,z,w). */
export function toThreeOrder(q: QuatWXYZ): [number, number, number, number] {
  return [q[1], q[2], q[3], q[0]];
}

/** Three.js (x,y,z,w) -> physics [w,x,y,z]. */
export function fromThreeOrder(xyzw: [number, number, number, number]): QuatWXYZ {
  return [xyzw[3], xyzw[0], xyzw[1], xyzw[2]];
}

/** Spherical linear interpolation, DISPLAY ONLY.
 *  Smooths rendering between simulated samples. It is not integration and the
 *  result is never fed back into any model. */
export function slerp(a: QuatWXYZ, b: QuatWXYZ, t: number): QuatWXYZ {
  let [aw, ax, ay, az] = a;
  let [bw, bx, by, bz] = b;
  let dot = aw * bw + ax * bx + ay * by + az * bz;

  // Take the shorter arc.
  if (dot < 0) {
    bw = -bw;
    bx = -bx;
    by = -by;
    bz = -bz;
    dot = -dot;
  }

  // Nearly parallel: fall back to normalised lerp to avoid dividing by ~0.
  if (dot > 0.9995) {
    return normalizeQuaternion([
      aw + (bw - aw) * t,
      ax + (bx - ax) * t,
      ay + (by - ay) * t,
      az + (bz - az) * t,
    ]);
  }

  const theta = Math.acos(dot);
  const sinTheta = Math.sin(theta);
  const sa = Math.sin((1 - t) * theta) / sinTheta;
  const sb = Math.sin(t * theta) / sinTheta;
  return [aw * sa + bw * sb, ax * sa + bx * sb, ay * sa + by * sb, az * sa + bz * sb];
}
