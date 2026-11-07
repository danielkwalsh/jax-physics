import { describe, expect, it } from "vitest";
import {
  assertUnitQuaternion,
  fromThreeOrder,
  normalizeQuaternion,
  quatNorm,
  slerp,
  toThreeOrder,
} from "../src/quaternion";
import { ContractError, type QuatWXYZ } from "../src/types";

/** 90° about +y, in physics order [w, x, y, z]. */
const YAW90: QuatWXYZ = [Math.SQRT1_2, 0, Math.SQRT1_2, 0];
const IDENTITY: QuatWXYZ = [1, 0, 0, 0];

describe("component ordering", () => {
  it("converts [w,x,y,z] to Three.js (x,y,z,w)", () => {
    expect(toThreeOrder([1, 2, 3, 4])).toEqual([2, 3, 4, 1]);
  });

  it("round-trips through Three.js order unchanged", () => {
    const q: QuatWXYZ = [0.5, 0.5, 0.5, 0.5];
    expect(fromThreeOrder(toThreeOrder(q))).toEqual(q);
  });

  it("puts the scalar part last, where Three.js expects it", () => {
    const [, , , w] = toThreeOrder(YAW90);
    expect(w).toBeCloseTo(Math.SQRT1_2, 12);
  });

  it("would be wrong if passed through unconverted", () => {
    // Guards against someone 'simplifying' the adapter away.
    expect(toThreeOrder(YAW90)).not.toEqual([...YAW90]);
  });
});

describe("validation", () => {
  it("accepts unit quaternions", () => {
    expect(assertUnitQuaternion(IDENTITY)).toEqual(IDENTITY);
    expect(assertUnitQuaternion(YAW90)).toEqual(YAW90);
  });

  it("rejects a non-unit quaternion rather than quietly normalising", () => {
    expect(() => assertUnitQuaternion([1, 1, 0, 0])).toThrow(ContractError);
  });

  it("rejects non-finite components", () => {
    expect(() => assertUnitQuaternion([NaN, 0, 0, 0])).toThrow(ContractError);
  });

  it("normalises on explicit request only", () => {
    const unit = normalizeQuaternion([0, 3, 4, 0]);
    expect(quatNorm(unit)).toBeCloseTo(1, 12);
    expect(unit).toEqual([0, 0.6, 0.8, 0]);
  });

  it("refuses to normalise a zero quaternion", () => {
    expect(() => normalizeQuaternion([0, 0, 0, 0])).toThrow(ContractError);
  });
});

describe("slerp (display only)", () => {
  it("returns the endpoints at t = 0 and t = 1", () => {
    expect(slerp(IDENTITY, YAW90, 0)).toEqual(IDENTITY);
    slerp(IDENTITY, YAW90, 1).forEach((c, i) => expect(c).toBeCloseTo(YAW90[i], 12));
  });

  it("stays on the unit sphere throughout", () => {
    for (let t = 0; t <= 1; t += 0.1) {
      expect(quatNorm(slerp(IDENTITY, YAW90, t))).toBeCloseTo(1, 12);
    }
  });

  it("halfway between identity and 90° yaw is 45° yaw", () => {
    const half = slerp(IDENTITY, YAW90, 0.5);
    const angle = 2 * Math.acos(half[0]);
    expect(angle).toBeCloseTo(Math.PI / 4, 10);
  });

  it("takes the shorter arc when the inputs are antipodal in sign", () => {
    const negated = YAW90.map((c) => -c) as QuatWXYZ;
    const viaShort = slerp(IDENTITY, negated, 0.5);
    const viaLong = slerp(IDENTITY, YAW90, 0.5);
    // Same physical rotation, so the half-way poses must agree up to sign.
    viaShort.forEach((c, i) => expect(Math.abs(c)).toBeCloseTo(Math.abs(viaLong[i]), 10));
  });

  it("handles nearly identical inputs without dividing by zero", () => {
    const almost = normalizeQuaternion([1, 1e-9, 0, 0]);
    const out = slerp(IDENTITY, almost, 0.5);
    expect(out.every(Number.isFinite)).toBe(true);
    expect(quatNorm(out)).toBeCloseTo(1, 12);
  });
});
