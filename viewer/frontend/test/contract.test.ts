import { describe, expect, it } from "vitest";
import { alignTimes, assertTrajectory, buildTimes, toVec3Array, validateVec3 } from "../src/contract";
import { ContractError, type Trajectory, type Vec3 } from "../src/types";

describe("buildTimes", () => {
  it("matches np.arange(0, duration, dt)", () => {
    const times = buildTimes(10, 0.01);
    expect(times.length).toBe(1000);
    expect(times[0]).toBe(0);
    expect(times[1]).toBeCloseTo(0.01, 6);
  });

  it.each([
    ["zero duration", 0, 0.01],
    ["negative duration", -1, 0.01],
    ["zero dt", 10, 0],
    ["dt larger than duration", 0.01, 1],
    ["non-finite dt", 10, NaN],
    ["absurd step count", 10, 1e-7],
  ])("rejects %s", (_label, duration, dt) => {
    expect(() => buildTimes(duration, dt)).toThrow(ContractError);
  });
});

describe("alignTimes", () => {
  it("drops times[0] because scan emits N-1 states (contract §4)", () => {
    expect(alignTimes([0, 0.1, 0.2, 0.3], 3)).toEqual([0.1, 0.2, 0.3]);
  });

  it("does not fabricate the missing initial sample", () => {
    expect(alignTimes([0, 0.1, 0.2], 2)).toHaveLength(2);
  });

  it("reports a mismatch instead of truncating", () => {
    expect(() => alignTimes([0, 0.1, 0.2, 0.3], 2)).toThrow(ContractError);
    expect(() => alignTimes([0, 0.1], 5)).toThrow(ContractError);
  });
});

describe("toVec3Array", () => {
  it("reshapes a flat buffer row-major", () => {
    expect(toVec3Array([1, 2, 3, 4, 5, 6], 2)).toEqual([
      [1, 2, 3],
      [4, 5, 6],
    ]);
  });

  it("rejects a buffer of the wrong length", () => {
    expect(() => toVec3Array([1, 2, 3, 4], 2)).toThrow(ContractError);
  });
});

describe("validateVec3", () => {
  it("accepts three finite numbers", () => {
    expect(validateVec3("x0", [1, -2, 0.5])).toEqual([1, -2, 0.5]);
  });
  it("rejects non-finite entries", () => {
    expect(() => validateVec3("x0", [1, NaN, 0])).toThrow(ContractError);
  });
});

describe("assertTrajectory", () => {
  const good: Trajectory = {
    times: [0.1, 0.2, 0.3],
    positions: [[0, 0, 0], [1, 1, 1], [2, 2, 2]] as Vec3[],
    velocities: [[0, 0, 0], [1, 1, 1], [2, 2, 2]] as Vec3[],
    meta: {
      dt: 0.1, duration: 0.3, integrator: "forward_euler",
      dtype: "float32", includesInitialState: false, source: "test",
    },
  };

  it("passes a well-formed trajectory through untouched", () => {
    expect(assertTrajectory(good)).toBe(good);
  });

  it("rejects mismatched array lengths rather than padding", () => {
    expect(() => assertTrajectory({ ...good, velocities: good.velocities.slice(1) })).toThrow(
      ContractError,
    );
  });

  it("rejects non-monotonic times", () => {
    expect(() => assertTrajectory({ ...good, times: [0.1, 0.3, 0.2] })).toThrow(ContractError);
  });

  it("rejects non-finite positions", () => {
    const bad = { ...good, positions: [...good.positions] };
    bad.positions[1] = [NaN, 0, 0];
    expect(() => assertTrajectory(bad)).toThrow(ContractError);
  });

  it("rejects a trajectory too short to play", () => {
    expect(() =>
      assertTrajectory({ ...good, times: [0.1], positions: good.positions.slice(0, 1), velocities: good.velocities.slice(0, 1) }),
    ).toThrow(ContractError);
  });
});
