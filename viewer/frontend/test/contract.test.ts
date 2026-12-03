import { describe, expect, it } from "vitest";
import { alignTimes, assertTrajectory, buildTimes, maxAngularSpeed, toVec3Array, validateVec3 } from "../src/contract";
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

describe("maxAngularSpeed", () => {
  it("takes the largest magnitude, not the largest component", () => {
    const run = [[3, 4, 0], [5, 0, 0], [0, 0, 4.9]] as Vec3[];
    expect(maxAngularSpeed(run)).toBeCloseTo(5, 12);
  });

  it("is zero for a run with no samples", () => {
    expect(maxAngularSpeed([])).toBe(0);
  });

  it("survives the longest run buildTimes allows", () => {
    // This is the regression. buildTimes caps a run at 200 000 samples, and
    // Math.max(...speeds) cannot be given that many arguments: the ceiling is
    // the JavaScript stack, which node and a desktop browser put at about
    // 124 000 and a phone far lower. The spread this replaced threw
    // "Maximum call stack size exceeded" on a visitor's handset for a run of
    // only 15 000 samples, so the bug reached someone long before the
    // contract's own limit would have reached a laptop.
    const samples = 200_000;
    const run = Array.from({ length: samples }, (_, i): Vec3 => [0, 0, i === 123_456 ? 7 : 1]);
    expect(maxAngularSpeed(run)).toBeCloseTo(7, 12);
  });

  it("never passes the run to a function as arguments", () => {
    // Pins the cause rather than the symptom. The test above only fails where
    // the stack is small enough, so on a machine with a bigger one a spread
    // could pass it by luck; this one fails wherever it is run.
    const realMax = Math.max;
    const realHypot = Math.hypot;
    const guard = (name: string, real: typeof Math.max) =>
      (...args: number[]) => {
        if (args.length > 8) throw new Error(`Math.${name} was given ${args.length} arguments`);
        return real(...args);
      };
    Math.max = guard("max", realMax);
    Math.hypot = guard("hypot", realHypot);
    try {
      const run = Array.from({ length: 50_000 }, (): Vec3 => [1, 2, 2]);
      expect(maxAngularSpeed(run)).toBeCloseTo(3, 12);
    } finally {
      Math.max = realMax;
      Math.hypot = realHypot;
    }
  });
});
