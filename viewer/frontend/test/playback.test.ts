import { describe, expect, it } from "vitest";
import { PlaybackClock, lowerBound } from "../src/playback";
import type { Trajectory, Vec3 } from "../src/types";

/** A stand-in trajectory. Values are arbitrary; these tests are about the
 *  playback clock, never about physics. */
function fixture(n = 101, dt = 0.01): Trajectory {
  const times: number[] = [];
  const positions: Vec3[] = [];
  const velocities: Vec3[] = [];
  for (let i = 0; i < n; i++) {
    times.push(i * dt);
    positions.push([i, 2 * i, -i]);
    velocities.push([1, 0, 0]);
  }
  return {
    times,
    positions,
    velocities,
    meta: {
      dt, duration: n * dt, integrator: "forward_euler",
      dtype: "float32", includesInitialState: false, source: "test",
    },
  };
}

describe("PlaybackClock", () => {
  it("starts paused at the first sample", () => {
    const clock = new PlaybackClock(fixture());
    expect(clock.playing).toBe(false);
    expect(clock.time).toBe(0);
    expect(clock.sample().index).toBe(0);
  });

  it("does not advance while paused", () => {
    const clock = new PlaybackClock(fixture());
    clock.advance(0.5);
    expect(clock.time).toBe(0);
  });

  it("advances by wall-clock time scaled by playback speed", () => {
    const clock = new PlaybackClock(fixture());
    clock.play();
    clock.advance(0.1);
    expect(clock.time).toBeCloseTo(0.1, 10);
    clock.speed = 2;
    clock.advance(0.1);
    expect(clock.time).toBeCloseTo(0.3, 10);
  });

  it("reaches the same simulation time at 30, 60 and 120 fps", () => {
    // THE central guarantee: frame rate changes sampling, never the timeline.
    const results = [30, 60, 120].map((fps) => {
      const clock = new PlaybackClock(fixture());
      clock.play();
      for (let i = 0; i < fps; i++) clock.advance(1 / fps); // one wall-clock second
      return clock.time;
    });
    for (const t of results) expect(t).toBeCloseTo(results[0], 9);
    expect(results[0]).toBeCloseTo(1.0, 9);
  });

  it("never mutates the trajectory it plays", () => {
    const trajectory = fixture();
    const snapshot = JSON.stringify(trajectory);
    const clock = new PlaybackClock(trajectory);
    clock.play();
    for (let i = 0; i < 50; i++) {
      clock.advance(1 / 60);
      clock.sample();
    }
    expect(JSON.stringify(trajectory)).toBe(snapshot);
  });

  it("freezes on pause and continues from the same time on resume", () => {
    const clock = new PlaybackClock(fixture());
    clock.play();
    clock.advance(0.2);
    clock.pause();
    const frozen = clock.time;
    clock.advance(5);
    expect(clock.time).toBe(frozen);
    clock.play();
    clock.advance(0.1);
    expect(clock.time).toBeCloseTo(frozen + 0.1, 10);
  });

  it("resets to the start and stops", () => {
    const clock = new PlaybackClock(fixture());
    clock.play();
    clock.advance(0.4);
    clock.reset();
    expect(clock.time).toBe(0);
    expect(clock.playing).toBe(false);
    expect(clock.sample().index).toBe(0);
  });

  it("clamps at the end and reports finished", () => {
    const clock = new PlaybackClock(fixture());
    clock.play();
    clock.advance(999);
    expect(clock.finished).toBe(true);
    expect(clock.playing).toBe(false);
    expect(clock.time).toBeCloseTo(clock.end, 10);
  });

  it("replays from the start when played again after finishing", () => {
    const clock = new PlaybackClock(fixture());
    clock.play();
    clock.advance(999);
    clock.play();
    expect(clock.time).toBe(0);
    expect(clock.playing).toBe(true);
  });

  it("interpolates between stored samples for display only", () => {
    const clock = new PlaybackClock(fixture());
    clock.seek(0.005); // exactly between sample 0 and 1
    const sample = clock.sample();
    expect(sample.interpolated).toBe(true);
    expect(sample.position[0]).toBeCloseTo(0.5, 9);
    // The stored data is untouched: sample 0 is still exactly 0.
    expect(clock.sample().index).toBe(0);
  });

  it("supports paused scrubbing backward and to either endpoint without changing the run", () => {
    const trajectory = fixture();
    const snapshot = JSON.stringify(trajectory);
    const clock = new PlaybackClock(trajectory);
    clock.play();
    clock.advance(0.8);
    clock.pause();
    clock.seek(0.25);
    clock.advance(1);
    expect(clock.time).toBe(0.25);
    expect(clock.playing).toBe(false);
    clock.seek(-10);
    expect(clock.time).toBe(clock.start);
    clock.seek(10);
    expect(clock.time).toBe(clock.end);
    clock.seek(0.4);
    clock.play();
    clock.advance(0.1);
    expect(clock.time).toBeCloseTo(0.5);
    expect(JSON.stringify(trajectory)).toBe(snapshot);
  });

  it("returns stored values exactly when landing on a sample", () => {
    const clock = new PlaybackClock(fixture());
    clock.seek(0.03);
    const sample = clock.sample();
    expect(sample.interpolated).toBe(false);
    expect(sample.position).toEqual([3, 6, -3]);
  });
});

describe("lowerBound", () => {
  const times = [0, 1, 2, 3, 4];
  it.each([
    [-5, 0],
    [0, 0],
    [1.5, 1],
    [3.999, 3],
    [4, 4],
    [99, 4],
  ])("locates %s at index %i", (value, expected) => {
    expect(lowerBound(times, value)).toBe(expected);
  });
});
