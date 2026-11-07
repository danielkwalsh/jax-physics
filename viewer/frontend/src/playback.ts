/** Playback clock over a precomputed trajectory.
 *
 *  THE INTEGRATOR IS NOT HERE. This advances a cursor through data that JAX
 *  already produced. Frame rate affects only how often we sample; it cannot
 *  change `dt`, the number of samples, or any simulated value.
 *
 *  Four separate ideas, kept separate:
 *    simulation time      -> trajectory.times (owned by JAX)
 *    integration step dt  -> spacing of those times (owned by JAX)
 *    animation frame time -> the wall-clock delta passed to advance()
 *    playback time        -> this.time
 */

import type { Trajectory, Vec3 } from "./types";

export interface Sample {
  position: Vec3;
  velocity: Vec3;
  /** Index of the stored sample at or before the playback time. */
  index: number;
  /** True when the value was interpolated between two stored samples. */
  interpolated: boolean;
}

export class PlaybackClock {
  readonly start: number;
  readonly end: number;
  speed = 1;

  private current: number;
  private running = false;

  constructor(private readonly trajectory: Trajectory) {
    this.start = trajectory.times[0];
    this.end = trajectory.times[trajectory.times.length - 1];
    this.current = this.start;
  }

  get time(): number {
    return this.current;
  }
  get playing(): boolean {
    return this.running;
  }
  get finished(): boolean {
    return this.current >= this.end;
  }
  /** 0..1 through the trajectory. */
  get progress(): number {
    return (this.current - this.start) / (this.end - this.start);
  }

  play(): void {
    if (this.finished) this.current = this.start;
    this.running = true;
  }
  /** Freeze at the current playback time. */
  pause(): void {
    this.running = false;
  }
  toggle(): void {
    this.running ? this.pause() : this.play();
  }
  /** Back to the first sample, stopped. Does not touch the trajectory. */
  reset(): void {
    this.current = this.start;
    this.running = false;
  }
  seek(time: number): void {
    this.current = Math.min(this.end, Math.max(this.start, time));
  }

  /** Advance by a wall-clock delta in seconds. No-op while paused, so a long
   *  pause does not cause a jump on resume. */
  advance(wallClockDelta: number): void {
    if (!this.running || wallClockDelta <= 0) return;
    this.current = Math.min(this.end, this.current + wallClockDelta * this.speed);
    if (this.current >= this.end) this.running = false;
  }

  /** Position and velocity at the current playback time.
   *  Linear interpolation between stored samples is DISPLAY ONLY: the result
   *  is never written back and is not an integration step. */
  sample(): Sample {
    const { times, positions, velocities } = this.trajectory;
    const i = lowerBound(times, this.current);

    if (i >= times.length - 1) {
      const last = times.length - 1;
      return { position: positions[last], velocity: velocities[last], index: last, interpolated: false };
    }

    const span = times[i + 1] - times[i];
    const alpha = span > 0 ? (this.current - times[i]) / span : 0;
    if (alpha <= 0) {
      return { position: positions[i], velocity: velocities[i], index: i, interpolated: false };
    }
    return {
      position: lerp3(positions[i], positions[i + 1], alpha),
      velocity: lerp3(velocities[i], velocities[i + 1], alpha),
      index: i,
      interpolated: true,
    };
  }
}

/** Largest index with times[index] <= value (binary search). */
export function lowerBound(times: ArrayLike<number>, value: number): number {
  let lo = 0;
  let hi = times.length - 1;
  if (value <= times[0]) return 0;
  if (value >= times[hi]) return hi;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (times[mid] <= value) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

export function lerp3(a: Vec3, b: Vec3, t: number): Vec3 {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}
