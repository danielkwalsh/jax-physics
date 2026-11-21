import { describe, expect, it } from "vitest";
import { drawIndices, plotRange, visibleTraces } from "../src/omegaPlot";

describe("visibleTraces", () => {
  it("shows only the selected trace by default", () => {
    expect(visibleTraces("fourier", false)).toEqual(["fourier"]);
    expect(visibleTraces("constant", false)).toEqual(["constant"]);
  });

  it("shows both whatever is selected, with the Fourier trace drawn last so it sits on top", () => {
    expect(visibleTraces("fourier", true)).toEqual(["constant", "fourier"]);
    expect(visibleTraces("constant", true)).toEqual(["constant", "fourier"]);
  });
});

describe("plotRange", () => {
  it("holds every value with headroom", () => {
    const { lo, hi } = plotRange([9.6, 10.2, 9.0, 9.6]);
    expect(lo).toBeLessThan(9.0);
    expect(hi).toBeGreaterThan(10.2);
  });

  it("gives a constant series a visible band, not zero height", () => {
    const { lo, hi } = plotRange([9.6, 9.6, 9.6]);
    expect(hi - lo).toBeGreaterThan(0.5);
    expect(lo).toBeLessThan(9.6);
    expect(hi).toBeGreaterThan(9.6);
  });

  it("refuses non-finite samples rather than skipping them", () => {
    expect(() => plotRange([1, Number.NaN, 2])).toThrow(/sample 1/);
    expect(() => plotRange([1, Infinity])).toThrow(/non-finite/);
  });

  it("refuses an empty series", () => {
    expect(() => plotRange([])).toThrow();
  });
});

describe("drawIndices", () => {
  it("keeps every sample when there are few", () => {
    expect(drawIndices(5)).toEqual([0, 1, 2, 3, 4]);
  });

  it("decimates evenly but always keeps the first and last sample", () => {
    const idx = drawIndices(60000, 4000);
    expect(idx).toHaveLength(4000);
    expect(idx[0]).toBe(0);
    expect(idx[idx.length - 1]).toBe(59999);
    expect(idx.every((v, k) => k === 0 || v > idx[k - 1])).toBe(true);
  });
});
