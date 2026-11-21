/** A small time-series plot of the turntable spin ω(t), with a playhead.
 *
 *  Draws numbers the backend sampled from the model's own drive function; nothing here evaluates the drive.
 *  Decimation for display is a drawing choice and never touches the data. */

import { el } from "./dom";

const MARGIN = { left: 40, right: 8, top: 8, bottom: 18 };
const HEIGHT = 120;
const MAX_POINTS = 4000;

export interface Range {
  lo: number;
  hi: number;
}

/** A y-range that holds every value with a little headroom. A constant series gets a visible band instead of a
 *  zero-height one, and non-finite input is refused rather than skipped, since a missing sample would be a lie. */
export function plotRange(values: ArrayLike<number>): Range {
  if (values.length === 0) throw new Error("plotRange needs at least one value");
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) throw new Error(`non-finite value at sample ${i}`);
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const span = hi - lo;
  const pad = span > 0 ? span * 0.08 : Math.max(Math.abs(hi) * 0.05, 0.5);
  return { lo: lo - pad, hi: hi + pad };
}

/** Indices to draw: every sample when few, otherwise an even stride that always keeps the last one. */
export function drawIndices(count: number, maxPoints = MAX_POINTS): number[] {
  if (count <= maxPoints) return Array.from({ length: count }, (_, i) => i);
  const stride = (count - 1) / (maxPoints - 1);
  return Array.from({ length: maxPoints }, (_, i) => Math.round(i * stride));
}

export class OmegaPlot {
  readonly element: HTMLElement;
  private readonly canvas = el("canvas", { class: "omega-plot" });
  private readonly empty = el("p", { class: "hint" }, ["Run a simulation to see ω(t)."]);
  private readonly base = document.createElement("canvas");
  private times: ArrayLike<number> = [];
  private values: ArrayLike<number> = [];
  private range: Range = { lo: 0, hi: 1 };
  private cursor = 0;

  constructor() {
    this.element = el("div", { class: "omega-wrap" }, [el("h3", {}, ["Turntable spin ω(t)"]), this.empty, this.canvas]);
    this.canvas.style.display = "none";
  }

  /** Replace the data. Validates here so a bad response fails visibly instead of drawing nonsense. */
  set(times: ArrayLike<number>, values: ArrayLike<number>): void {
    if (times.length !== values.length) {
      throw new Error(`ω has ${values.length} samples but there are ${times.length} times`);
    }
    this.range = plotRange(values);
    this.times = times;
    this.values = values;
    this.empty.style.display = "none";
    this.canvas.style.display = "block"; // visible before measuring, or clientWidth reads 0
    this.resizeAndRedraw();
  }

  /** Move the playhead. Cheap: blits the cached curve and draws one line. */
  setTime(time: number): void {
    this.cursor = time;
    if (this.times.length > 0) this.draw();
  }

  private size(): { w: number; h: number; scale: number } {
    const scale = window.devicePixelRatio || 1;
    const w = Math.max(this.canvas.clientWidth, 120);
    return { w, h: HEIGHT, scale };
  }

  private x(time: number, w: number): number {
    const t0 = this.times[0];
    const t1 = this.times[this.times.length - 1];
    const span = t1 - t0 || 1;
    return MARGIN.left + ((time - t0) / span) * (w - MARGIN.left - MARGIN.right);
  }

  private y(value: number, h: number): number {
    const { lo, hi } = this.range;
    return h - MARGIN.bottom - ((value - lo) / (hi - lo)) * (h - MARGIN.top - MARGIN.bottom);
  }

  private renderBase(values: ArrayLike<number>): void {
    const { w, h, scale } = this.size();
    this.base.width = w * scale;
    this.base.height = h * scale;
    const ctx = this.base.getContext("2d")!;
    ctx.scale(scale, scale);
    ctx.font = "10px system-ui, sans-serif";
    ctx.fillStyle = "#98a1b3";
    ctx.strokeStyle = "#2a3142";
    ctx.lineWidth = 1;

    // Frame, plus the y extremes and the time span as the only labels.
    ctx.strokeRect(MARGIN.left + 0.5, MARGIN.top + 0.5, w - MARGIN.left - MARGIN.right, h - MARGIN.top - MARGIN.bottom);
    ctx.textAlign = "right";
    ctx.fillText(this.range.hi.toFixed(2), MARGIN.left - 4, MARGIN.top + 8);
    ctx.fillText(this.range.lo.toFixed(2), MARGIN.left - 4, h - MARGIN.bottom);
    ctx.textAlign = "left";
    ctx.fillText(`${this.times[0].toFixed(1)} s`, MARGIN.left, h - 4);
    ctx.textAlign = "right";
    ctx.fillText(`${this.times[this.times.length - 1].toFixed(1)} s`, w - MARGIN.right, h - 4);

    ctx.strokeStyle = "#6ea8fe";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    drawIndices(values.length).forEach((i, k) => {
      const px = this.x(this.times[i], w);
      const py = this.y(values[i], h);
      if (k === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  private draw(): void {
    const { w, h, scale } = this.size();
    if (this.canvas.width !== w * scale) {
      // First draw, or the panel was resized: the cached curve no longer matches the canvas.
      this.resizeAndRedraw();
      return;
    }
    const ctx = this.canvas.getContext("2d")!;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.drawImage(this.base, 0, 0);
    ctx.scale(scale, scale);
    const px = this.x(Math.min(Math.max(this.cursor, this.times[0]), this.times[this.times.length - 1]), w);
    ctx.strokeStyle = "#e6e9f0";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(px, MARGIN.top);
    ctx.lineTo(px, h - MARGIN.bottom);
    ctx.stroke();
  }

  private resizeAndRedraw(): void {
    const { w, h, scale } = this.size();
    this.canvas.width = w * scale;
    this.canvas.height = h * scale;
    this.canvas.style.height = `${h}px`;
    this.renderBase(this.values);
    this.draw();
  }

}
