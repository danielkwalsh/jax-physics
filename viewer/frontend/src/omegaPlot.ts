/** A small time-series plot of the turntable spin ω(t), with a playhead.
 *
 *  Draws numbers the backend sampled from the model's own drive function; nothing here evaluates the drive.
 *  Two traces arrive per run: the Fourier-enhanced spin the simulation used, and the constant spin alone. The
 *  viewer chooses which to draw; choosing is display-only. Decimation for display is a drawing choice and never
 *  touches the data. */

import { el } from "./dom";

const MARGIN = { left: 40, right: 8, top: 8, bottom: 18 };
const HEIGHT = 120;
const MAX_POINTS = 4000;

export type TraceName = "fourier" | "constant";

export const TRACES: Record<TraceName, { label: string; colour: string; dash: number[] }> = {
  fourier: { label: "Fourier-enhanced", colour: "#2f7bff", dash: [] },
  constant: { label: "constant", colour: "#ff7a00", dash: [5, 3] },
};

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

/** Which traces to draw: both when asked, otherwise just the selected one. The constant trace goes first so the
 *  Fourier one is drawn on top of it. */
export function visibleTraces(selected: TraceName, both: boolean): TraceName[] {
  return both ? ["constant", "fourier"] : [selected];
}

export class OmegaPlot {
  readonly element: HTMLElement;
  private readonly canvas = el("canvas", { class: "omega-plot" });
  private readonly empty = el("p", { class: "hint" }, ["Run a simulation to see ω(t)."]);
  private readonly base = document.createElement("canvas");
  private readonly radios: Record<TraceName, HTMLInputElement>;
  private readonly bothBox = el("input", { type: "checkbox" });
  private times: ArrayLike<number> = [];
  private data: Record<TraceName, ArrayLike<number>> = { fourier: [], constant: [] };
  private selected: TraceName = "fourier";
  private range: Range = { lo: 0, hi: 1 };
  private cursor = 0;
  /** Called when the user changes which traces are shown, so other views can follow the same choice. */
  onVisibilityChange: (() => void) | null = null;

  constructor() {
    const name = `omega-trace-${Math.random().toString(36).slice(2)}`;
    const radio = (trace: TraceName) => {
      const input = el("input", { type: "radio", name });
      input.checked = trace === this.selected;
      input.addEventListener("change", () => {
        if (!input.checked) return;
        this.selected = trace;
        this.refresh();
        this.onVisibilityChange?.();
      });
      return input;
    };
    this.radios = { fourier: radio("fourier"), constant: radio("constant") };
    this.bothBox.checked = true;
    this.bothBox.title = "Show both the controlled and constant-spin comparison curves and paths.";
    this.bothBox.addEventListener("change", () => {
      this.refresh();
      this.onVisibilityChange?.();
    });

    const choice = (trace: TraceName) =>
      el("label", { class: "omega-choice" }, [this.radios[trace], TRACES[trace].label]);
    const controls = el("div", { class: "omega-controls" }, [
      choice("fourier"),
      choice("constant"),
      el("label", { class: "omega-choice" }, [this.bothBox, "show both"]),
    ]);
    this.element = el("div", { class: "omega-wrap" }, [
      el("h3", {}, ["Turntable spin ω(t)"]),
      controls,
      this.empty,
      this.canvas,
    ]);
    this.canvas.style.display = "none";
    this.syncControls();
  }

  /** Replace the data. Validates here so a bad response fails visibly instead of drawing nonsense. */
  set(times: ArrayLike<number>, fourier: ArrayLike<number>, constant: ArrayLike<number>): void {
    for (const [label, values] of [["Fourier-enhanced", fourier], ["constant", constant]] as const) {
      if (times.length !== values.length) {
        throw new Error(`${label} ω has ${values.length} samples but there are ${times.length} times`);
      }
      plotRange(values); // refuses non-finite samples before anything is stored
    }
    this.times = times;
    this.data = { fourier, constant };
    this.empty.style.display = "none";
    this.canvas.style.display = "block"; // visible before measuring, or clientWidth reads 0
    this.refresh();
  }

  /** Move the playhead. Cheap: blits the cached curve and draws one line. */
  setTime(time: number): void {
    this.cursor = time;
    if (this.times.length > 0) this.draw();
  }

  /** The traces currently selected for display. */
  visible(): TraceName[] {
    return this.traces();
  }

  private traces(): TraceName[] {
    return visibleTraces(this.selected, this.bothBox.checked);
  }

  /** The two radios are meaningless while both traces are shown, so they are disabled rather than hidden. */
  private syncControls(): void {
    const both = this.bothBox.checked;
    this.radios.fourier.disabled = both;
    this.radios.constant.disabled = both;
  }

  private refresh(): void {
    this.syncControls();
    if (this.times.length === 0) return;
    // One range over whatever is visible, so a trace never leaves the frame.
    const shown = this.traces();
    const values = new Float64Array(shown.reduce((n, t) => n + this.data[t].length, 0));
    let offset = 0;
    for (const t of shown) {
      values.set(Array.from(this.data[t]), offset);
      offset += this.data[t].length;
    }
    this.range = plotRange(values);
    this.resizeAndRedraw();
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

  private renderBase(): void {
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

    const indices = drawIndices(this.times.length);
    for (const trace of this.traces()) {
      const { colour, dash } = TRACES[trace];
      const values = this.data[trace];
      ctx.strokeStyle = colour;
      ctx.lineWidth = 1.5;
      ctx.setLineDash(dash);
      ctx.beginPath();
      indices.forEach((i, k) => {
        const px = this.x(this.times[i], w);
        const py = this.y(values[i], h);
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Legend inside the frame, one entry per visible trace.
    ctx.textAlign = "left";
    this.traces().forEach((trace, k) => {
      const { colour, label } = TRACES[trace];
      ctx.fillStyle = colour;
      ctx.fillText(`— ${label}`, MARGIN.left + 6, MARGIN.top + 12 + k * 12);
    });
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
    this.renderBase();
    this.draw();
  }
}
