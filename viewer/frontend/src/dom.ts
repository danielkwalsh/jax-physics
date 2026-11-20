/** Tiny DOM helpers. Deliberately not a framework. */

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Record<string, string> = {},
  children: (Node | string)[] = [],
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c);
  return node;
}

export function button(label: string, onClick: () => void): HTMLButtonElement {
  const b = el("button", {}, [label]);
  b.addEventListener("click", onClick);
  return b;
}

/** A labelled row of numeric inputs, e.g. a 3-vector. */
export function vectorField(
  label: string,
  values: number[],
  step = 0.1,
): { row: HTMLElement; read: () => number[]; write: (values: number[]) => void } {
  const inputs = values.map((v) => {
    const i = el("input", { type: "number", step: String(step), value: String(v) });
    return i;
  });
  const row = el("label", { class: "field" }, [el("span", {}, [label]), ...inputs]);
  return {
    row,
    read: () => inputs.map((i) => Number(i.value)),
    write: (next) => inputs.forEach((i, k) => (i.value = String(next[k]))),
  };
}

export function scalarField(
  label: string,
  value: number,
  step = 0.01,
  min?: number,
): { row: HTMLElement; read: () => number; write: (value: number) => void } {
  const attrs: Record<string, string> = { type: "number", step: String(step), value: String(value) };
  if (min !== undefined) attrs.min = String(min);
  const input = el("input", attrs);
  const row = el("label", { class: "field" }, [el("span", {}, [label]), input]);
  return { row, read: () => Number(input.value), write: (next) => (input.value = String(next)) };
}

export const SPEED_MIN = 0.1;
export const SPEED_MAX = 3;
export const REAL_TIME = 1;

/** Playback speed in simulated seconds per wall-clock second, so 1 is real time. The tick under the
 *  slider marks where 1× sits and the button returns to it exactly. `onChange` fires on every change,
 *  including the reset. */
export function speedField(onChange: (speed: number) => void): { row: HTMLElement; read: () => number } {
  const slider = el("input", {
    type: "range", min: String(SPEED_MIN), max: String(SPEED_MAX), step: "0.1", value: String(REAL_TIME),
  });
  const readout = el("span", { class: "speed-readout" });
  const read = () => Number(slider.value);
  const sync = () => {
    readout.textContent = `${read().toFixed(1)}×`;
    readout.classList.toggle("real-time", Math.abs(read() - REAL_TIME) < 1e-9);
    onChange(read());
  };
  slider.addEventListener("input", sync);

  const tick = el("div", { class: "speed-tick" }, [el("span", {}, ["1×"])]);
  tick.style.setProperty("--frac", String((REAL_TIME - SPEED_MIN) / (SPEED_MAX - SPEED_MIN)));
  const reset = button("1×", () => {
    slider.value = String(REAL_TIME);
    sync();
  });
  reset.className = "speed-reset";
  reset.title = "Real time: one simulated second per second";

  sync();
  const track = el("div", { class: "speed-track" }, [slider, tick]);
  const row = el("div", { class: "field speed-field" }, [el("span", {}, ["playback speed"]), readout, reset, track]);
  return { row, read };
}
