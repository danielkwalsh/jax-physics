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
): { row: HTMLElement; read: () => number[] } {
  const inputs = values.map((v) => {
    const i = el("input", { type: "number", step: String(step), value: String(v) });
    return i;
  });
  const row = el("label", { class: "field" }, [el("span", {}, [label]), ...inputs]);
  return { row, read: () => inputs.map((i) => Number(i.value)) };
}

export function scalarField(
  label: string,
  value: number,
  step = 0.01,
  min?: number,
): { row: HTMLElement; read: () => number } {
  const attrs: Record<string, string> = { type: "number", step: String(step), value: String(value) };
  if (min !== undefined) attrs.min = String(min);
  const input = el("input", attrs);
  const row = el("label", { class: "field" }, [el("span", {}, [label]), input]);
  return { row, read: () => Number(input.value) };
}
