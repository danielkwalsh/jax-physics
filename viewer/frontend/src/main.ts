/** Entry point: owns the animation loop and switches between views.
 *
 *  The loop measures wall-clock deltas and hands them to the active view. No
 *  physics is computed here or anywhere else in the frontend.
 */

import { createStage } from "./scene";
import { OscillatorView } from "./views/oscillator";
import { SphereView } from "./views/sphere";

interface View {
  readonly id: string;
  readonly panel: HTMLElement;
  readonly playbackPanel?: HTMLElement;
  onFrame(wallClockDelta: number): void;
  dispose(): void;
}

/** View shown on load. Must match the button marked `active` in index.html,
 *  otherwise the highlight flickers before the first render. */
const DEFAULT_VIEW = "sphere";

const canvas = document.getElementById("canvas") as HTMLCanvasElement;
const panel = document.getElementById("panel")!;
const nav = document.getElementById("views")!;

const stage = createStage(canvas);
let active: View | null = null;

function show(id: string): void {
  active?.dispose();
  panel.replaceChildren();
  active = id === "sphere" ? new SphereView(stage) : new OscillatorView(stage);
  panel.append(active.panel);
  document.getElementById("playback")!.replaceChildren(...(active.playbackPanel ? [active.playbackPanel] : []));
  for (const b of nav.querySelectorAll("button")) {
    b.classList.toggle("active", b.dataset.view === id);
  }
}

nav.addEventListener("click", (event) => {
  const target = event.target as HTMLElement;
  if (target.dataset.view) show(target.dataset.view);
  // Only on narrow screens, where the panel covers the stage. Collapsing the desktop column on
  // every tab switch would just be taking space away for no reason.
  if (overlaid.matches) setPanel(false);
});

/** One boolean, two presentations. Wide: the panel is a grid column that collapses to nothing, so
 *  the stage grows into the space. Narrow: it is a drawer over the stage, with a scrim. CSS owns
 *  which of those applies; this only records whether the panel is showing. */
const drawerToggle = document.getElementById("drawer-toggle")!;
const scrim = document.getElementById("scrim")!;
const main = document.querySelector("main")!;
const overlaid = window.matchMedia("(max-width: 900px)");

function setPanel(open: boolean): void {
  panel.classList.toggle("open", open);
  main.classList.toggle("panel-collapsed", !open);
  // The narrow-screen drawer is hidden by a transform, which leaves its controls focusable and in
  // the accessibility tree. `inert` takes the whole panel out of both while it is shut.
  panel.inert = !open;
  // The scrim belongs to the overlay presentation only; CSS hides it at wide widths regardless.
  scrim.hidden = !open;
  drawerToggle.setAttribute("aria-expanded", String(open));
  drawerToggle.setAttribute("aria-label", open ? "Hide controls" : "Show controls");
}

drawerToggle.addEventListener("click", () => setPanel(!panel.classList.contains("open")));
scrim.addEventListener("click", () => setPanel(false));
document.addEventListener("keydown", (event) => {
  // Dismissing an overlay with Escape is expected; silently shrinking a desktop column is not.
  if (event.key === "Escape" && overlaid.matches) setPanel(false);
});

// Shown by default when it costs nothing, hidden when it would cover the stage.
setPanel(!overlaid.matches);

show(DEFAULT_VIEW);

// Wall-clock driven. A slow frame produces a larger delta, so playback runs at
// the same real-time rate at 30, 60, or 120 fps. The integration timestep is
// fixed in the trajectory and is never consulted here.
let previous = performance.now();
function frame(now: number): void {
  // Clamp so a backgrounded tab does not jump the playhead on return.
  const delta = Math.min((now - previous) / 1000, 0.1);
  previous = now;
  active?.onFrame(delta);
  stage.render();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
