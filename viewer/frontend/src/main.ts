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
  for (const b of nav.querySelectorAll("button")) {
    b.classList.toggle("active", b.dataset.view === id);
  }
}

nav.addEventListener("click", (event) => {
  const target = event.target as HTMLElement;
  if (target.dataset.view) show(target.dataset.view);
});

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
