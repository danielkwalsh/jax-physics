# Oscillator viewer

A browser visualisation driven by the real simulation in
`src/jax_physics/harmonic_oscillator.py`. The viewer contains **no physics**: it asks for
a trajectory, gets back plain numbers, and plays them.

You do not need to know anything about frontend architecture to run this.

---

## Run it

Two commands. The first is a one-time build step; repeat it whenever you change
`harmonic_oscillator.py`.

```bash
# 1. compile your JAX oscillator to a 4.8 KiB artifact the browser can execute
uv run --with jax2onnx --with onnx --with onnxruntime python viewer/export_model.py

# 2. start the viewer
cd viewer/frontend && npm install && npm run dev
```

Open <http://localhost:5173>. Press **Start**.

### Optional: the live-Python backend

Lets the viewer call your code directly, with no export step, so edits to
`harmonic_oscillator.py` show up on reload.

```bash
uv run --group viewer uvicorn viewer.backend.server:app --port 8000 --reload
```

Then pick *Local Python (live JAX)* from the **backend** dropdown.

## Which execution path is used?

**Browser-native by default.** Your `run_simulation` is exported to ONNX and
executed in WebAssembly — 999 integration steps in about 27 ms, agreeing with
local JAX to 3.6e-7. No Python runs at render time.

The local-Python backend is an equal-status alternative behind the same
interface. Both implement `TrajectorySource` in `frontend/src/backends/`;
either can be deleted without touching the viewer. Full investigation of the
options is in [`docs/browser_export_feasibility.md`](../docs/browser_export_feasibility.md).

## How the viewer finds your simulation

There is no discovery or registry. Each model is one hardcoded path plus one
or two function names:

| Model | File the viewer reads | Functions it calls |
| --- | --- | --- |
| oscillator | `src/jax_physics/harmonic_oscillator.py` | `run_simulation`, `update` |
| sphere | `src/jax_physics/sphere_on_turntable.py` | `run_sphere_simulation` |

Those paths are `OSCILLATOR_PATH` and `SPHERE_PATH`, both in
`backend/sources.py`. Rename a file or a function and you get a
`FileNotFoundError` or an `AttributeError` listing what it found instead —
never silently wrong output.

Nothing reaches into your oscillator except one line, in `backend/oscillator.py`:

```python
history = module.run_simulation(module.update, initial_state, times)
```

The ONNX export calls the same entry point through the same loader, so the
browser and Python paths cannot disagree about which code they run. Your
equations, integrator, and `lax.scan` driver are untouched.

`backend/loader.py` loads your files **by path**, not via `import jax_physics`.
That is deliberate: the package `__init__` enables x64, which would silently
change your numerics from float32 to float64, and the viewer should show what
your script actually produces. It also means the viewer keeps working while the
package itself is mid-refactor.

### What crosses the interface

In:

| | type | unit |
| --- | --- | --- |
| `x0` | 3 floats | m |
| `v0` | 3 floats | m/s |
| `duration` | float | s |
| `dt` | float | s |

`k` and `m` are **not** exposed, because they are module globals and cannot be
supplied without changing your code. They are absent from the UI rather than
present and inert.

Out: `times (N,)`, `positions (N,3)`, `velocities (N,3)`, plus metadata.
Plain JSON numbers; no Python or JAX objects.

Full specification: [`docs/simulation_viewer_contract.md`](../docs/simulation_viewer_contract.md).

## Simulation time vs rendering time

These never touch:

- **Simulation time** and **integration `dt`** belong to your JAX code and are
  fixed inside the returned trajectory.
- **Animation frame time** is whatever the browser gives us, 30 or 60 or 144 Hz.
- **Playback time** advances by `wallClockDelta × speed` and is used to *look
  up* a position in the finished trajectory.

The trajectory is computed once, before playback starts. Pause and resume never
re-run the integration. A test asserts that 30, 60 and 120 fps reach identical
simulation times after the same wall-clock second.

The viewer linearly interpolates between stored samples so motion looks smooth
between frames. That is display-only: the result is never stored or fed back,
and it is not an integration method.

## Coordinates and quaternions

Right-handed lab frame, **+z up, +x right, +y into the screen**; metres, m/s,
radians, seconds. Three.js uses the same convention, so positions pass through
unchanged — only a camera framing scale is applied. "Lab" and "world" name the
same fixed frame; the physics uses the first, the renderer the second.

For the sphere, quaternions are `[w, x, y, z]`, unit norm, active rotation from
body frame to lab frame, with angular velocity in the **lab** frame. **Three.js
orders components `(x, y, z, w)`.** That conversion lives in exactly one place,
`frontend/src/quaternion.ts`, and is unit tested.

## What you need to implement for the rotating sphere

`run_sphere_simulation` lives in **`src/jax_physics/sphere_on_turntable.py`** — your
directory, alongside `harmonic_oscillator.py`. The viewer renders whatever it returns,
with no changes needed on this side.

```python
def make_initial_state(position, velocity, orientation, angular_velocity):
    """Four plain list[float], already validated. Returns your state dataclass."""


def run_sphere_simulation(initial_state, times):
    """Returns the same dataclass with a leading time axis on every field:
    x (N,3), v (N,3), q (N,4), omega (N,3)"""
```

State is a pytree-registered dataclass with fields `x`, `v`, `q`, `omega`. The
adapter reads them with `dataclasses.fields` and never imports your type, so
the class stays yours to restructure. You own `make_initial_state` because it
is where the dtype is chosen, and that is your call, not the viewer's.

A `lax.scan` driver carries over unchanged. The adapter takes
`N == len(times)` or `N == len(times) - 1`.

One thing to plan for: \(\dot q = \tfrac12 [0, \omega_{lab}] \otimes q\) does
not preserve `|q| = 1` under numerical integration, so renormalise inside your
integrator. The adapter rejects drift beyond 1e-3 rather than hiding it. The
pure quaternion goes on the **left** for lab-frame angular velocity; the right
is the body-frame convention, and swapping them rotates about the wrong axis
without tripping any check.

If the function raises `NotImplementedError`, `/api/sphere` returns 501 and the
view says so. No rotational dynamics are ever faked. The view also has a static
pose preview, clearly separated from simulation, and interpolation between
samples is display-only SLERP.

## Remaining work for a browser-only deployment

Mostly done — one symbolic-shape artifact already serves every initial
condition, duration, and timestep without re-export, so `npm run build` plus any
static host would work today. What is left:

1. **Re-export is manual.** Changing `harmonic_oscillator.py` needs `export_model.py` run
   again. The UI shows the artifact's build timestamp so staleness is visible.
   A file-watcher or pre-commit hook would close this.
2. **`k` and `m` are baked in** as constants until they become arguments.
3. **float64 in the artifact, float32 from the Python backend.** The exporter enables x64 itself; the
   oscillator file is untouched, so `/api/oscillator` still runs float32 and the two backends differ at ~1e-7.
4. **The 14.8 MB WASM runtime** dominates the bundle (3.9 MB gzipped). Fine
   locally; worth a CDN or a trimmed build for real hosting.

## Tests

```bash
uv run pytest                              # boundary tests (18)
cd viewer/frontend && npm test             # playback, quaternion, contract (50)
```

Python tests check that your real simulator is invoked, that initial conditions
reach it, that the adapter does not alter values, and that the exported ONNX
model matches JAX. Frontend tests cover frame-rate independence, pause/resume/
reset, interpolation, and quaternion ordering.

## Layout

```
src/jax_physics/           the physics
  harmonic_oscillator.py   the oscillator
  sphere_on_turntable.py   the sphere
  quaternions.py           quaternion algebra, shared
  studies/                 standalone investigations, not loaded here

viewer/                     transport and rendering only
  export_model.py          build step: your JAX -> ONNX
  backend/
    loader.py              executes physics files by path
    sources.py             where each model lives
    contract.py            shared rules both adapters obey
    oscillator.py          adapter: validate, call, convert to plain numbers
    sphere.py              adapter: the same four steps, plus |q| = 1
    server.py              FastAPI, one request -> one trajectory
  frontend/src/
    contract.ts            shared validation, used by both backends
    playback.ts            the playback clock (no physics)
    quaternion.ts          [w,x,y,z] <-> Three.js (x,y,z,w)
    backends/{onnx,http}.ts
    views/{oscillator,sphere}.ts
```
