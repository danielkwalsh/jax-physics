# Simulation ↔ viewer contract

Scope: the existing harmonic oscillator in `src/jax_physics/jax_stuff.py`, and a
future rigid-sphere model. This is not a general simulation framework.

The browser knows nothing about equations of motion. It receives a finished
trajectory of plain numbers and plays it back.

---

## 1. What the oscillator actually is today

Measured from the committed code, not assumed.

| Question | Answer |
| --- | --- |
| Equations of motion | `spring_force` + `mass_dynamics` |
| Integrator | `update` (explicit forward Euler) |
| Trajectory driver | `run_simulation` via `jax.lax.scan` over `step` |
| State pytree | `{"x": f32[3], "v": f32[3]}` |
| Spatial dimension `D` | **3** — all three axes are live |
| Initial conditions | **parameterisable**: `run_simulation(update, initial_state, times)` |
| `k`, `m` | **not** parameterisable; read from module global `params` |
| Trajectory length | `len(times) - 1` |
| Includes `t=times[0]`? | **No** |
| Callable without plotting? | **No** — module-level side effects at import |

`D = 3` is not decorative. `spring_force` is elementwise, so the model is three
independent oscillators sharing one `k` and `m`. Initial conditions
`x0 = [1, 0.5, -0.25]`, `v0 = [0, 0.3, 0]` produce per-axis amplitudes
`[1.048, 0.613, 0.262]`. The viewer therefore exposes full 3-vector inputs.

## 2. Oscillator inputs

The viewer supplies exactly what the existing signature already accepts:

| Input | Type | Unit | Supported today |
| --- | --- | --- | --- |
| `x0` | 3 floats | m | yes |
| `v0` | 3 floats | m/s | yes |
| `duration` | float | s | yes, via `times` |
| `dt` | float | s | yes, via `times` |
| `k`, `m` | float | N/m, kg | **no — not exposed** |

`duration` and `dt` are assembled into `times = arange(0, duration, dt)` by the
adapter, exactly as the script does. `k` and `m` are deliberately absent from
the UI rather than present and inert; exposing them requires a student-owned
change (§6).

## 3. Oscillator outputs

A named object, not positional arrays — three parallel arrays are easy to
misalign and the names survive JSON transport:

```jsonc
{
  "times":      [t0, t1, ...],              // (N,)   seconds, strictly increasing
  "positions":  [[x,y,z], ...],             // (N, 3) metres
  "velocities": [[vx,vy,vz], ...],          // (N, 3) metres/second
  "meta": {
    "dt": 0.01,                             // requested integration step
    "integrator": "forward_euler",
    "dtype": "float32",
    "includes_initial_state": false,        // see §4
    "source": "python-jax" | "browser-onnx"
  }
}
```

`N == len(times) == len(positions) == len(velocities)` is enforced. The adapter
**raises** on shape or length mismatch rather than padding or truncating.

The frontend receives plain JSON numbers (or `Float32Array` from ONNX). No JAX
or Python objects cross the boundary.

## 4. The off-by-one, and how it is handled

`jax.lax.scan` runs over `(times[:-1], times[1:])`, so it produces `N-1` states,
and `history[i]` is the state at `times[i+1]`. The state at `times[0]` is never
emitted.

**The adapter pairs states with `times[1:]`.** That is the correct pairing, not a
correction. It does *not* prepend the initial state, because fabricating a
sample the simulator did not produce is exactly the silent fix this contract
forbids. `meta.includes_initial_state` is `false` so the viewer can say so.

Consequence: the first rendered frame is at `t = dt`, not `t = 0`. At
`dt = 0.01` this is invisible, but it is real and it is yours to fix (§6).

This same off-by-one is a live bug in your own plot:

```python
fig.add_trace(go.Scatter(x=times, y=np.array(positions)[:,0]))  # 1000 vs 999
```

Plotly silently truncates, so every plotted point is labelled one step early.

## 5. Coordinates, time, and units

World frame is right-handed: **+x right, +y up, +z toward the viewer**.
Positions in metres, velocities in m/s, angles in radians, time in seconds.

Three.js uses the same right-handed, y-up convention, so the oscillator needs
**no display transform** — physics `[x,y,z]` maps directly to Three.js
`(x,y,z)`. Only a uniform scale factor (pixels per metre) is applied, and that
is display-only. Any future divergence must go through an explicit adapter.

Four distinct clocks, never conflated:

| Concept | Owner | Where |
| --- | --- | --- |
| Simulation time | your JAX code | `times` array |
| Integration step `dt` | your JAX code | spacing of `times` |
| Animation frame time | browser | `requestAnimationFrame` |
| Playback time | viewer | `playback.ts` |

Playback time advances by `(wallClockDelta × speed)` and is used to *look up* a
position in the precomputed trajectory. **Frame rate cannot influence `dt`.**
The trajectory is computed once, before playback begins; pausing and resuming
never re-runs the integration.

The viewer linearly interpolates between stored samples for smoothness. This is
display-only: the interpolated value is never fed back, never stored, and is not
an integration method.

Pause freezes playback time; resume continues from it; reset returns playback to
`t = times[0]` and restores the entered initial conditions.

## 6. Student-owned changes

None of these are made for you. Each is small and none changes the physics.

**(a) Guard the module side effects.** Importing `jax_stuff` currently runs the
simulation, prints 999 rows, and opens a browser tab via `fig.show()`. Wrap
lines 49-56 in `if __name__ == "__main__":`. Until then the adapter suppresses
`Figure.show` during import, which is a shim, not a fix.

*Acceptance:* `python -c "import jax_physics.jax_stuff"` prints nothing and opens
no browser tab.

**(b) Include the initial state.** Have `run_simulation` prepend `initial_state`
to the history so `len == len(times)`. One option is to return
`jax.tree.map(lambda i, h: jnp.concatenate([i[None], h]), initial_state, history)`.

*Acceptance:* `run_simulation(update, s0, times)['x'].shape[0] == len(times)` and
row 0 equals `s0['x']`.

**(c) Make `k` and `m` arguments.** `mass_dynamics` closes over the global
`params`. Threading `params` through `mass_dynamics → update → step →
run_simulation` lets the viewer expose spring constant and mass, and is a
prerequisite for `jax.grad` with respect to them.

*Acceptance:* `run_simulation(update, s0, times, params={"spring":{"k":4.0},
"mass":{"m":1.0}})` doubles the oscillation frequency.

**(d) Delete the dead `update` parameter.** `run_simulation` takes `update` and
never uses it — `step` calls the module-level `update`. Verified: passing a
function that raises does not raise. Either use the argument or drop it.

**(e) Decide on precision deliberately.** `uv run jax_stuff.py` runs in
**float32** (the package `__init__` that enables x64 is bypassed), while
`import jax_physics.jax_stuff` would run in **float64**. Same code, different
numerics depending on how it is started. The adapter pins float32 to match the
script and the ONNX export; make that choice explicit in your own code.

**(f) Not a bug, but know it.** Forward Euler on an oscillator is
unconditionally unstable. Energy grows ~10.5% over the default 10 s run and the
marker's amplitude visibly widens. That is your integrator, faithfully shown.
The viewer does not damp, clamp, or renormalise it.

## 7. Sphere interface (not yet implemented)

Conventions adopted for the future rigid-sphere model:

- World frame as §5, right-handed, y up.
- Quaternion ordering **`[w, x, y, z]`**, unit norm.
- Active rotation, **body frame → world frame**.
- Angular velocity in the **body frame**, rad/s.

Three.js `THREE.Quaternion` is `(x, y, z, w)` — a different ordering. The
conversion lives in exactly one place, `frontend/src/quaternion.ts`, and is unit
tested. Never pass a physics quaternion straight to Three.js.

Trajectory shape to produce:

```text
times:              (N,)    s
positions:          (N, 3)  m
velocities:         (N, 3)  m/s
orientations:       (N, 4)  unit quaternion [w,x,y,z]
angular_velocities: (N, 3)  rad/s, body frame
```

The Python hook is `viewer/backend/sphere.py::simulate_sphere`, which raises
`NotImplementedError`. No synthetic trajectory is generated. The sphere view
currently offers a **static pose preview** only — it is labelled as such and is
not a simulation. Display-only SLERP is available for when real samples arrive.
