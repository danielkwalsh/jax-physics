# Simulation ↔ viewer contract

Scope: the existing harmonic oscillator in `src/jax_physics/harmonic_oscillator.py`, and a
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

World frame is right-handed: **+z up, +x right, +y into the screen**.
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

**(a) Guard the module side effects.** Importing `harmonic_oscillator` currently runs the
simulation, prints 999 rows, and opens a browser tab via `fig.show()`. Wrap
lines 49-56 in `if __name__ == "__main__":`. Until then the adapter suppresses
`Figure.show` during import, which is a shim, not a fix.

*Acceptance:* `python -c "import jax_physics.harmonic_oscillator"` prints nothing and opens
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

**(e) Decide on precision deliberately.** `uv run harmonic_oscillator.py` runs in
**float32** (the package `__init__` that enables x64 is bypassed), while
`import jax_physics.harmonic_oscillator` would run in **float64**. Same code, different
numerics depending on how it is started. The adapter pins float32 to match the
script and the ONNX export; make that choice explicit in your own code.

**(f) Not a bug, but know it.** Forward Euler on an oscillator is
unconditionally unstable. Energy grows ~10.5% over the default 10 s run and the
marker's amplitude visibly widens. That is your integrator, faithfully shown.
The viewer does not damp, clamp, or renormalise it.

## 7. Sphere interface

Conventions adopted for the rigid-sphere model:

- **Lab frame** as §5, right-handed, z up. "Lab" is the student's name for the
  fixed frame the viewer's own code calls "world" — one frame, two names.
- Quaternion ordering **`[w, x, y, z]`**, unit norm.
- Active rotation, **body frame → lab frame**.
- Angular velocity in the **lab frame**, rad/s.

Every state quantity is expressed in the lab frame. The quaternion is the only
entry naming both frames, because an orientation is a map rather than a vector.

Three.js `THREE.Quaternion` is `(x, y, z, w)` — a different ordering. The
conversion lives in exactly one place, `frontend/src/quaternion.ts`, and is unit
tested. Never pass a physics quaternion straight to Three.js.

### Where the code lives

The sphere is found exactly the way the oscillator is: one hardcoded path, one
named function. Physics stays in your directory; transport stays in the
viewer's.

| | |
| --- | --- |
| **You write** | `src/jax_physics/sphere_on_turntable.py` |
| **Function** | `run_sphere_simulation(initial_state, params, times)` |
| **Viewer calls it from** | `viewer/backend/sphere.py` |

State is a **pytree-registered dataclass** exposing five quantities:

```text
ball_position     (3,) m                  ball_velocity          (3,) m/s
ball_orientation  (4,) unit [w, x, y, z]  ball_angular_velocity  (3,) rad/s, lab
turntable_angle   scalar, rad about +z
```

`turntable_angle` is the one scalar, so it stacks to `(N,)` rather than
`(N, width)`. Names are spelled out rather than abbreviated — in particular
nothing is called `w`, which would read as the quaternion's scalar component.

The adapter never imports the dataclass. It reads each quantity off the
returned instance by name, so the type stays private to `sphere_on_turntable.py` and
you can restructure it freely. The *names* are part of the contract, because
the adapter has to find `ball_orientation` to check its norm and map each onto
a JSON key; renaming one is still a two-sided change.

On the wire each becomes its plural: `ball_positions`, `ball_velocities`,
`ball_orientations`, `ball_angular_velocities`, `turntable_angles`.

**Sampled turntable drive.** The response also carries `turntable_angular_velocities`, one value per entry of
`times`, so the viewer can plot the spin the model applied. `sphere_on_turntable.py` must define
`turntable_angular_velocity_history(params, times)` returning an array of shape `(len(times),)`; the adapter
calls it at exactly the response times and refuses a wrong shape or non-finite values. The response also carries
`turntable_angular_velocities_constant`: the same function evaluated on params built without the series (the
adapter calls `TurntableParams` again with only the fixed properties), so the viewer can overlay the constant spin
on the modulated one. With modulation off the two arrays are equal. The response also carries `ball_positions_constant`: the ball's
centre path from a second run of the model on those same constant-spin params, so the viewer can draw both paths.
The ball itself is animated from the applied run. The frontend only draws these numbers and
never evaluates the drive. (Euler uses the value at the left end of each step, so the plotted
value at a sample time is the drive at that instant, not an average over the step.)

**Optimiser.** `POST /api/sphere/optimize` takes the simulation inputs plus `target_position`, `num_iterations`
(1 to 2000) and the starting `control_coefficients`, `control_start_omega`, `control_final_omega`, `t_control` and `t_control_end`. It calls
`optimize_fourier_amplitudes(initial_state, params, times, target_position, num_iterations)` in
`sphere_on_turntable.py`, all plain values, with the search starting from `params.control_coefficients`. The model
returns `(coefficients, start_omega, final_omega, losses)`: coefficients of the same length as it was given, the
fitted start and final spins as scalars, and one loss per iteration
(`losses[0]` is the loss before any update). The adapter checks shapes and finiteness and returns them unchanged.
The response also carries `control_start_omega` and `control_final_omega`. The viewer writes the coefficients into its sliders and the spins into their fields (widening their range if needed, never clamping) and does not
simulate until asked.

#### Who builds the state

The student does. `sphere_on_turntable.py` must also define:

```python
TurntableState.from_components(position, velocity, orientation, angular_velocity, turntable_angle)
```

Each argument is a plain `list[float]`, already validated as finite and the
right length, with `orientation` already checked for unit norm. It returns one
instance of the state dataclass.

This split exists so that every JAX decision — `jnp.asarray` versus
`jnp.array`, float32 versus float64, weak typing — belongs to the person whose
numerics depend on it. If the adapter passed arrays it would be choosing a
dtype on the student's behalf. Validation stays on the viewer's side so there
is exactly one place that rejects a bad request, with one wording.

Dict states are **not** accepted. The adapter says so explicitly rather than
duck-typing both.

A contract quantity may be a **`@property`** rather than a stored field. The
adapter tests whether it can *read* each name, not whether it is declared, so
a quantity derived from the others never has to be duplicated on the state.
This matters because JAX only treats fields as leaves: a stored copy of a
derived value would be carried by `scan`, stacked, and — in a `tree.map` Euler
step — integrated independently of the thing it was derived from.

Write derived quantities against the **trailing** axes. The adapter reads them
off the stacked trajectory, so `jnp.linalg.norm(self.q)` collapses the whole
history to one number where `jnp.linalg.norm(self.q, axis=-1)` gives `(N,)`.
Shape checks still apply, so a property of the wrong width is rejected exactly
like a field of the wrong width.

#### Fixed parameters

Quantities that do not evolve travel separately, so the integrator's carry
holds only what changes:

```python
TurntableParams(ball_radius=..., ball_mass=..., turntable_radius=...,
                turntable_thickness=..., turntable_angular_velocity=...)
```

The class itself is the factory: all five arrive as plain floats, **passed by keyword**, and any other
field (friction constants, the drive) keeps its default, so adding a field needs no change here.

**Optional turntable control drive.** `control_coefficients` (plain floats, 1 to 64), `t_control`, `t_control_end`,
`control_start_omega` and `control_final_omega` are passed by keyword *only when the viewer's control switch is on*.
When it is off they are omitted, not sent as zeros, so the model runs its own defaults (a constant spin). Before
`t_control` the spin is the constant one, so it jumps there. From `t_control` to `t_control_end` it is an affine ramp
from `control_start_omega` to `control_final_omega` plus the sine series, whose basis spans exactly that interval.
After `t_control_end` it holds `control_final_omega`. The adapter validates the numbers (finite,
`0 <= t_control < duration`, `t_control_end > t_control`; the end may lie beyond the run) and raises rather than
repairing. The drive is evaluated only by your JAX code. Parameter names are
therefore part of the contract and their order is not — which is the point,
since inserting a parameter into a positional call silently shifts every
argument after it.

The lengths and the mass must be positive; the angular velocity is signed,
since the turntable may spin either way and zero means stationary. Whether
each becomes a traced leaf or a static field is the student's choice.

The result must also expose **`turntable_position`**, a 3-vector giving the
disk's centre in the lab frame. A `@property` derived from the thickness is
the natural form. The adapter reads it rather than recomputing it, so the
renderer cannot invent a geometry the simulation did not state.

Keeping parameters out of the state is not a style preference. `lax.scan`
stacks every leaf of its output, so a parameter living on the state would come
back as `(N,)` identical copies, and a `tree.map` Euler step would happily
integrate it.

The adapter echoes `radius` back in `meta`, and the view draws the sphere at
that size. This is the one case where a physical parameter and a rendering
quantity are the same number; the value still originates in the simulation
request, never in the renderer.

Return the same four keys with a leading time axis: `x (N,3)`, `v (N,3)`,
`q (N,4)`, `omega (N,3)`. The adapter accepts **either** `N == len(times)` or
`N == len(times) - 1`, so a `lax.scan` driver like the oscillator's works
unchanged; it pairs timestamps correctly for both and reports which in
`meta.includes_initial_state`.

### What the adapter checks

- every array has the right shape, or it raises
- timestamps strictly increase
- all values finite
- `|q| = 1` to within **1e-3** along the whole trajectory

That last one matters: \(\dot q = \tfrac12 [0, \omega_{lab}] \otimes q\) does
not preserve norm under numerical integration, so you must renormalise inside
your integrator. The adapter **rejects** drift rather than quietly fixing it,
because silently normalising would hide a real integration problem.

Note the side. Lab-frame angular velocity multiplies from the **left**; the
body-frame convention would be \(\tfrac12 q \otimes [0, \omega_{body}]\), from
the right. The two coincide only when \(q\) is the identity, so a mismatch
between the convention and the formula produces a plausible-looking trajectory
that rotates about the wrong axis, and no check here will catch it.

If `run_sphere_simulation` raises `NotImplementedError`, `/api/sphere` answers
**501** and the view says so. No synthetic trajectory is ever generated. The
sphere view also offers a **static pose preview**, labelled as such and
separate from simulation. Interpolation between samples is display-only SLERP.
