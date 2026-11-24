# Frontend parameter snapshot — 2026-11-23

Captured directly from the existing Chrome tab at `http://localhost:5173/`
(title: `jax-physics viewer`), on November 23, 2026, America/Los_Angeles.
Active view: **Rigid sphere**. Values below are the actual DOM input values,
not source-code defaults or accessibility floating-point approximations.

Repository context: branch `main`, HEAD
`fb232ca2b239c29411740afe5180ce4eaa06db97`. At capture,
`src/jax_physics/sphere_on_turntable.py` had uncommitted modifications;
the commit alone therefore does not fully identify the physics implementation.

## Initial state and simulation

Vectors are ordered `[x, y, z]`. The lab frame is right-handed with +z up,
+x right, and +y into the screen. Orientation is the active body-to-lab
quaternion `[w, x, y, z]`.

- Initial ball position x₀ (m): `[0.2, 0, 0.02]`
- Initial velocity v₀ (m/s): `[0, 0, 0]`
- Initial orientation q₀: `[1, 0, 0, 0]`
- Initial angular velocity ω₀ (rad/s, lab): `[100, 0, 0]`
- Initial turntable angle (rad): `0`
- Duration (s): `10`
- Integration dt (s): `0.001`
- Ball radius (m): `0.02`
- Ball mass (kg): `0.024`
- Turntable radius (m): `0.32`
- Turntable thickness (m): `0.01`
- Turntable ω (rad/s, +z): `9`

## Turntable modulation

- Modulate turntable spin: **checked**
- Start t_c (s): `0`
- End t_end (s): `8`
- Start spin ω_start (rad/s): `10`
- Final spin ω_end (rad/s): `9`

Coefficients b₁ through b₂₀, in rad/s, in mode order:

```json
[
  -0.5, 0.1, 0.75, 0.55, 0.5,
  0.45, 0.35, 0.3, 0.1, 0.05,
  -0.05, -0.15, -0.2, -0.3, -0.3,
  -0.35, -0.45, -0.4, -0.2, -0.45
]
```

The UI describes the spin before t_c as the constant turntable ω above.
Between t_c and t_end, with τ = t − t_c and L = t_end − t_c:

```text
ω(t) = ω_start + (ω_end − ω_start) τ/L + Σ[k=1..20] b_k sin(kπτ/L)
```

After t_end, spin holds ω_end. The optimiser fits the two spin endpoints
and the coefficients; t_c and t_end remain fixed.

## Optimiser and display

- Optimiser target position (m): `[0.2, 0, 0.02]`
- Optimiser iterations: `1000`
- Playback speed: `1` (1.0×)
- Turntable spin plot selection: **Fourier-enhanced** selected;
  **constant** unselected
- Show both: **unchecked**
- Status: `pose preview — not a simulation · |q| = 1.000000`
- Time readout: `t = —`; Start button disabled
- Plot: `Run a simulation to see ω(t).`

## Restore in the frontend

1. Open the viewer and select **Rigid sphere** before entering values.
2. Enter the initial state, geometry, duration, and integration dt above.
3. Check **modulate turntable spin**, enter its four scalar fields, and set
   all 20 mode sliders to the captured coefficients in order.
4. Restore the optimiser target and iteration count, playback speed,
   Fourier-enhanced selection, and unchecked **show both** setting.
5. Click **Apply pose** to reproduce the captured static preview, or
   **Run simulation** to compute a new trajectory from these settings.

Do not rely on **Turntable preset** to restore the exact coefficients:
the source preset at capture contains different values (for example,
b₁ = −0.515), while the live slider value was −0.5. Do not run the optimiser
as part of restoration: it replaces the coefficients and spin endpoints.
Switching views recreates the form, so restore these values after any view
switch. The original tab was inspected without changing any controls.

## Equivalent simulation request

This JSON maps the captured inputs to the current frontend's
`POST http://127.0.0.1:8000/api/sphere` request schema. It is provided for
later replay; no simulation request was sent during capture.

```json
{
  "position0": [0.2, 0, 0.02],
  "velocity0": [0, 0, 0],
  "orientation0": [1, 0, 0, 0],
  "angular_velocity0": [100, 0, 0],
  "turntable_angle0": 0,
  "duration": 10,
  "dt": 0.001,
  "ball_radius": 0.02,
  "ball_mass": 0.024,
  "turntable_radius": 0.32,
  "turntable_thickness": 0.01,
  "turntable_angular_velocity": 9,
  "control_coefficients": [
    -0.5, 0.1, 0.75, 0.55, 0.5,
    0.45, 0.35, 0.3, 0.1, 0.05,
    -0.05, -0.15, -0.2, -0.3, -0.3,
    -0.35, -0.45, -0.4, -0.2, -0.45
  ],
  "t_control": 0,
  "t_control_end": 8,
  "control_start_omega": 10,
  "control_final_omega": 9
}
```

For optimiser input, the additional captured fields are
`"target_position": [0.2, 0, 0.02]` and `"num_iterations": 1000`.
Playback and plot choices are frontend-only and are not simulation request fields.

## Scope

All 55 input controls in the active view were read, including vector components,
mode sliders, checkboxes, and radio buttons. The inactive Oscillator view has no
mounted form or retained view instance in the current frontend; it was not opened
because switching would discard the captured view's state. Camera/orbit state and
backend-only model constants are not exposed as parameter inputs and are not
included. This snapshot restores the form settings; it is not a trajectory export
or a guarantee of identical results after changes to the physics implementation.
