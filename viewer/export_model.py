"""Build step: compile the student's physics to ONNX for in-browser execution.

Run this whenever `src/jax_physics/harmonic_oscillator.py` or
`src/jax_physics/sphere_on_turntable.py` changes. The exported artifacts are compiled
snapshots of the physics at export time; the viewer surfaces the build timestamp so a
stale model is visible rather than silent.

    uv run --with jax2onnx --with onnx --with onnxruntime python viewer/export_model.py

The heavy conversion dependencies are intentionally NOT in pyproject.toml. They
are needed only at export time, never at runtime.

Both graphs take a symbolic time axis, so changing initial conditions, duration or dt
requires no re-export. What IS baked in:

  - oscillator: `k` and `m`, because they are module globals in the student's code
    (contract §6c)
  - sphere: the friction and ambient constants, which are dataclass defaults the panel
    does not expose, and the number of Fourier modes, because an array's length is part
    of the traced shape
"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from viewer.backend import sources  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent / "frontend" / "public" / "models"

OSCILLATOR_MODEL_PATH = OUTPUT_DIR / "oscillator.onnx"
OSCILLATOR_META_PATH = OUTPUT_DIR / "oscillator.json"
OSCILLATOR_TOLERANCE = 1e-12  # float64 agreement; float32 would need ~1e-6

SPHERE_MODEL_PATH = OUTPUT_DIR / "sphere.onnx"
SPHERE_META_PATH = OUTPUT_DIR / "sphere.json"
SPHERE_TOLERANCE = 1e-9  # looser than the oscillator: 15 000 Euler steps accumulate more rounding

#: Names the sphere model must define. Renaming any of them fails loudly here rather than
#: producing a graph that is quietly wrong.
SPHERE_ENTRY_POINT = "run_sphere_simulation"
SPHERE_STATE_FACTORY = "TurntableState.from_components"
SPHERE_PARAMS_FACTORY = "TurntableParams"
SPHERE_OMEGA_HISTORY = "turntable_angular_velocity_history"

#: Must match MODE_COUNT in viewer/frontend/src/views/sphere.ts. An array's length is part of the
#: traced shape, so changing it needs a re-export; the frontend checks this field and refuses a mismatch.
SPHERE_MODE_COUNT = 20

#: Positional contract with the frontend. ONNX names its own tensors unhelpfully (`loop_out_1` is
#: positions), so the viewer indexes by position and these lists are what it validates against.
SPHERE_INPUT_ORDER = [
    "position0",
    "velocity0",
    "orientation0",
    "angular_velocity0",
    "turntable_angle0",
    "ball_radius",
    "ball_mass",
    "turntable_radius",
    "turntable_thickness",
    "turntable_angular_velocity",
    "t_control",
    "t_control_end",
    "control_start_omega",
    "control_final_omega",
    "control_coefficients",
    "times",
]

SPHERE_OUTPUT_ORDER = [
    "positions",
    "velocities",
    "orientations",
    "angular_velocities",
    "turntable_angles",
    "turntable_omegas",
    "turntable_position",
]


def _relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def _write_meta(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"  wrote {path.name}")


def export_oscillator() -> int:
    import jax
    import jax.numpy as jnp
    import jax2onnx
    import onnxruntime as ort

    module = sources.load()

    def simulate(x0, v0, times):
        """Exactly the student's entry point; no physics is redefined here."""
        history = module.run_simulation(module.update, {"x": x0, "v": v0}, times)
        return history["x"], history["v"]

    print(f"converting {sources.OSCILLATOR_PATH.name} -> {OSCILLATOR_MODEL_PATH.name}")
    jax2onnx.to_onnx(
        simulate,
        [
            jax.ShapeDtypeStruct((3,), jnp.float64),
            jax.ShapeDtypeStruct((3,), jnp.float64),
            jax.ShapeDtypeStruct(("N",), jnp.float64),  # symbolic time axis
        ],
        model_name="oscillator",
        export_mode="web",
        return_mode="file",
        output_path=str(OSCILLATOR_MODEL_PATH),
    )
    print(f"  wrote {OSCILLATOR_MODEL_PATH.stat().st_size / 1024:.1f} KiB")

    session = ort.InferenceSession(str(OSCILLATOR_MODEL_PATH), providers=["CPUExecutionProvider"])
    input_names = [i.name for i in session.get_inputs()]
    output_names = [o.name for o in session.get_outputs()]

    x0 = np.array([1.0, 0.5, -0.25], np.float64)
    v0 = np.array([0.0, 0.3, 0.0], np.float64)
    times = np.arange(0.0, 10.0, 0.01, dtype=np.float64)

    got = session.run(None, dict(zip(input_names, [x0, v0, times], strict=True)))
    want_x, want_v = simulate(jnp.asarray(x0), jnp.asarray(v0), jnp.asarray(times))

    error_x = float(np.abs(got[0] - np.asarray(want_x)).max())
    error_v = float(np.abs(got[1] - np.asarray(want_v)).max())
    print(f"  onnx vs jax: max|dx|={error_x:.3e}  max|dv|={error_v:.3e}  (tol {OSCILLATOR_TOLERANCE:g})")
    if max(error_x, error_v) > OSCILLATOR_TOLERANCE:
        print("  FAILED: exported model disagrees with JAX", file=sys.stderr)
        return 1

    _write_meta(
        OSCILLATOR_META_PATH,
        {
            "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "source": _relative(sources.OSCILLATOR_PATH),
            "input_names": input_names,
            "output_names": output_names,
            "output_order": ["positions", "velocities"],
            "dtype": "float64",
            "integrator": "forward_euler",
            "verified_max_abs_error": max(error_x, error_v),
            "tolerance": OSCILLATOR_TOLERANCE,
        },
    )
    return 0


def sphere_scenarios() -> list[tuple[str, dict]]:
    """Cases the exported graph is checked against JAX on.

    Chosen to exercise branches the panel's defaults do not: a drive that reduces to a constant,
    a ball that leaves the platter, and a contact point starting at rest, which is where the
    friction law's gradient guard lives.
    """
    base = {
        "position0": [0.25, 0.0, 0.02],
        "velocity0": [0.0, 0.0, 0.0],
        "orientation0": [1.0, 0.0, 0.0, 0.0],
        "angular_velocity0": [100.0, 0.0, 0.0],
        "turntable_angle0": 0.0,
        "ball_radius": 0.02,
        "ball_mass": 0.024,
        "turntable_radius": 0.32,
        "turntable_thickness": 0.01,
        "turntable_angular_velocity": 9.0,
        "t_control": 1.0,
        "t_control_end": 8.0,
        "control_start_omega": 7.002831147765753,
        "control_final_omega": 13.320634996649451,
        "control_coefficients": [
            0.4267861779814707, 0.6466074364984237, 0.47081560249513454, 0.4314232098285047,
            0.3796674586216577, 0.33237904805967344, 0.2825093580494175, 0.23877076710150996,
            0.18064025608417317, 0.14894305919815204, 0.08142049838537531, 0.06610400355953058,
            -0.010585795538210575, -0.0069077817631343595, -0.09155864928987241, -0.06622137054941767,
            -0.155936075253201, -0.10360799154448393, -0.18962595731145704, -0.08537853535764264,
        ],
        "times": np.arange(0.0, 15.0, 0.001, dtype=np.float64),
    }
    zeros = [0.0] * SPHERE_MODE_COUNT

    constant = {
        **base,
        "control_start_omega": 9.0,
        "control_final_omega": 9.0,
        "control_coefficients": zeros,
    }
    # Starting beyond turntable_radius: the friction law's other branch, where the platter's
    # surface velocity under the ball is replaced by zero.
    off_platter = {**base, "position0": [0.45, 0.0, 0.02], "control_coefficients": zeros}
    # Contact point exactly matching the platter: zero relative velocity, where the norm's
    # gradient is guarded and lax.cond picks the static branch.
    at_rest = {
        **base,
        "angular_velocity0": [0.0, 0.0, 0.0],
        "velocity0": [0.0, 0.0, 0.0],
        "control_coefficients": zeros,
        "turntable_angular_velocity": 0.0,
        "control_start_omega": 0.0,
        "control_final_omega": 0.0,
    }
    # A short run on a coarse step, to confirm the symbolic time axis really is symbolic.
    short = {**base, "times": np.arange(0.0, 2.0, 0.005, dtype=np.float64)}

    return [
        ("panel defaults", base),
        ("constant drive", constant),
        ("starting off the platter", off_platter),
        ("contact point at rest", at_rest),
        ("short run, coarse dt", short),
    ]


def export_sphere() -> int:
    import jax
    import jax.numpy as jnp
    import jax2onnx
    import onnxruntime as ort

    make_state = sources.sphere_module.entry_point(SPHERE_STATE_FACTORY)
    make_params = sources.sphere_module.entry_point(SPHERE_PARAMS_FACTORY)
    run = sources.sphere_module.entry_point(SPHERE_ENTRY_POINT)
    omega_history = sources.sphere_module.entry_point(SPHERE_OMEGA_HISTORY)


    def simulate(
        position0, velocity0, orientation0, angular_velocity0, turntable_angle0,
        ball_radius, ball_mass, turntable_radius, turntable_thickness,
        turntable_angular_velocity, t_control, t_control_end,
        control_start_omega, control_final_omega, control_coefficients, times,
    ):
        """The student's entry point, plus the drive sampled at the same rows it returns.

        `run` is driven by lax.scan, so it yields one row per step — len(times) - 1 rows, for
        times[1:]. The drive is sampled on those same times so every output has one length and the
        browser never has to align anything. This mirrors viewer/backend/sphere.py::_sample_omega.
        """
        state = make_state(position0, velocity0, orientation0, angular_velocity0, turntable_angle0)
        params = make_params(
            ball_radius=ball_radius,
            ball_mass=ball_mass,
            turntable_radius=turntable_radius,
            turntable_thickness=turntable_thickness,
            turntable_angular_velocity=turntable_angular_velocity,
            t_control=t_control,
            t_control_end=t_control_end,
            control_start_omega=control_start_omega,
            control_final_omega=control_final_omega,
            control_coefficients=control_coefficients,
        )
        history = run(state, params, times)
        return (
            history.ball_position,
            history.ball_velocity,
            history.ball_orientation,
            history.ball_angular_velocity,
            history.turntable_angle,
            omega_history(params, times[1:]),
            # Derived from turntable_thickness by the model. Emitted rather than recomputed in the
            # browser, so the disk is drawn where the simulation put it.
            params.turntable_position,
        )

    scalar = jax.ShapeDtypeStruct((), jnp.float64)
    specs = [
        jax.ShapeDtypeStruct((3,), jnp.float64),  # position0
        jax.ShapeDtypeStruct((3,), jnp.float64),  # velocity0
        jax.ShapeDtypeStruct((4,), jnp.float64),  # orientation0
        jax.ShapeDtypeStruct((3,), jnp.float64),  # angular_velocity0
        scalar,  # turntable_angle0
        scalar, scalar, scalar, scalar,  # ball_radius, ball_mass, turntable_radius, turntable_thickness
        scalar,  # turntable_angular_velocity
        scalar, scalar,  # t_control, t_control_end
        scalar, scalar,  # control_start_omega, control_final_omega
        jax.ShapeDtypeStruct((SPHERE_MODE_COUNT,), jnp.float64),
        jax.ShapeDtypeStruct(("N",), jnp.float64),  # symbolic time axis
    ]
    if len(specs) != len(SPHERE_INPUT_ORDER):
        print(f"  FAILED: {len(specs)} specs for {len(SPHERE_INPUT_ORDER)} named inputs", file=sys.stderr)
        return 1

    print(f"converting {sources.SPHERE_PATH.name} -> {SPHERE_MODEL_PATH.name}")
    try:
        jax2onnx.to_onnx(
            simulate,
            specs,
            model_name="sphere",
            export_mode="web",
            return_mode="file",
            output_path=str(SPHERE_MODEL_PATH),
        )
    except NotImplementedError as error:
        print(f"  FAILED: jax2onnx cannot lower an operation in {sources.SPHERE_PATH.name}", file=sys.stderr)
        print(f"  {error}", file=sys.stderr)
        return 1
    print(f"  wrote {SPHERE_MODEL_PATH.stat().st_size / 1024:.1f} KiB")

    session = ort.InferenceSession(str(SPHERE_MODEL_PATH), providers=["CPUExecutionProvider"])
    input_names = [i.name for i in session.get_inputs()]
    output_names = [o.name for o in session.get_outputs()]
    if len(output_names) != len(SPHERE_OUTPUT_ORDER):
        print(f"  FAILED: {len(output_names)} outputs for {len(SPHERE_OUTPUT_ORDER)} named", file=sys.stderr)
        return 1

    worst = 0.0
    worst_drift = 0.0
    for label, case in sphere_scenarios():
        args = [np.asarray(case[name], dtype=np.float64) for name in SPHERE_INPUT_ORDER]
        got = session.run(None, dict(zip(input_names, args, strict=True)))
        want = simulate(*[jnp.asarray(a) for a in args])

        # jax2onnx labels a scan's row axis with a placeholder symbol, so the graph's declared output
        # shapes prove nothing. Compare realised shapes: a mismatch that happens to broadcast, say
        # (1, rows) against (rows,), would otherwise slip through the elementwise check below.
        for name, g, w in zip(SPHERE_OUTPUT_ORDER, got, want, strict=True):
            if np.shape(g) != np.shape(w):
                print(f"  FAILED: {label}: {name} is {np.shape(g)} from onnx, {np.shape(w)} from jax", file=sys.stderr)
                return 1

        error = max(float(np.abs(np.asarray(g) - np.asarray(w)).max()) for g, w in zip(got, want, strict=True))
        # The orientation must stay on the unit sphere; the adapter refuses a trajectory that drifts off it.
        drift = float(np.abs(np.linalg.norm(got[SPHERE_OUTPUT_ORDER.index("orientations")], axis=-1) - 1.0).max())
        rows = got[0].shape[0]
        print(f"  {label:<26} rows={rows:<6} max|onnx-jax|={error:.3e}  |q|-1={drift:.3e}")
        worst, worst_drift = max(worst, error), max(worst_drift, drift)

    print(f"  worst over {len(sphere_scenarios())} scenarios: {worst:.3e}  (tol {SPHERE_TOLERANCE:g})")
    if worst > SPHERE_TOLERANCE:
        print("  FAILED: exported model disagrees with JAX", file=sys.stderr)
        return 1

    _write_meta(
        SPHERE_META_PATH,
        {
            "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "source": _relative(sources.SPHERE_PATH),
            "input_names": input_names,
            "output_names": output_names,
            "input_order": SPHERE_INPUT_ORDER,
            "output_order": SPHERE_OUTPUT_ORDER,
            "mode_count": SPHERE_MODE_COUNT,
            "dtype": "float64",
            "integrator": "forward_euler",
            "rows": "len(times) - 1, for times[1:]",
            "verified_max_abs_error": worst,
            "verified_max_quaternion_drift": worst_drift,
            "tolerance": SPHERE_TOLERANCE,
            "scenarios": [label for label, _ in sphere_scenarios()],
        },
    )
    return 0


def main() -> int:
    import jax

    # harmonic_oscillator.py never imports the jax_physics package, so x64 would be off and that graph
    # would trace as float32. The viewer owns this switch for the export; neither physics file is modified.
    jax.config.update("jax_enable_x64", True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return export_oscillator() or export_sphere()


if __name__ == "__main__":
    raise SystemExit(main())
