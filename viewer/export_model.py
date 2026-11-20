"""Build step: compile the student's oscillator to ONNX for in-browser execution.

Run this whenever `src/jax_physics/harmonic_oscillator.py` changes. The exported artifact
is a compiled snapshot of the physics at export time; the viewer surfaces the
build timestamp so a stale model is visible rather than silent.

    uv run --with jax2onnx --with onnx --with onnxruntime python viewer/export_model.py

The heavy conversion dependencies are intentionally NOT in pyproject.toml. They
are needed only at export time, never at runtime.

The exported graph takes (x0, v0, times) as runtime inputs with a symbolic time
axis, so changing initial conditions, duration, or dt requires no re-export.
`k` and `m` are baked in as constants because they are module globals in the
student's code (contract §6c).
"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from viewer.backend import sources  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "frontend" / "public" / "models"
MODEL_PATH = OUTPUT_DIR / "oscillator.onnx"
META_PATH = OUTPUT_DIR / "oscillator.json"
TOLERANCE = 1e-12  # float64 agreement; float32 would need ~1e-6


def main() -> int:
    import jax
    import jax.numpy as jnp
    import jax2onnx

    # The oscillator file never imports the jax_physics package, so x64 is off by default and the graph would
    # trace as float32. The viewer owns this switch for the export; the student's file is not modified.
    jax.config.update("jax_enable_x64", True)

    module = sources.load()

    def simulate(x0, v0, times):
        """Exactly the student's entry point; no physics is redefined here."""
        history = module.run_simulation(module.update, {"x": x0, "v": v0}, times)
        return history["x"], history["v"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"converting {sources.OSCILLATOR_PATH.name} -> {MODEL_PATH.name}")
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
        output_path=str(MODEL_PATH),
    )
    print(f"  wrote {MODEL_PATH.stat().st_size / 1024:.1f} KiB")

    # Verify the artifact against a live JAX call before declaring success.
    import onnxruntime as ort

    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    input_names = [i.name for i in session.get_inputs()]
    output_names = [o.name for o in session.get_outputs()]

    x0 = np.array([1.0, 0.5, -0.25], np.float64)
    v0 = np.array([0.0, 0.3, 0.0], np.float64)
    times = np.arange(0.0, 10.0, 0.01, dtype=np.float64)

    got = session.run(None, dict(zip(input_names, [x0, v0, times], strict=True)))
    want_x, want_v = simulate(jnp.asarray(x0), jnp.asarray(v0), jnp.asarray(times))

    error_x = float(np.abs(got[0] - np.asarray(want_x)).max())
    error_v = float(np.abs(got[1] - np.asarray(want_v)).max())
    print(f"  onnx vs jax: max|dx|={error_x:.3e}  max|dv|={error_v:.3e}  (tol {TOLERANCE:g})")
    if max(error_x, error_v) > TOLERANCE:
        print("  FAILED: exported model disagrees with JAX", file=sys.stderr)
        return 1

    # Output names are misleading (loop_out_1 is positions). Record the order
    # so the frontend indexes positionally and never by name.
    META_PATH.write_text(
        json.dumps(
            {
                "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "source": str(sources.OSCILLATOR_PATH.relative_to(Path(__file__).resolve().parents[1])),
                "input_names": input_names,
                "output_names": output_names,
                "output_order": ["positions", "velocities"],
                "dtype": "float64",
                "integrator": "forward_euler",
                "verified_max_abs_error": max(error_x, error_v),
                "tolerance": TOLERANCE,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"  wrote {META_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
