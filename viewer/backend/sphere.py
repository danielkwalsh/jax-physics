"""Adapter for the student's rigid-sphere module.

Sibling of `oscillator.py`: find the file by path, call one named function,
validate the result against the contract, convert to plain numbers. The shared
rules live in `contract.py`. The physics lives in
`src/jax_physics/sphere_stuff.py`; this file never supplies a fallback
trajectory.
"""

from pathlib import Path

import numpy as np

from viewer.backend.contract import (
    SPATIAL_DIM,
    ContractError,
    align_times,
    build_times,
    check_finite,
    check_sample_times,
    validate_vector,
)
from viewer.backend.loader import StudentModule

SPHERE_PATH = Path(__file__).resolve().parents[2] / "src" / "jax_physics" / "sphere_stuff.py"
ENTRY_POINT = "run_sphere_simulation"

#: Quaternion integration drifts off the unit sphere; renormalising is the
#: student's job. We reject rather than silently fix, but allow honest drift.
QUATERNION_TOLERANCE = 1e-3

_sphere = StudentModule(SPHERE_PATH, "student_sphere")

#: Keys the student's run_sphere_simulation takes and returns. "omega" rather
#: than "w" so it cannot be confused with the quaternion's scalar component.
STATE_SHAPES = {"x": 3, "v": 3, "q": 4, "omega": 3}


class SphereNotImplemented(RuntimeError):
    """The student has not written the rigid-sphere dynamics yet."""


def reset() -> None:
    _sphere.reset()


def is_implemented() -> bool:
    """True once run_sphere_simulation returns instead of raising."""
    try:
        simulate_sphere(duration=0.02, dt=0.01)
    except SphereNotImplemented:
        return False
    except Exception:
        # Any other failure means it exists but is broken; let the caller see it.
        return True
    return True


def simulate_sphere(
    position0: list[float] | None = None,
    velocity0: list[float] | None = None,
    orientation0: list[float] | None = None,
    angular_velocity0: list[float] | None = None,
    duration: float = 10.0,
    dt: float = 0.01,
) -> dict:
    """Run the student's sphere model and return contract-shaped plain data.

    Raises:
        SphereNotImplemented: while `run_sphere_simulation` is still a stub.
        ContractError: if inputs or the returned trajectory break the contract.
    """
    import jax.numpy as jnp

    x0 = validate_vector("position0", position0 if position0 is not None else [0, 0, 0], 3, np.float64)
    v0 = validate_vector("velocity0", velocity0 if velocity0 is not None else [0, 0, 0], 3, np.float64)
    q0 = validate_vector("orientation0", orientation0 if orientation0 is not None else [1, 0, 0, 0], 4, np.float64)
    omega0 = validate_vector(
        "angular_velocity0", angular_velocity0 if angular_velocity0 is not None else [0, 0, 0], 3, np.float64
    )

    norm = float(np.linalg.norm(q0))
    if abs(norm - 1.0) > 1e-6:
        raise ContractError(f"orientation0 must be a unit quaternion [w,x,y,z], |q| = {norm:.9f}")

    times = build_times(duration, dt)

    if not _sphere.exists:
        raise SphereNotImplemented(f"no sphere module at {SPHERE_PATH}")

    run = _sphere.entry_point(ENTRY_POINT)
    initial_state = {
        "x": jnp.asarray(x0),
        "v": jnp.asarray(v0),
        "q": jnp.asarray(q0),
        "omega": jnp.asarray(omega0),
    }

    try:
        history = run(initial_state, times)
    except NotImplementedError as error:
        raise SphereNotImplemented(str(error)) from error

    return _to_contract(history, times, dt, duration)


def _to_contract(history, times: np.ndarray, dt: float, duration: float) -> dict:
    if not isinstance(history, dict) or set(STATE_SHAPES) - set(history):
        found = sorted(history) if isinstance(history, dict) else type(history).__name__
        raise ContractError(f"expected a dict with keys {sorted(STATE_SHAPES)}, got {found}")

    arrays = {key: np.asarray(history[key], dtype=np.float64) for key in STATE_SHAPES}
    rows = arrays["x"].shape[0]

    for key, width in STATE_SHAPES.items():
        if arrays[key].shape != (rows, width):
            raise ContractError(f"{key} has shape {arrays[key].shape}, expected ({rows}, {width})")

    sample_times, includes_initial = align_times(rows, times)
    check_sample_times(sample_times)
    for key, array in arrays.items():
        check_finite(key, array)

    drift = float(np.abs(np.linalg.norm(arrays["q"], axis=1) - 1.0).max())
    if drift > QUATERNION_TOLERANCE:
        raise ContractError(
            f"orientations drift off the unit sphere by {drift:.3e} (tolerance "
            f"{QUATERNION_TOLERANCE:g}); renormalise q inside your integrator"
        )

    return {
        "times": sample_times.tolist(),
        "positions": arrays["x"].tolist(),
        "velocities": arrays["v"].tolist(),
        "orientations": arrays["q"].tolist(),
        "angular_velocities": arrays["omega"].tolist(),
        "meta": {
            "dt": float(dt),
            "duration": float(duration),
            "dtype": str(np.asarray(history["x"]).dtype),
            "includes_initial_state": includes_initial,
            "quaternion_order": "wxyz",
            # "lab" is the viewer's world frame under the student's name for it.
            "quaternion_frame": "body_to_lab",
            "angular_velocity_frame": "lab",
            "max_quaternion_drift": drift,
            "spatial_dim": SPATIAL_DIM,
            "source": "python-jax",
        },
    }
