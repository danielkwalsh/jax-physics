"""Adapter for the student's rigid-sphere module.

Mirrors `student_sim.py` + `adapter.py` exactly: find the file by path, call
one named function, validate the result against the contract, convert to plain
numbers. The physics lives in `src/jax_physics/sphere_stuff.py` and is not
implemented yet; this file never supplies a fallback trajectory.
"""

from pathlib import Path

import numpy as np

from viewer.backend.adapter import MAX_STEPS, SPATIAL_DIM, ContractError, build_times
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


def _validate_initial(name: str, value, length: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (length,):
        raise ContractError(f"{name} must have shape ({length},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ContractError(f"{name} must be finite, got {array.tolist()}")
    return array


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

    x0 = _validate_initial("position0", position0 if position0 is not None else [0, 0, 0], 3)
    v0 = _validate_initial("velocity0", velocity0 if velocity0 is not None else [0, 0, 0], 3)
    q0 = _validate_initial("orientation0", orientation0 if orientation0 is not None else [1, 0, 0, 0], 4)
    omega0 = _validate_initial(
        "angular_velocity0", angular_velocity0 if angular_velocity0 is not None else [0, 0, 0], 3
    )

    norm = float(np.linalg.norm(q0))
    if abs(norm - 1.0) > 1e-6:
        raise ContractError(f"orientation0 must be a unit quaternion [w,x,y,z], |q| = {norm:.9f}")

    times = build_times(duration, dt)
    if times.size < 2:
        raise ContractError(f"time grid needs at least 2 points, got {times.size}")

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

    # Accept either convention: a scan-driven loop emits N-1 states starting at
    # times[1]; a loop that includes the initial state emits N.
    if rows == times.size:
        sample_times = times.astype(np.float64)
        includes_initial = True
    elif rows == times.size - 1:
        sample_times = times[1:].astype(np.float64)
        includes_initial = False
    else:
        raise ContractError(f"got {rows} states for {times.size} timestamps; expected {times.size} or {times.size - 1}")

    if rows > MAX_STEPS:
        raise ContractError(f"{rows} samples exceeds the {MAX_STEPS} limit")
    if not np.all(np.diff(sample_times) > 0):
        raise ContractError("timestamps are not strictly increasing")
    for key, array in arrays.items():
        if not np.all(np.isfinite(array)):
            raise ContractError(f"{key} contains non-finite values")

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
