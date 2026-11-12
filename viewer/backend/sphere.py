"""Adapter for the student's rigid-sphere module.

Sibling of `oscillator.py`: find the file by path, call one named function,
validate the result against the contract, convert to plain numbers. The shared
rules live in `contract.py`. The physics lives in
`src/jax_physics/sphere_stuff.py`; this file never supplies a fallback
trajectory.
"""

import dataclasses
from pathlib import Path

import numpy as np

from viewer.backend.contract import (
    SPATIAL_DIM,
    ContractError,
    align_times,
    build_times,
    check_finite,
    check_sample_times,
    validate_positive_scalar,
    validate_vector,
)
from viewer.backend.loader import StudentModule

SPHERE_PATH = Path(__file__).resolve().parents[2] / "src" / "jax_physics" / "sphere_stuff.py"
ENTRY_POINT = "run_sphere_simulation"

#: The student owns the conversion from plain numbers to a JAX pytree, so the
#: adapter never imports their dataclass and never chooses a dtype. It
#: validates, then calls this. Dotted, so an alternative constructor on the
#: state class works as well as a module-level function.
STATE_FACTORY = "SphereState.from_components"

#: Fixed properties of the model, as opposed to what evolves. Built once and
#: passed alongside the state rather than carried through the scan, so the
#: integrator's carry stays exactly the quantities that change.
PARAMS_FACTORY = "SphereParams.from_components"

#: Quaternion integration drifts off the unit sphere; renormalising is the
#: student's job. We reject rather than silently fix, but allow honest drift.
QUATERNION_TOLERANCE = 1e-3

_sphere = StudentModule(SPHERE_PATH, "student_sphere")

#: Field names the student's state dataclass exposes, and their widths.
#: "omega" rather than "w" so it cannot be confused with q's scalar component.
#: The adapter reads these fields off the returned instance; it never imports
#: the type, so the dataclass itself stays private to sphere_stuff.py.
STATE_SHAPES = {"x": 3, "v": 3, "q": 4, "omega": 3}

_FACTORY_HELP = (
    f"{SPHERE_PATH.name} must define "
    f"{STATE_FACTORY}(position, velocity, orientation, angular_velocity), each a "
    f"plain list of floats, returning a pytree-registered dataclass with fields "
    f"{sorted(STATE_SHAPES)}. The adapter validates the numbers but deliberately "
    f"does not build the state: the dtype and array choices are yours. "
    f"To use a different name, change STATE_FACTORY in viewer/backend/sphere.py."
)

_PARAMS_HELP = (
    f"{SPHERE_PATH.name} must define {PARAMS_FACTORY}(radius), taking a plain "
    f"float in metres. The adapter checks it is positive and finite, then hands "
    f"it over; whether it becomes a traced leaf or a static field is your call. "
    f"To use a different name, change PARAMS_FACTORY in viewer/backend/sphere.py."
)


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


def _required(name: str, help_text: str):
    """Fetch a function the contract requires, failing with instructions."""
    try:
        return _sphere.entry_point(name)
    except AttributeError as error:
        raise ContractError(f"{error}\n\n{help_text}") from error


def simulate_sphere(
    position0: list[float] | None = None,
    velocity0: list[float] | None = None,
    orientation0: list[float] | None = None,
    angular_velocity0: list[float] | None = None,
    duration: float = 10.0,
    dt: float = 0.01,
    radius: float = 0.5,
) -> dict:
    """Run the student's sphere model and return contract-shaped plain data.

    Raises:
        SphereNotImplemented: while `run_sphere_simulation` is still a stub.
        ContractError: if inputs or the returned trajectory break the contract.
    """
    x0 = validate_vector("position0", position0 if position0 is not None else [0, 0, 0], 3, np.float64)
    v0 = validate_vector("velocity0", velocity0 if velocity0 is not None else [0, 0, 0], 3, np.float64)
    q0 = validate_vector("orientation0", orientation0 if orientation0 is not None else [1, 0, 0, 0], 4, np.float64)
    omega0 = validate_vector(
        "angular_velocity0", angular_velocity0 if angular_velocity0 is not None else [0, 0, 0], 3, np.float64
    )

    norm = float(np.linalg.norm(q0))
    if abs(norm - 1.0) > 1e-6:
        raise ContractError(f"orientation0 must be a unit quaternion [w,x,y,z], |q| = {norm:.9f}")

    sphere_radius = validate_positive_scalar("radius", radius)
    times = build_times(duration, dt)

    if not _sphere.exists:
        raise SphereNotImplemented(f"no sphere module at {SPHERE_PATH}")

    make_state = _required(STATE_FACTORY, _FACTORY_HELP)
    make_params = _required(PARAMS_FACTORY, _PARAMS_HELP)
    run = _required(ENTRY_POINT, f"{SPHERE_PATH.name} must define {ENTRY_POINT}(initial_state, params, times).")

    # Plain floats and lists, not arrays: the student's factories own every JAX
    # decision, including dtype. Passing numpy arrays would quietly pick one.
    initial_state = make_state(x0.tolist(), v0.tolist(), q0.tolist(), omega0.tolist())
    params = make_params(sphere_radius)

    try:
        history = run(initial_state, params, times)
    except NotImplementedError as error:
        raise SphereNotImplemented(str(error)) from error

    return _to_contract(history, times, dt, duration, sphere_radius)


def _to_contract(history, times: np.ndarray, dt: float, duration: float, radius: float) -> dict:
    # Read by field name off the instance. dataclasses.fields() works on any
    # dataclass, so the viewer never needs to import the student's type.
    if not dataclasses.is_dataclass(history) or isinstance(history, type):
        extra = " Dict states are no longer accepted." if isinstance(history, dict) else ""
        raise ContractError(
            f"{ENTRY_POINT} must return a dataclass instance with fields "
            f"{sorted(STATE_SHAPES)}, got {type(history).__name__}.{extra}"
        )

    present = {field.name for field in dataclasses.fields(history)}
    missing = sorted(set(STATE_SHAPES) - present)
    if missing:
        raise ContractError(f"returned {type(history).__name__} is missing field(s) {missing}; found {sorted(present)}")

    arrays = {key: np.asarray(getattr(history, key), dtype=np.float64) for key in STATE_SHAPES}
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
            # Echoed back so the renderer draws the sphere at the size the
            # model was given, instead of a constant chosen to look right.
            "radius": float(radius),
            # Reported from the student's own array, before the float64 cast.
            "dtype": str(np.asarray(history.x).dtype),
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
