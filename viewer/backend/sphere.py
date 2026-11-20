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
    validate_finite_scalar,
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
STATE_FACTORY = "TurntableState.from_components"

#: Fixed properties of the model, as opposed to what evolves. Built once and
#: passed alongside the state rather than carried through the scan, so the
#: integrator's carry stays exactly the quantities that change.
PARAMS_FACTORY = "TurntableParams.from_components"

#: Where the turntable's centre sits. Read off the params object rather than
#: recomputed here: it is a @property derived from the thickness, and the
#: renderer must not invent a geometry the simulation did not state.
TURNTABLE_POSITION = "turntable_position"

#: Quaternion integration drifts off the unit sphere; renormalising is the
#: student's job. We reject rather than silently fix, but allow honest drift.
QUATERNION_TOLERANCE = 1e-3

_sphere = StudentModule(SPHERE_PATH, "student_sphere")

#: Names the student's state exposes, and the width of each per sample.
#: `None` means a scalar, which stacks to (N,) rather than (N, width).
#: Read with getattr, so a stored field and a @property both satisfy this.
#: The adapter never imports the type; the dataclass stays private to
#: sphere_stuff.py.
STATE_SHAPES = {
    "ball_position": 3,
    "ball_velocity": 3,
    "ball_orientation": 4,
    "ball_angular_velocity": 3,
    "turntable_angle": None,
}

#: Attribute name -> JSON key. Plural on the wire, because each carries a
#: leading time axis; singular in Python, because the state describes one
#: instant. Written out rather than derived: "velocity" does not pluralise by
#: appending an s, and a silently wrong key is worse than a long literal.
WIRE_KEYS = {
    "ball_position": "ball_positions",
    "ball_velocity": "ball_velocities",
    "ball_orientation": "ball_orientations",
    "ball_angular_velocity": "ball_angular_velocities",
    "turntable_angle": "turntable_angles",
}
assert WIRE_KEYS.keys() == STATE_SHAPES.keys(), "every state quantity needs a wire key"

#: The one quantity whose name differs beyond pluralisation.
ORIENTATION = "ball_orientation"

_FACTORY_HELP = (
    f"{SPHERE_PATH.name} must define {STATE_FACTORY}(position, velocity, "
    f"orientation, angular_velocity, turntable_angle) — plain lists of floats "
    f"and a plain float — returning a pytree-registered dataclass exposing "
    f"{sorted(STATE_SHAPES)}. The adapter validates the numbers but deliberately "
    f"does not build the state: the dtype and array choices are yours. "
    f"To use a different name, change STATE_FACTORY in viewer/backend/sphere.py."
)

_PARAMS_HELP = (
    f"{SPHERE_PATH.name} must define {PARAMS_FACTORY}(ball_radius, ball_mass, "
    f"turntable_radius, turntable_thickness, turntable_angular_velocity), all "
    f"plain floats, and the result must expose `{TURNTABLE_POSITION}`. They are "
    f"passed by keyword, so the parameter names matter and their order does not. "
    f"The adapter checks the numbers are finite and the physical ones positive, "
    f"then hands them over; whether each becomes a traced leaf or a static field "
    f"is your call. To rename, change PARAMS_FACTORY in viewer/backend/sphere.py."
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


def _defined(obj, name: str) -> bool:
    """Is `name` declared on the object or its class, regardless of behaviour?

    Deliberately not `hasattr`. hasattr swallows AttributeError, so a @property
    whose body raises one is indistinguishable from a property that was never
    written — and the adapter would then advise the student to write code they
    already wrote. Looking the name up in the instance and the MRO separates
    "absent" from "present but broken".
    """
    if name in getattr(obj, "__dict__", {}):
        return True
    return any(name in vars(klass) for klass in type(obj).__mro__)


def _read(obj, name: str):
    """Read a contract quantity that is known to be defined, blaming it by name."""
    try:
        return getattr(obj, name)
    except Exception as error:
        raise ContractError(
            f"reading `{name}` off {type(obj).__name__} raised {type(error).__name__}: {error}"
        ) from error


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
    turntable_angle0: float = 0.0,
    duration: float = 100.0,
    dt: float = 0.01,
    ball_radius: float = 0.1,
    ball_mass: float = 0.2,
    turntable_radius: float = 1.0,
    turntable_thickness: float = 0.08,
    turntable_angular_velocity: float = 1.0,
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

    # Positive by physical necessity: a zero or negative length or mass is not
    # a configuration, it is a mistake.
    positive = {
        "ball_radius": validate_positive_scalar("ball_radius", ball_radius),
        "ball_mass": validate_positive_scalar("ball_mass", ball_mass),
        "turntable_radius": validate_positive_scalar("turntable_radius", turntable_radius),
        "turntable_thickness": validate_positive_scalar("turntable_thickness", turntable_thickness),
    }
    # Signed, unlike the lengths: the turntable may spin either way, and zero
    # is a legitimate request for a stationary one.
    spin = validate_finite_scalar("turntable_angular_velocity", turntable_angular_velocity)
    angle0 = validate_finite_scalar("turntable_angle0", turntable_angle0)

    times = build_times(duration, dt)

    if not _sphere.exists:
        raise SphereNotImplemented(f"no sphere module at {SPHERE_PATH}")

    make_state = _required(STATE_FACTORY, _FACTORY_HELP)
    make_params = _required(PARAMS_FACTORY, _PARAMS_HELP)
    run = _required(ENTRY_POINT, f"{SPHERE_PATH.name} must define {ENTRY_POINT}(initial_state, params, times).")

    # Plain floats and lists, not arrays: the student's factories own every JAX
    # decision, including dtype. Passing numpy arrays would quietly pick one.
    initial_state = make_state(x0.tolist(), v0.tolist(), q0.tolist(), omega0.tolist(), angle0)
    # By keyword: parameters get inserted over time, and a positional call
    # would silently shift every argument after the new one.
    params = make_params(**positive, turntable_angular_velocity=spin)

    try:
        history = run(initial_state, params, times)
    except NotImplementedError as error:
        raise SphereNotImplemented(str(error)) from error

    geometry = {**positive, "turntable_angular_velocity": spin, **_turntable_position(params)}
    return _to_contract(history, times, dt, duration, geometry)


def _turntable_position(params) -> dict:
    """Read the disk's centre off the params object, never recompute it."""
    if not _defined(params, TURNTABLE_POSITION):
        raise ContractError(
            f"the object from {PARAMS_FACTORY} must expose `{TURNTABLE_POSITION}`, "
            f"a 3-vector giving the turntable's centre in the lab frame. "
            f"A @property derived from the thickness is the natural form."
        )
    position = np.asarray(_read(params, TURNTABLE_POSITION), dtype=np.float64)
    if position.shape != (SPATIAL_DIM,):
        raise ContractError(f"{TURNTABLE_POSITION} must have shape ({SPATIAL_DIM},), got {position.shape}")
    check_finite(TURNTABLE_POSITION, position)
    return {TURNTABLE_POSITION: position.tolist()}


def _to_contract(history, times: np.ndarray, dt: float, duration: float, geometry: dict) -> dict:
    # Read by field name off the instance. dataclasses.fields() works on any
    # dataclass, so the viewer never needs to import the student's type.
    if not dataclasses.is_dataclass(history) or isinstance(history, type):
        extra = " Dict states are no longer accepted." if isinstance(history, dict) else ""
        raise ContractError(
            f"{ENTRY_POINT} must return a dataclass instance with fields "
            f"{sorted(STATE_SHAPES)}, got {type(history).__name__}.{extra}"
        )

    # Readable, not merely stored: a contract quantity may be a @property
    # derived from the others, so a model never has to keep a redundant copy
    # on the state just to satisfy the viewer. Everything below this point
    # goes through getattr anyway and cannot tell the difference.
    missing = sorted(key for key in STATE_SHAPES if not _defined(history, key))
    if missing:
        stored = sorted(field.name for field in dataclasses.fields(history))
        derived = sorted(name for name in vars(type(history)) if not name.startswith("_") and name not in stored)
        raise ContractError(
            f"returned {type(history).__name__} is missing {missing}; "
            f"has fields {stored} and attributes {derived}. A field or a @property both work."
        )

    arrays = {key: np.asarray(_read(history, key), dtype=np.float64) for key in STATE_SHAPES}
    rows = arrays["ball_position"].shape[0]

    for key, width in STATE_SHAPES.items():
        # width None marks a scalar per sample, which stacks to (N,).
        expected = (rows,) if width is None else (rows, width)
        if arrays[key].shape != expected:
            raise ContractError(f"{key} has shape {arrays[key].shape}, expected {expected}")

    sample_times, includes_initial = align_times(rows, times)
    check_sample_times(sample_times)
    for key, array in arrays.items():
        check_finite(key, array)

    drift = float(np.abs(np.linalg.norm(arrays[ORIENTATION], axis=1) - 1.0).max())
    if drift > QUATERNION_TOLERANCE:
        raise ContractError(
            f"orientations drift off the unit sphere by {drift:.3e} (tolerance "
            f"{QUATERNION_TOLERANCE:g}); renormalise q inside your integrator"
        )

    return {
        "times": sample_times.tolist(),
        **{WIRE_KEYS[key]: array.tolist() for key, array in arrays.items()},
        "meta": {
            "dt": float(dt),
            "duration": float(duration),
            # Echoed back so the renderer draws the ball and the turntable at
            # the sizes the model was given, not constants chosen to look right.
            **geometry,
            # Reported from the student's own array, before the float64 cast.
            "dtype": str(np.asarray(history.ball_position).dtype),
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
