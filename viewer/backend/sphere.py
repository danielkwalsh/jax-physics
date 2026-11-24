"""Adapter for the rigid-sphere model.

Sibling of `oscillator.py`: find the file by path, call one named function,
validate the result against the contract, convert to plain numbers. The shared
rules live in `contract.py`. The physics lives in
`src/jax_physics/sphere_on_turntable.py`; this file never supplies a fallback
trajectory.
"""

import dataclasses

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
from viewer.backend.sources import SPHERE_PATH, sphere_module

ENTRY_POINT = "run_sphere_simulation"

#: The student owns the conversion from plain numbers to a JAX pytree, so the
#: adapter never imports their dataclass and never chooses a dtype. It
#: validates, then calls this. Dotted, so an alternative constructor on the
#: state class works as well as a module-level function.
STATE_FACTORY = "TurntableState.from_components"

#: Fixed properties of the model, as opposed to what evolves. Built once and
#: passed alongside the state rather than carried through the scan, so the
#: integrator's carry stays exactly the quantities that change.
PARAMS_FACTORY = "TurntableParams"

#: The drive sampled at the response times, so the viewer can plot the spin that was actually applied. Called as
#: `(params, times) -> (N,)`; the model owns vectorising it, which keeps JAX out of this adapter.
OMEGA_HISTORY = "turntable_angular_velocity_history"

#: Tunes the drive's sine coefficients and start and final spins to steer the ball to a target. Called as
#: `(initial_state, params, times, target_position, num_iterations) -> (coefficients, start_omega, final_omega,
#: losses)`, with the starting values taken from `params`. The loop, the loss and the optimiser all belong to the model.
OPTIMIZER = "optimize_fourier_amplitudes"

#: Each iteration is a full simulation plus its gradient, so an unbounded request would tie the server up.
MAX_ITERATIONS = 2000

#: Where the turntable's centre sits. Read off the params object rather than
#: recomputed here: it is a @property derived from the thickness, and the
#: renderer must not invent a geometry the simulation did not state.
TURNTABLE_POSITION = "turntable_position"

#: Quaternion integration drifts off the unit sphere; renormalising is the
#: student's job. We reject rather than silently fix, but allow honest drift.
QUATERNION_TOLERANCE = 1e-3

_sphere = sphere_module

#: Names the student's state exposes, and the width of each per sample.
#: `None` means a scalar, which stacks to (N,) rather than (N, width).
#: Read with getattr, so a stored field and a @property both satisfy this.
#: The adapter never imports the type; the dataclass stays private to
#: sphere_on_turntable.py.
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


_OMEGA_HELP = (
    f"{SPHERE_PATH.name} must define {OMEGA_HISTORY}(params, times), returning the turntable's "
    f"angular velocity at each time as an array of shape (len(times),). Vectorising your drive function with "
    f"jax.vmap is the natural form."
)


_OPTIMIZER_HELP = (
    f"{SPHERE_PATH.name} must define {OPTIMIZER}(initial_state, params, times, target_position, num_iterations), "
    f"returning (coefficients, start_omega, final_omega, losses): coefficients with the same length as "
    f"params.control_coefficients, the two spins as scalars, and one loss per iteration. It starts from the "
    f"values already in params."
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


def _build_problem(
    position0, velocity0, orientation0, angular_velocity0, turntable_angle0, duration, dt, ball_radius, ball_mass,
    turntable_radius, turntable_thickness, turntable_angular_velocity, control_coefficients, t_control,
    t_control_end, control_start_omega, control_final_omega,
):
    """Validate every input and build the model's initial state and params. Shared by simulating and optimising."""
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
    control = _validate_control(
        control_coefficients, t_control, t_control_end, control_start_omega, control_final_omega, duration
    )

    if not _sphere.exists:
        raise SphereNotImplemented(f"no sphere module at {SPHERE_PATH}")

    make_state = _required(STATE_FACTORY, _FACTORY_HELP)
    make_params = _required(PARAMS_FACTORY, _PARAMS_HELP)

    # Plain floats and lists, not arrays: the student's factories own every JAX
    # decision, including dtype. Passing numpy arrays would quietly pick one.
    initial_state = make_state(x0.tolist(), v0.tolist(), q0.tolist(), omega0.tolist(), angle0)
    # By keyword: parameters get inserted over time, and a positional call
    # would silently shift every argument after the new one.
    params = make_params(**positive, turntable_angular_velocity=spin, **control)
    return initial_state, params, times, {**positive, "turntable_angular_velocity": spin}


def simulate_sphere(
    position0: list[float] | None = None,
    velocity0: list[float] | None = None,
    orientation0: list[float] | None = None,
    angular_velocity0: list[float] | None = None,
    turntable_angle0: float = 0.0,
    duration: float = 10.0,
    dt: float = 0.001,
    ball_radius: float = 0.02,
    ball_mass: float = 0.024,
    turntable_radius: float = 0.32,
    turntable_thickness: float = 0.01,
    turntable_angular_velocity: float = 9.6,
    control_coefficients: list[float] | None = None,
    t_control: float = 0.0,
    t_control_end: float | None = None,
    control_start_omega: float | None = None,
    control_final_omega: float | None = None,
) -> dict:
    """Run the student's sphere model and return contract-shaped plain data.

    Raises:
        SphereNotImplemented: while `run_sphere_simulation` is still a stub.
        ContractError: if inputs or the returned trajectory break the contract.

    The turntable drive is a constant spin until `t_control`; with control on, an affine ramp from `control_start_omega`
    to `control_final_omega` at `t_control_end`, plus a sine series over the same span, then `control_final_omega`
    held constant. Leaving `control_coefficients` as None leaves the drive out of the params call altogether, so the
    model runs exactly as it did before the series existed; the adapter never substitutes zeros on the model's behalf.
    """
    initial_state, params, times, fixed = _build_problem(
        position0, velocity0, orientation0, angular_velocity0, turntable_angle0, duration, dt, ball_radius,
        ball_mass, turntable_radius, turntable_thickness, turntable_angular_velocity, control_coefficients,
        t_control, t_control_end, control_start_omega, control_final_omega,
    )
    omega_history = _required(OMEGA_HISTORY, _OMEGA_HELP)
    run = _required(ENTRY_POINT, f"{SPHERE_PATH.name} must define {ENTRY_POINT}(initial_state, params, times).")

    try:
        history = run(initial_state, params, times)
    except NotImplementedError as error:
        raise SphereNotImplemented(str(error)) from error

    geometry = {**fixed, **_turntable_position(params)}
    result = _to_contract(history, times, dt, duration, geometry)
    result["turntable_angular_velocities"] = _sample_omega(omega_history, params, result["times"])
    # The same drive function on params with the series left out: the constant spin alone, for the viewer to
    # compare against. Built by the model's own factory, never computed here.
    constant_params = _required(PARAMS_FACTORY, _PARAMS_HELP)(**fixed)
    result["turntable_angular_velocities_constant"] = _sample_omega(omega_history, constant_params, result["times"])
    # The ball under that constant spin: a second run of the model, same initial state and times, so the viewer can
    # draw both centre paths. Skipped work is not an option here: with modulation off the params are identical and
    # the model is deterministic, but running it again keeps this path free of special cases.
    try:
        constant_history = run(initial_state, constant_params, times)
    except NotImplementedError as error:
        raise SphereNotImplemented(str(error)) from error
    constant_result = _to_contract(constant_history, times, dt, duration, geometry)
    result["ball_positions_constant"] = constant_result["ball_positions"]
    return result


def optimize_sphere(
    target_position: list[float],
    control_coefficients: list[float],
    control_start_omega: float,
    control_final_omega: float,
    t_control_end: float,
    t_control: float = 0.0,
    num_iterations: int = 100,
    position0: list[float] | None = None,
    velocity0: list[float] | None = None,
    orientation0: list[float] | None = None,
    angular_velocity0: list[float] | None = None,
    turntable_angle0: float = 0.0,
    duration: float = 10.0,
    dt: float = 0.001,
    ball_radius: float = 0.02,
    ball_mass: float = 0.024,
    turntable_radius: float = 0.32,
    turntable_thickness: float = 0.01,
    turntable_angular_velocity: float = 9.6,
) -> dict:
    """Run the model's optimiser and return the coefficients and final spin it found, with the loss history.

    Takes the same inputs as `simulate_sphere`, which it validates the same way, plus a target and an iteration
    count. `control_coefficients` and the two spins are the starting point. Nothing is simulated for display
    and nothing is clamped: the caller decides what to do with the result.
    """
    target = validate_vector("target_position", target_position, 3, np.float64)
    valid_count = isinstance(num_iterations, int) and not isinstance(num_iterations, bool)
    if not valid_count or not 1 <= num_iterations <= MAX_ITERATIONS:
        raise ContractError(f"num_iterations must be an integer from 1 to {MAX_ITERATIONS}, got {num_iterations!r}")

    initial_state, params, times, _ = _build_problem(
        position0, velocity0, orientation0, angular_velocity0, turntable_angle0, duration, dt, ball_radius,
        ball_mass, turntable_radius, turntable_thickness, turntable_angular_velocity, control_coefficients,
        t_control, t_control_end, control_start_omega, control_final_omega,
    )
    optimize = _required(OPTIMIZER, _OPTIMIZER_HELP)
    try:
        found, found_start_omega, found_final_omega, losses = optimize(
            initial_state, params, times, target.tolist(), num_iterations
        )
    except NotImplementedError as error:
        raise SphereNotImplemented(str(error)) from error

    found = np.asarray(found, dtype=np.float64)
    if found.shape != (len(control_coefficients),):
        raise ContractError(
            f"{OPTIMIZER} returned coefficients of shape {found.shape}, expected ({len(control_coefficients)},)"
        )
    check_finite(f"{OPTIMIZER} coefficients", found)
    spins = {}
    for label, value in (("start", found_start_omega), ("final", found_final_omega)):
        spin = np.asarray(value, dtype=np.float64)
        if spin.shape != ():
            raise ContractError(f"{OPTIMIZER} returned a {label} spin of shape {spin.shape}, expected a scalar")
        check_finite(f"{OPTIMIZER} {label} spin", spin)
        spins[label] = float(spin)
    losses = np.asarray(losses, dtype=np.float64)
    if losses.shape != (num_iterations,):
        raise ContractError(f"{OPTIMIZER} returned losses of shape {losses.shape}, expected ({num_iterations},)")
    check_finite(f"{OPTIMIZER} losses", losses)

    return {
        "control_coefficients": found.tolist(),
        "control_start_omega": spins["start"],
        "control_final_omega": spins["final"],
        "losses": losses.tolist(),
        "num_iterations": num_iterations,
        "target_position": target.tolist(),
    }


def _sample_omega(omega_history, params, sample_times: list[float]) -> list[float]:
    """Evaluate the drive at the response times and check the answer, never reshape it."""
    omegas = np.asarray(omega_history(params, np.asarray(sample_times, dtype=np.float64)), dtype=np.float64)
    if omegas.shape != (len(sample_times),):
        raise ContractError(f"{OMEGA_HISTORY} returned shape {omegas.shape}, expected ({len(sample_times)},)")
    check_finite(OMEGA_HISTORY, omegas)
    return omegas.tolist()


#: Enough for any drive worth studying; a runaway request fails loudly instead of building a huge array.
MAX_CONTROL_MODES = 64


def _validate_control(
    coefficients: list[float] | None,
    t_control: float,
    t_control_end: float | None,
    start_omega: float | None,
    final_omega: float | None,
    duration: float,
) -> dict:
    """Check the control drive and return the extra params keywords, or {} when it is switched off.

    The sine basis spans t_control to t_control_end. The end may lie beyond the run (the drive is then cut off at the
    run's end) but must come after the start.
    """
    if coefficients is None:
        return {}
    if not 1 <= len(coefficients) <= MAX_CONTROL_MODES:
        raise ContractError(f"control_coefficients needs 1 to {MAX_CONTROL_MODES} entries, got {len(coefficients)}")
    modes = validate_vector("control_coefficients", coefficients, len(coefficients), np.float64)
    start = validate_finite_scalar("t_control", t_control)
    if not 0 <= start < duration:
        raise ContractError(f"t_control must lie in [0, duration) = [0, {duration}), got {start}")
    if t_control_end is None:
        raise ContractError("t_control_end is required when control_coefficients is given")
    end = validate_finite_scalar("t_control_end", t_control_end)
    if end <= start:
        raise ContractError(f"t_control_end must be after t_control = {start}, got {end}")
    if start_omega is None:
        raise ContractError("control_start_omega is required when control_coefficients is given")
    if final_omega is None:
        raise ContractError("control_final_omega is required when control_coefficients is given")
    # Plain floats and a list, like everything else the model receives.
    return {
        "t_control": start,
        "t_control_end": end,
        "control_start_omega": validate_finite_scalar("control_start_omega", start_omega),
        "control_final_omega": validate_finite_scalar("control_final_omega", final_omega),
        "control_coefficients": modes.tolist(),
    }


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
