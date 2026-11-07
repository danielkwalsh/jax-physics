"""Converts the student's JAX trajectory into the plain-data viewer contract.

The only operations performed here are validation and conversion to JSON-safe
numbers. No resampling, padding, smoothing, or clamping. If the simulator
returns something inconsistent with `docs/simulation_viewer_contract.md`, this
raises rather than papering over it.
"""

import numpy as np

from viewer.backend import student_sim

MAX_STEPS = 200_000
SPATIAL_DIM = 3


class ContractError(ValueError):
    """The request or the simulator output violates the documented contract."""


def _validate_vector(name: str, value) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (SPATIAL_DIM,):
        raise ContractError(f"{name} must have shape ({SPATIAL_DIM},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ContractError(f"{name} must be finite, got {array.tolist()}")
    return array


def build_times(duration: float, dt: float) -> np.ndarray:
    """Assemble the time grid exactly as the student's script does."""
    if not np.isfinite(duration) or duration <= 0:
        raise ContractError(f"duration must be positive and finite, got {duration}")
    if not np.isfinite(dt) or dt <= 0:
        raise ContractError(f"dt must be positive and finite, got {dt}")
    if dt >= duration:
        raise ContractError(f"dt ({dt}) must be smaller than duration ({duration})")

    steps = int(np.ceil(duration / dt))
    if steps > MAX_STEPS:
        raise ContractError(f"requested {steps} steps exceeds the {MAX_STEPS} limit")

    return np.arange(0.0, duration, dt, dtype=np.float32)


def simulate_oscillator(
    x0: list[float],
    v0: list[float],
    duration: float,
    dt: float,
) -> dict:
    """Run the student's oscillator and return contract-shaped plain data."""
    import jax.numpy as jnp

    position0 = _validate_vector("x0", x0)
    velocity0 = _validate_vector("v0", v0)
    times = build_times(duration, dt)
    if times.size < 2:
        raise ContractError(f"time grid needs at least 2 points, got {times.size}")

    module = student_sim.load()
    initial_state = {"x": jnp.asarray(position0), "v": jnp.asarray(velocity0)}

    # The student's own entry point, called with its own integrator.
    history = module.run_simulation(module.update, initial_state, times)

    if not isinstance(history, dict) or {"x", "v"} - set(history):
        raise ContractError(f"expected a state dict with keys x and v, got {type(history).__name__}")

    positions = np.asarray(history["x"], dtype=np.float64)
    velocities = np.asarray(history["v"], dtype=np.float64)

    expected = (times.size - 1, SPATIAL_DIM)
    if positions.shape != expected:
        raise ContractError(f"positions shape {positions.shape} does not match expected {expected}")
    if velocities.shape != positions.shape:
        raise ContractError(f"velocities shape {velocities.shape} != positions shape {positions.shape}")

    # Contract §4: scan emits N-1 states and history[i] is the state at
    # times[i+1]. Pairing with times[1:] is the correct alignment. The initial
    # state is NOT synthesised here; its absence is reported in meta instead.
    sample_times = times[1:].astype(np.float64)
    if sample_times.size != positions.shape[0]:
        raise ContractError(f"{sample_times.size} timestamps for {positions.shape[0]} states")
    if not np.all(np.diff(sample_times) > 0):
        raise ContractError("timestamps are not strictly increasing")

    if not (np.all(np.isfinite(positions)) and np.all(np.isfinite(velocities))):
        raise ContractError("simulation produced non-finite values; check dt and initial conditions")

    return {
        "times": sample_times.tolist(),
        "positions": positions.tolist(),
        "velocities": velocities.tolist(),
        "meta": {
            "dt": float(dt),
            "duration": float(duration),
            "integrator": "forward_euler",
            "dtype": str(np.asarray(history["x"]).dtype),
            "includes_initial_state": False,
            "initial_state_time": float(times[0]),
            "source": "python-jax",
        },
    }
