"""Adapter for the student's harmonic oscillator.

Sibling of `sphere.py`: both validate a request, call one named function in
`src/jax_physics/`, check the result, and convert it to plain numbers. The
shared rules live in `contract.py`.
"""

import numpy as np

from viewer.backend import student_sim
from viewer.backend.contract import (
    SPATIAL_DIM,
    ContractError,
    align_times,
    build_times,
    check_finite,
    check_sample_times,
    validate_vector,
)


def simulate_oscillator(
    x0: list[float],
    v0: list[float],
    duration: float,
    dt: float,
) -> dict:
    """Run the student's oscillator and return contract-shaped plain data."""
    import jax.numpy as jnp

    position0 = validate_vector("x0", x0)
    velocity0 = validate_vector("v0", v0)
    times = build_times(duration, dt)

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

    # This model only ever produces the scan convention, so unlike the sphere
    # it pins the length rather than accepting both. align_times still does
    # the pairing, so the off-by-one lives in exactly one place.
    sample_times, includes_initial = align_times(positions.shape[0], times)
    check_sample_times(sample_times)
    check_finite("positions", positions)
    check_finite("velocities", velocities)

    return {
        "times": sample_times.tolist(),
        "positions": positions.tolist(),
        "velocities": velocities.tolist(),
        "meta": {
            "dt": float(dt),
            "duration": float(duration),
            "integrator": "forward_euler",
            "dtype": str(np.asarray(history["x"]).dtype),
            "includes_initial_state": includes_initial,
            "initial_state_time": float(times[0]),
            "source": "python-jax",
        },
    }
