"""Shared rules every model's adapter obeys.

The checks live here so the oscillator and the sphere cannot drift apart on
what counts as a valid request or a valid trajectory. Model-specific logic
belongs in `oscillator.py` or `sphere.py`, not in this file.

The governing principle, from `docs/simulation_viewer_contract.md`: adapters
validate and convert. They never resample, pad, smooth, clamp, or renormalise.
A trajectory that violates the contract raises, because quietly repairing it
would hide a real problem in the simulation.
"""

import numpy as np

MAX_STEPS = 200_000
SPATIAL_DIM = 3


class ContractError(ValueError):
    """The request or the simulator output violates the documented contract."""


def validate_vector(name: str, value, length: int = SPATIAL_DIM, dtype=np.float32) -> np.ndarray:
    """A finite array of exactly `length` components, or raise."""
    array = np.asarray(value, dtype=dtype)
    if array.shape != (length,):
        raise ContractError(f"{name} must have shape ({length},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ContractError(f"{name} must be finite, got {array.tolist()}")
    return array


def validate_finite_scalar(name: str, value) -> float:
    """A finite scalar of either sign, or raise."""
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ContractError(f"{name} must be a number, got {value!r}") from error
    if not np.isfinite(number):
        raise ContractError(f"{name} must be finite, got {number}")
    return number


def validate_positive_scalar(name: str, value) -> float:
    """A finite, strictly positive scalar, or raise."""
    number = validate_finite_scalar(name, value)
    if number <= 0:
        raise ContractError(f"{name} must be positive, got {number}")
    return number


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

    times = np.arange(0.0, duration, dt, dtype=np.float32)
    if times.size < 2:
        raise ContractError(f"time grid needs at least 2 points, got {times.size}")
    return times


def align_times(rows: int, times: np.ndarray) -> tuple[np.ndarray, bool]:
    """Pair `rows` states with timestamps, accepting both loop conventions.

    A `lax.scan` driver emits N-1 states, the first of which is the state at
    `times[1]`; a loop that includes the initial state emits N. Returns the
    matching timestamps and whether the initial state was included.

    The missing initial state is never synthesised. Contract §4.
    """
    if rows == times.size:
        return times.astype(np.float64), True
    if rows == times.size - 1:
        return times[1:].astype(np.float64), False
    raise ContractError(f"got {rows} states for {times.size} timestamps; expected {times.size} or {times.size - 1}")


def check_sample_times(sample_times: np.ndarray) -> None:
    if sample_times.size > MAX_STEPS:
        raise ContractError(f"{sample_times.size} samples exceeds the {MAX_STEPS} limit")
    if not np.all(np.diff(sample_times) > 0):
        raise ContractError("timestamps are not strictly increasing")


def check_finite(name: str, array: np.ndarray) -> None:
    if not np.all(np.isfinite(array)):
        raise ContractError(f"{name} contains non-finite values")
