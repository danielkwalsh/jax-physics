"""Locates the student's oscillator module. Nothing here changes the physics.

The viewer's entire coupling to the oscillator is three names: this path, and
the functions `run_simulation` and `update` that `oscillator.py` calls. Rename any
of them and you get a clear failure, never silently wrong output.
"""

from pathlib import Path
from types import ModuleType

from viewer.backend.loader import StudentModule

SIM_PATH = Path(__file__).resolve().parents[2] / "src" / "jax_physics" / "jax_stuff.py"

_oscillator = StudentModule(SIM_PATH, "student_oscillator")


def load() -> ModuleType:
    """Execute the student's oscillator module once and cache it."""
    return _oscillator.load()


def reset() -> None:
    """Drop the cache; the next load() re-executes the file."""
    _oscillator.reset()
