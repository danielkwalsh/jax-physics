"""Loads the student's oscillator module. Nothing here changes the physics.

This deliberately loads `jax_stuff.py` by file path instead of importing
`jax_physics.jax_stuff`, for two reasons:

1. The package `__init__` enables x64, which would silently change the numerics
   relative to running `uv run jax_stuff.py` (float32). The viewer should show
   what the student's script actually produces.
2. It keeps the viewer uncoupled from package scaffolding the student may edit
   or delete.
"""

import contextlib
import importlib.util
import io
from pathlib import Path
from types import ModuleType

SIM_PATH = Path(__file__).resolve().parents[2] / "src" / "jax_physics" / "jax_stuff.py"

_cached: ModuleType | None = None


@contextlib.contextmanager
def _quiet_import():
    """Suppress `jax_stuff.py`'s import-time side effects.

    TEMPORARY SHIM. The module runs a simulation, prints 999 rows, and calls
    `fig.show()` at import, which opens a browser tab. See contract §6a: the
    real fix is a `if __name__ == "__main__":` guard, which is student-owned.
    """
    import plotly.graph_objects as go

    original_show = go.Figure.show
    go.Figure.show = lambda self, *args, **kwargs: None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        go.Figure.show = original_show


def load() -> ModuleType:
    """Import the student's module once and cache it."""
    global _cached
    if _cached is not None:
        return _cached

    if not SIM_PATH.exists():
        raise FileNotFoundError(f"student simulation not found at {SIM_PATH}")

    spec = importlib.util.spec_from_file_location("student_oscillator", SIM_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not build an import spec for {SIM_PATH}")

    module = importlib.util.module_from_spec(spec)
    with _quiet_import():
        spec.loader.exec_module(module)

    _cached = module
    return module
