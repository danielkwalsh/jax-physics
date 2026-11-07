"""Loads a student module from its file path.

Used identically for the oscillator and the sphere, so there is exactly one
way the viewer finds physics code: a hardcoded path to a file in
`src/jax_physics/`, executed as a module.

Loading by path rather than `import jax_physics.<name>` is deliberate. The
package `__init__` enables x64, which would silently change float32 results to
float64; the viewer should reproduce what running the script produces. It also
keeps the viewer working while the package itself is mid-refactor.
"""

import contextlib
import importlib.util
import io
from pathlib import Path
from types import ModuleType


@contextlib.contextmanager
def quiet_import():
    """Swallow a module's import-time output and plot windows.

    TEMPORARY SHIM for modules that run work at import instead of under a
    `if __name__ == "__main__":` guard. See docs/simulation_viewer_contract.md §6a.
    """
    import plotly.graph_objects as go

    original_show = go.Figure.show
    go.Figure.show = lambda self, *args, **kwargs: None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        go.Figure.show = original_show


class StudentModule:
    """A lazily loaded handle on one of the student's files.

    The module is cached, but the cache is keyed on the file's modification
    time: editing the file on disk is enough to make the next call re-execute
    it. Without that, a long-running server keeps serving the version it first
    imported, and edits appear to have no effect.
    """

    def __init__(self, path: Path, name: str) -> None:
        self.path = path
        self.name = name
        self._module: ModuleType | None = None
        self._mtime: float | None = None

    @property
    def exists(self) -> bool:
        return self.path.exists()

    def reset(self) -> None:
        """Drop the cache so the next load() re-executes the file."""
        self._module = None
        self._mtime = None

    def load(self) -> ModuleType:
        mtime = self.path.stat().st_mtime if self.path.exists() else None
        if self._module is not None and mtime == self._mtime:
            return self._module

        if not self.path.exists():
            raise FileNotFoundError(f"student module not found at {self.path}")

        spec = importlib.util.spec_from_file_location(self.name, self.path)
        if spec is None or spec.loader is None:
            raise ImportError(f"could not build an import spec for {self.path}")

        module = importlib.util.module_from_spec(spec)
        with quiet_import():
            spec.loader.exec_module(module)

        self._module = module
        self._mtime = mtime
        return module

    def entry_point(self, function_name: str):
        """Fetch a required function, failing loudly if it was renamed."""
        module = self.load()
        function = getattr(module, function_name, None)
        if function is None or not callable(function):
            raise AttributeError(
                f"{self.path.name} must define a callable `{function_name}`; "
                f"found {sorted(n for n in vars(module) if not n.startswith('_'))}"
            )
        return function
