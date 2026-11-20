"""Where the physics lives. Nothing here changes it.

One file so there is a single answer to "which module does the viewer load
for which model". Each entry is a path plus a cached handle; the adapters in
`oscillator.py` and `sphere.py` import from here rather than each locating
their own module.

The viewer's whole coupling to the physics is these paths plus a handful of
function names the adapters call. Rename any of them and you get a clear
failure, never silently wrong output.
"""

from pathlib import Path
from types import ModuleType

from viewer.backend.loader import PhysicsModule

PHYSICS_DIR = Path(__file__).resolve().parents[2] / "src" / "jax_physics"

OSCILLATOR_PATH = PHYSICS_DIR / "harmonic_oscillator.py"
SPHERE_PATH = PHYSICS_DIR / "sphere_on_turntable.py"

oscillator_module = PhysicsModule(OSCILLATOR_PATH, "harmonic_oscillator_sim")
sphere_module = PhysicsModule(SPHERE_PATH, "sphere_on_turntable_sim")


def load() -> ModuleType:
    """Execute the oscillator module once and cache it."""
    return oscillator_module.load()


def reset() -> None:
    """Drop the oscillator cache; the next load() re-executes the file."""
    oscillator_module.reset()
