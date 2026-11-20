"""Studying JAX through physics simulations.

Importing this package enables JAX's 64-bit mode, which must happen before any
array is created.

Be aware that this splits the behaviour of a module that imports nothing from
this package, such as `harmonic_oscillator.py`, in two:

  uv run src/jax_physics/harmonic_oscillator.py  ->  float32 (this never runs)
  import jax_physics.harmonic_oscillator         ->  float64 (this runs first)

`sphere_on_turntable.py` is not affected: it imports `quaternions`, so the
package initialises either way and both routes give float64.

Same code, different numerics depending on how you start it. The browser viewer
sidesteps the question by loading the module directly from its path, so it
always reproduces the script's float32 behaviour. Pick one deliberately when
you care about precision.
"""

import jax

jax.config.update("jax_enable_x64", True)
