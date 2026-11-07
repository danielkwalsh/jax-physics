"""Studying JAX through physics simulations.

Importing this package enables JAX's 64-bit mode, which must happen before any
array is created.

Be aware that this splits the behaviour of `jax_stuff.py` in two:

  uv run src/jax_physics/jax_stuff.py   ->  float32 (this file never runs)
  import jax_physics.jax_stuff          ->  float64 (this file runs first)

Same code, different numerics depending on how you start it. The browser viewer
sidesteps the question by loading the module directly from its path, so it
always reproduces the script's float32 behaviour. Pick one deliberately when
you care about precision.
"""

import jax

jax.config.update("jax_enable_x64", True)
