import jax

# Redundant with the package import, but guarantees 64-bit mode even if a test
# module reaches for jax directly before importing jax_physics.
jax.config.update("jax_enable_x64", True)
