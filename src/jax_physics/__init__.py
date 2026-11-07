"""Studying JAX through physics simulations.

Importing this package enables JAX's 64-bit mode. This must happen before any
array is created, so keep this import at the top of notebooks and scripts.
"""

import jax

jax.config.update("jax_enable_x64", True)

from jax_physics.mechanics import (  # noqa: E402
    hamiltonian_energy,
    hamiltonian_field,
    lagrangian_energy,
    lagrangian_field,
    solve,
)

__all__ = [
    "hamiltonian_energy",
    "hamiltonian_field",
    "lagrangian_energy",
    "lagrangian_field",
    "solve",
]
