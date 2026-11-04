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
from jax_physics.systems import (  # noqa: E402
    double_pendulum_lagrangian,
    pendulum_hamiltonian,
    pendulum_lagrangian,
)

__all__ = [
    "double_pendulum_lagrangian",
    "hamiltonian_energy",
    "hamiltonian_field",
    "lagrangian_energy",
    "lagrangian_field",
    "pendulum_hamiltonian",
    "pendulum_lagrangian",
    "solve",
]
