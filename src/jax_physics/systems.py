"""Energy functions for a few standard systems.

Each returns a closure over the physical parameters, ready to hand to
`hamiltonian_field` or `lagrangian_field`.
"""

import jax
import jax.numpy as jnp

from jax_physics.mechanics import Hamiltonian, Lagrangian

GRAVITY = 9.80665


def pendulum_hamiltonian(mass: float = 1.0, length: float = 1.0, gravity: float = GRAVITY) -> Hamiltonian:
    """Simple pendulum in `(angle, angular momentum)`, both shaped `(1,)`."""

    def hamiltonian(q: jax.Array, p: jax.Array) -> jax.Array:
        kinetic = jnp.sum(p**2) / (2 * mass * length**2)
        potential = mass * gravity * length * jnp.sum(1 - jnp.cos(q))
        return kinetic + potential

    return hamiltonian


def pendulum_lagrangian(mass: float = 1.0, length: float = 1.0, gravity: float = GRAVITY) -> Lagrangian:
    """Simple pendulum in `(angle, angular velocity)`, both shaped `(1,)`."""

    def lagrangian(q: jax.Array, qdot: jax.Array) -> jax.Array:
        kinetic = 0.5 * mass * length**2 * jnp.sum(qdot**2)
        potential = -mass * gravity * length * jnp.sum(jnp.cos(q))
        return kinetic - potential

    return lagrangian


def double_pendulum_lagrangian(
    mass1: float = 1.0,
    mass2: float = 1.0,
    length1: float = 1.0,
    length2: float = 1.0,
    gravity: float = GRAVITY,
) -> Lagrangian:
    """Double pendulum in `(angles, angular velocities)`, both shaped `(2,)`.

    Angles are measured from straight down. This system is chaotic, which makes
    it a good way to watch an integrator's error tolerance actually matter.
    """

    def lagrangian(q: jax.Array, qdot: jax.Array) -> jax.Array:
        theta1, theta2 = q
        omega1, omega2 = qdot
        kinetic = (
            0.5 * (mass1 + mass2) * length1**2 * omega1**2
            + 0.5 * mass2 * length2**2 * omega2**2
            + mass2 * length1 * length2 * omega1 * omega2 * jnp.cos(theta1 - theta2)
        )
        potential = -(mass1 + mass2) * gravity * length1 * jnp.cos(theta1) - mass2 * gravity * length2 * jnp.cos(theta2)
        return kinetic - potential

    return lagrangian
