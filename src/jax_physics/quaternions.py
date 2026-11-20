"""Quaternion algebra for rigid-body orientation.

Quaternions here are `[w, x, y, z]` — scalar first — and represent an active
rotation carrying body coordinates into lab coordinates.
"""

import jax.numpy as jnp


def q_mult(a, b):
    """Hamilton product of two quaternions."""
    a0, av = a[0], a[1:]
    b0, bv = b[0], b[1:]

    out0 = a0 * b0 - jnp.dot(av, bv)
    outv = a0 * bv + b0 * av + jnp.cross(av, bv)
    return jnp.array([out0, outv[0], outv[1], outv[2]])


def quat_dot_from_omega(quat, omega):
    """q̇ for a lab-frame angular velocity: q̇ = ½ [0, ω_lab] ⊗ q.

    The pure quaternion goes on the LEFT because ω is expressed in the lab
    frame.
    """
    return 0.5 * q_mult(jnp.concatenate([jnp.zeros((1,)), omega], axis=0), quat)


def normalize(quat):
    """Project back onto the unit sphere to ensure quaternion sanity.
    """
    return quat / jnp.linalg.norm(quat)
