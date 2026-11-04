"""Equations of motion derived from a Hamiltonian or Lagrangian by autodiff.

Write down the energy of a system and the dynamics follow. Nothing here is
specialised to a particular system: `q` is a vector of generalised coordinates
of any length, so the same code runs a pendulum and an n-body problem.
"""

from collections.abc import Callable

import diffrax
import jax
import jax.numpy as jnp

# H(q, p) -> scalar energy, where q and p are vectors of generalised
# coordinates and conjugate momenta.
Hamiltonian = Callable[[jax.Array, jax.Array], jax.Array]

# L(q, qdot) -> scalar, where qdot is the time derivative of q.
Lagrangian = Callable[[jax.Array, jax.Array], jax.Array]

# diffrax vector field: (t, state, args) -> d(state)/dt
VectorField = Callable[[jax.Array, tuple[jax.Array, jax.Array], None], tuple[jax.Array, jax.Array]]


def hamiltonian_field(hamiltonian: Hamiltonian) -> VectorField:
    """Hamilton's equations: dq/dt = dH/dp, dp/dt = -dH/dq.

    The state is `(q, p)`.
    """
    dh_dq = jax.grad(hamiltonian, argnums=0)
    dh_dp = jax.grad(hamiltonian, argnums=1)

    def field(t, state, args):
        q, p = state
        return dh_dp(q, p), -dh_dq(q, p)

    return field


def lagrangian_field(lagrangian: Lagrangian) -> VectorField:
    """Euler-Lagrange equations, solved for the accelerations.

    The state is `(q, qdot)`. Expanding d/dt(dL/dqdot) = dL/dq by the chain
    rule gives a linear system in the accelerations,

        (d2L/dqdot2) qddot = dL/dq - (d2L/dq dqdot) qdot

    whose matrices come straight from `jax.hessian` and `jax.jacfwd`. The mass
    matrix must be invertible, which holds for the usual kinetic energies.
    """
    dl_dq = jax.grad(lagrangian, argnums=0)
    mass_matrix = jax.hessian(lagrangian, argnums=1)
    coriolis = jax.jacfwd(jax.grad(lagrangian, argnums=1), argnums=0)

    def field(t, state, args):
        q, qdot = state
        rhs = dl_dq(q, qdot) - coriolis(q, qdot) @ qdot
        qddot = jnp.linalg.solve(mass_matrix(q, qdot), rhs)
        return qdot, qddot

    return field


def hamiltonian_energy(hamiltonian: Hamiltonian, trajectory: tuple[jax.Array, jax.Array]) -> jax.Array:
    """Energy at each step of a `(q, p)` trajectory."""
    return jax.vmap(hamiltonian)(*trajectory)


def lagrangian_energy(lagrangian: Lagrangian, trajectory: tuple[jax.Array, jax.Array]) -> jax.Array:
    """Energy at each step of a `(q, qdot)` trajectory, via the Legendre transform.

    E = qdot . dL/dqdot - L, which equals the Hamiltonian expressed in velocities.
    """
    dl_dqdot = jax.grad(lagrangian, argnums=1)

    def energy(q, qdot):
        return qdot @ dl_dqdot(q, qdot) - lagrangian(q, qdot)

    return jax.vmap(energy)(*trajectory)


def solve(
    field: VectorField,
    y0: tuple[jax.Array, jax.Array],
    ts: jax.Array,
    rtol: float = 1e-10,
    atol: float = 1e-10,
    max_steps: int = 1_000_000,
) -> tuple[jax.Array, jax.Array]:
    """Integrate `field` from `ts[0]` to `ts[-1]`, sampling the solution at `ts`.

    Returns the trajectory as a pair of arrays shaped `(len(ts), n)`. The whole
    thing is differentiable and `vmap`-able over `y0`.
    """
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(field),
        diffrax.Tsit5(),
        t0=ts[0],
        t1=ts[-1],
        dt0=None,
        y0=y0,
        saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
        max_steps=max_steps,
    )
    return solution.ys
