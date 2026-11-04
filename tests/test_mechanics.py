import jax
import jax.numpy as jnp
import pytest

from jax_physics import (
    double_pendulum_lagrangian,
    hamiltonian_energy,
    hamiltonian_field,
    lagrangian_energy,
    lagrangian_field,
    pendulum_hamiltonian,
    pendulum_lagrangian,
    solve,
)
from jax_physics.systems import GRAVITY


def relative_drift(energy: jnp.ndarray) -> jnp.ndarray:
    """Largest departure from the initial energy, as a fraction of it."""
    return jnp.max(jnp.abs(energy - energy[0])) / jnp.abs(energy[0])


def test_x64_is_enabled():
    # Energy conservation below is tested to a tolerance float32 cannot reach.
    assert jnp.zeros(1).dtype == jnp.float64


def test_hamiltonian_pendulum_conserves_energy():
    hamiltonian = pendulum_hamiltonian()
    ts = jnp.linspace(0.0, 20.0, 400)
    trajectory = solve(hamiltonian_field(hamiltonian), (jnp.array([2.0]), jnp.array([0.0])), ts)

    energy = hamiltonian_energy(hamiltonian, trajectory)
    assert relative_drift(energy) < 1e-8


def test_lagrangian_double_pendulum_conserves_energy():
    lagrangian = double_pendulum_lagrangian()
    ts = jnp.linspace(0.0, 10.0, 200)
    y0 = (jnp.array([2.0, 1.0]), jnp.array([0.0, 0.0]))
    trajectory = solve(lagrangian_field(lagrangian), y0, ts)

    energy = lagrangian_energy(lagrangian, trajectory)
    # Looser than the single pendulum: chaotic trajectories accumulate error faster.
    assert relative_drift(energy) < 1e-6


def test_hamiltonian_and_lagrangian_agree():
    # With mass = length = 1 the conjugate momentum equals the angular velocity,
    # so both formulations describe the same initial condition.
    ts = jnp.linspace(0.0, 5.0, 100)
    q0, v0 = jnp.array([0.7]), jnp.array([0.3])

    from_hamiltonian = solve(hamiltonian_field(pendulum_hamiltonian()), (q0, v0), ts)
    from_lagrangian = solve(lagrangian_field(pendulum_lagrangian()), (q0, v0), ts)

    assert jnp.allclose(from_hamiltonian[0], from_lagrangian[0], atol=1e-8)


def test_small_oscillation_matches_analytic_period():
    length = 1.0
    period = 2 * jnp.pi * jnp.sqrt(length / GRAVITY)
    ts = jnp.array([0.0, period])
    amplitude = 1e-3

    angles, _ = solve(
        lagrangian_field(pendulum_lagrangian(length=length)),
        (jnp.array([amplitude]), jnp.array([0.0])),
        ts,
    )
    # After one linearised period the pendulum is back where it started.
    assert angles[-1, 0] == pytest.approx(amplitude, rel=1e-5)


def test_solve_is_vmappable_over_initial_conditions():
    field = lagrangian_field(pendulum_lagrangian())
    ts = jnp.linspace(0.0, 5.0, 50)
    angles0 = jnp.linspace(0.1, 1.5, 8)[:, None]
    speeds0 = jnp.zeros_like(angles0)

    batched = jax.vmap(lambda q0, v0: solve(field, (q0, v0), ts))(angles0, speeds0)
    assert batched[0].shape == (8, 50, 1)


def test_solve_is_differentiable():
    field = lagrangian_field(pendulum_lagrangian())
    ts = jnp.linspace(0.0, 2.0, 20)

    def final_angle(initial_angle):
        angles, _ = solve(field, (jnp.array([initial_angle]), jnp.array([0.0])), ts)
        return angles[-1, 0]

    sensitivity = jax.grad(final_angle)(0.5)
    assert jnp.isfinite(sensitivity) and sensitivity != 0.0
