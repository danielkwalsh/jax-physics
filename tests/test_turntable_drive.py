"""Tests for the turntable's time-dependent drive: a constant ω plus a half-range sine series.

    ω(t) = Ω + [t >= t_control] * sum_k b_k sin(k π τ / L),   τ = t - t_control

The series continues periodically (odd extension, period 2L) after t_control + L. Every term vanishes at τ = 0, so ω
is continuous at t_control; it also vanishes at τ = L.

Interface these tests assume, on `TurntableParams`, all keyword arguments to the constructor:
    t_control, control_length, control_coefficients  (the last a vector of shape (K,); zeros by default)
They skip themselves until `control_coefficients` exists.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_physics import sphere_on_turntable as tt

pytestmark = pytest.mark.skipif(
    "control_coefficients" not in getattr(tt.TurntableParams, "__dataclass_fields__", {}),
    reason="TurntableParams has no control_coefficients yet",
)

OMEGA = 9.6
T_CONTROL = 0.05
LENGTH = 0.3
COEFFS = np.array([0.5, -0.3, 0.2])


def make_params(coefficients=COEFFS, omega=OMEGA, **friction):
    return tt.TurntableParams(
        ball_radius=0.02, ball_mass=0.024, turntable_radius=0.32, turntable_thickness=0.01,
        turntable_angular_velocity=omega,
        t_control=T_CONTROL, control_length=LENGTH, control_coefficients=jnp.asarray(coefficients), **friction,
    )


def reference_omega(t, coefficients=COEFFS):
    """Independent NumPy evaluation of the law above, written out from the definition."""
    tau = np.asarray(t) - T_CONTROL
    k = np.arange(1, len(coefficients) + 1)
    series = (coefficients * np.sin(np.pi * np.outer(tau, k) / LENGTH)).sum(axis=-1)
    return OMEGA + np.where(tau >= 0, series, 0.0)


def initial_state(position=(0.1, 0.0, 0.02), spin=(0.0, 0.0, 0.0)):
    return tt.TurntableState.from_components(position, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), spin, 0.0)


def test_omega_matches_the_definition():
    t = np.linspace(0.0, 1.0, 501)  # past t_control + L, so the periodic continuation is exercised
    got = np.array([float(tt.turntable_angular_velocity(ti, make_params())) for ti in t])
    np.testing.assert_allclose(got, reference_omega(t), atol=1e-12)


def test_omega_is_constant_before_t_control():
    t = np.linspace(0.0, T_CONTROL - 1e-9, 20)
    got = np.array([float(tt.turntable_angular_velocity(ti, make_params())) for ti in t])
    assert np.all(got == OMEGA)


def test_omega_is_continuous_at_the_start_and_end_of_the_window():
    params = make_params()
    for edge in (T_CONTROL, T_CONTROL + LENGTH):
        assert abs(float(tt.turntable_angular_velocity(edge, params)) - OMEGA) < 1e-12
    # Continuous, but with a kink: the slope just after t_control is sum_k b_k k π / L, not zero.
    eps = 1e-6
    slope = (float(tt.turntable_angular_velocity(T_CONTROL + eps, params)) - OMEGA) / eps
    expected = float((COEFFS * np.arange(1, 4) * np.pi / LENGTH).sum())
    assert slope == pytest.approx(expected, rel=1e-4)


def test_omega_continues_with_period_two_L():
    params = make_params()
    t = np.linspace(T_CONTROL, T_CONTROL + 0.5 * LENGTH, 11)
    a = np.array([float(tt.turntable_angular_velocity(ti, params)) for ti in t])
    b = np.array([float(tt.turntable_angular_velocity(ti + 2 * LENGTH, params)) for ti in t])
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_zero_coefficients_reproduce_the_constant_drive():
    times = jnp.arange(0.0, 0.5, 0.001)
    state0 = initial_state()
    with_zeros = tt.run_sphere_simulation(state0, make_params(np.zeros(3)), times)
    plain = tt.run_sphere_simulation(
        state0, tt.TurntableParams(0.02, 0.024, 0.32, 0.01, OMEGA), times
    )
    for name in ("ball_position", "ball_velocity", "ball_orientation", "ball_angular_velocity", "turntable_angle"):
        assert np.array_equal(getattr(with_zeros, name), getattr(plain, name)), name


def test_integrated_turntable_angle_matches_the_closed_form():
    """θ(t) = Ωt + Σ b_k L/(kπ) (1 - cos(kπτ/L)) for τ >= 0; the Euler sum may differ by at most dt * TV(ω)."""
    dt = 0.001
    times = jnp.arange(0.0, 1.0, dt)  # runs past t_control + L, so the periodic part is covered
    states = tt.run_sphere_simulation(initial_state(), make_params(), times)

    t = np.asarray(times[1:])  # scan returns N-1 rows; row i is the state at times[i + 1]
    tau = np.maximum(t - T_CONTROL, 0.0)
    k = np.arange(1, len(COEFFS) + 1)
    perturbation = (COEFFS * LENGTH / (k * np.pi) * (1 - np.cos(np.pi * np.outer(tau, k) / LENGTH))).sum(axis=-1)
    exact = OMEGA * t + perturbation

    omega_samples = reference_omega(np.asarray(times))
    total_variation = np.abs(np.diff(omega_samples)).sum()
    error = np.abs(np.asarray(states.turntable_angle) - exact).max()
    # Left Riemann sum: |∫f - dt Σ f(t_i)| <= dt * TV(f). A bug in the drive or the angle would exceed this by far.
    assert error <= dt * total_variation, (error, dt * total_variation)


def test_gradient_wrt_coefficients_matches_finite_differences():
    """Differentiate the final ball position through the scan. Friction here is continuous (mu_static == mu_kinetic)
    and the run is short enough to stay on the kinetic branch, so finite differences are trustworthy."""
    times = jnp.arange(0.0, 0.2, 0.001)
    state0 = initial_state()

    def loss(coefficients):
        params = make_params(coefficients, mu_static=0.3, mu_kinetic=0.3)  # built inside, from traced values
        final = jax.tree.map(lambda x: x[-1], tt.run_sphere_simulation(state0, params, times))
        return final.ball_position[0] + 2.0 * final.ball_position[1]

    coefficients = jnp.asarray(COEFFS)
    analytic = np.asarray(jax.grad(loss)(coefficients))
    eps = 1e-6
    numeric = np.array([
        (float(loss(coefficients.at[i].add(eps))) - float(loss(coefficients.at[i].add(-eps)))) / (2 * eps)
        for i in range(len(COEFFS))
    ])
    assert np.all(np.isfinite(analytic))
    assert np.abs(analytic).max() > 0, "the loss must actually depend on the coefficients"
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-10)


def test_control_loss_gradient_matches_finite_differences_and_the_mask_selects_samples():
    """The loss the optimiser descends: a scalar, correctly differentiated, and blind to masked-out samples."""
    times = jnp.arange(0.0, 0.2, 0.001)
    state0 = initial_state()
    target = jnp.array([0.0, 0.0, 0.02])
    base = make_params(mu_static=0.3, mu_kinetic=0.3)  # continuous friction, so finite differences are trustworthy
    mask = times[1:] >= T_CONTROL  # one entry per simulated step, not per time sample

    def loss(coefficients, sample_mask=mask):
        return tt.control_loss_with_explicit_fourier_params(state0, coefficients, base, times, target, sample_mask)

    coefficients = jnp.asarray(COEFFS)
    assert loss(coefficients).shape == ()
    analytic = np.asarray(jax.grad(loss)(coefficients))
    eps = 1e-6
    numeric = np.array([
        (float(loss(coefficients.at[i].add(eps))) - float(loss(coefficients.at[i].add(-eps)))) / (2 * eps)
        for i in range(len(COEFFS))
    ])
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-10)
    assert np.abs(analytic).max() > 0

    nothing = jnp.zeros_like(mask)
    assert float(loss(coefficients, nothing)) == 0.0
    assert np.all(np.asarray(jax.grad(lambda c: loss(c, nothing))(coefficients)) == 0.0)
