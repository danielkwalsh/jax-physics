"""Tests for the turntable's time-dependent drive: a constant spin, then an affine ramp plus a half-range sine series.

    ω(t) = Ω                                                            for t < t_control
    ω(t) = ω_start + (ω_end - ω_start) τ / L + Σ_k b_k sin(k π τ / L)   for t_control <= t <= t_control_end
    ω(t) = ω_end                                                        for t > t_control_end

with τ = t - t_control.

L = t_control_end - t_control is the control interval. Every sine vanishes at τ = 0 and τ = L, so the drive starts at
ω_start and reaches ω_end at t_control_end whatever the coefficients are, and holding ω_end afterwards is continuous.
There is no continuity at t_control: it jumps from Ω to ω_start.

Control is off (the constant spin) while `control_start_omega` and `control_final_omega` are both None.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_physics import sphere_on_turntable as tt

OMEGA = 9.6
T_CONTROL = 0.05
LENGTH = 0.3  # the control interval
END = T_CONTROL + LENGTH  # t_control_end
RUN = END + 0.2  # the simulations run past the end of control, where the spin is held
START = 10.0
FINAL = 6.0
COEFFS = np.array([0.5, -0.3, 0.2])
RADIUS = 0.02


def make_params(coefficients=COEFFS, omega=OMEGA, start=START, final=FINAL, **friction):
    return tt.TurntableParams(
        ball_radius=RADIUS, ball_mass=0.024, turntable_radius=0.32, turntable_thickness=0.01,
        turntable_angular_velocity=omega,
        t_control=T_CONTROL, t_control_end=END,
        control_start_omega=start, control_final_omega=final,
        control_coefficients=jnp.asarray(coefficients), **friction,
    )


def initial_state(position=(0.1, 0.0, 0.02), spin=(50.0, 0.0, 0.0)):
    return tt.TurntableState.from_components(position, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), spin, 0.0)


def reference_omega(t, coefficients=COEFFS, start=START):
    """Independent NumPy evaluation of the law above, written out from the definition."""
    tau = np.asarray(t) - T_CONTROL
    k = np.arange(1, len(coefficients) + 1)
    series = (coefficients * np.sin(np.pi * np.outer(tau, k) / LENGTH)).sum(axis=-1)
    controlled = start + (FINAL - start) * tau / LENGTH + series
    after_control = np.where(tau <= LENGTH, controlled, FINAL)
    return np.where(tau >= 0, after_control, OMEGA)


def test_omega_matches_the_definition():
    t = np.linspace(0.0, RUN, 501)
    params = make_params()
    got = np.array([float(tt.turntable_angular_velocity(ti, params)) for ti in t])
    np.testing.assert_allclose(got, reference_omega(t), atol=1e-12)


def test_omega_is_the_plain_constant_before_t_control():
    t = np.linspace(0.0, T_CONTROL - 1e-9, 20)
    params = make_params()
    assert all(float(tt.turntable_angular_velocity(ti, params)) == OMEGA for ti in t)


def test_omega_starts_at_the_start_spin_and_ends_at_the_final_spin_for_any_coefficients():
    for coefficients in (COEFFS, np.zeros(3), np.array([5.0, -7.0, 3.0])):
        params = make_params(coefficients)
        assert float(tt.turntable_angular_velocity(T_CONTROL, params)) == pytest.approx(START, abs=1e-12)
        assert float(tt.turntable_angular_velocity(END, params)) == pytest.approx(FINAL, abs=1e-12)


def test_omega_holds_the_final_spin_after_control_ends_and_is_continuous_there():
    params = make_params()
    after = np.linspace(END + 1e-9, RUN, 25)
    assert all(float(tt.turntable_angular_velocity(t, params)) == FINAL for t in after)
    just_before = float(tt.turntable_angular_velocity(END - 1e-9, params))
    assert abs(just_before - FINAL) < 1e-6, "the sines vanish at t_control_end, so the hold joins continuously"


def test_the_sine_series_does_not_act_after_control_ends():
    big = make_params(np.array([5.0, -7.0, 3.0]))
    assert float(tt.turntable_angular_velocity(RUN, big)) == FINAL


def test_omega_jumps_at_t_control_rather_than_being_continuous():
    params = make_params()
    before = float(tt.turntable_angular_velocity(T_CONTROL - 1e-9, params))
    after = float(tt.turntable_angular_velocity(T_CONTROL, params))
    assert before == OMEGA and after == pytest.approx(START)
    assert abs(after - before) > 0.1


def test_the_history_equals_the_pointwise_drive():
    times = np.linspace(0.0, RUN, 40)
    history = np.asarray(tt.turntable_angular_velocity_history(make_params(), times))
    np.testing.assert_allclose(history, reference_omega(times), atol=1e-12)


def test_a_half_specified_control_drive_is_refused_not_guessed():
    for start, final in ((START, None), (None, FINAL)):
        with pytest.raises(ValueError, match="together"):
            tt.turntable_angular_velocity(0.1, make_params(start=start, final=final))


def test_control_off_is_the_constant_drive():
    plain = tt.TurntableParams(RADIUS, 0.024, 0.32, 0.01, OMEGA)
    assert plain.control_start_omega is None and plain.control_final_omega is None
    times = np.linspace(0.0, 1.0, 11)
    np.testing.assert_array_equal(np.asarray(tt.turntable_angular_velocity_history(plain, times)), np.full(11, OMEGA))


def test_integrated_turntable_angle_matches_the_closed_form():
    """θ(t) = Ωt for t < t_c; then Ω t_c + ω_start τ + (ω_end - ω_start) τ²/(2L) + Σ b_k L/(kπ)(1 - cos(kπτ/L)) up to
    t_control_end, and θ(t_end) + ω_end (t - t_end) after it. The Euler sum may differ from the integral by at most
    dt * TV(ω); the jump at t_control counts toward TV."""
    dt = 0.001
    times = jnp.arange(0.0, RUN, dt)
    states = tt.run_sphere_simulation(initial_state(), make_params(), times)

    t = np.asarray(times[1:])  # scan returns N-1 rows; row i is the state at times[i + 1]
    tau = np.clip(t - T_CONTROL, 0.0, LENGTH)  # past t_control_end the integrand is constant
    k = np.arange(1, len(COEFFS) + 1)
    sines = (COEFFS * LENGTH / (k * np.pi) * (1 - np.cos(np.pi * np.outer(tau, k) / LENGTH))).sum(axis=-1)
    exact = np.where(
        t < T_CONTROL,
        OMEGA * t,
        OMEGA * T_CONTROL + START * tau + (FINAL - START) * tau**2 / (2 * LENGTH) + sines
        + FINAL * np.maximum(t - END, 0.0),
    )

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

    # Masking out every sample removes the tracking term, leaving only the contact-velocity mismatch at t_control_end.
    nothing = jnp.zeros_like(mask)
    states = tt.run_sphere_simulation(state0, dataclasses.replace(base, control_coefficients=coefficients), times)
    penalty = float(tt.contact_velocity_mismatch(states, times, base))
    assert float(loss(coefficients, nothing)) == pytest.approx(penalty, rel=1e-12)
    assert float(loss(coefficients, mask)) > penalty


def test_the_gradient_is_finite_when_the_contact_point_starts_exactly_at_rest():
    """Zero relative contact velocity is where a plain norm has a NaN gradient. Spin 50 about x for a ball 0.1 m out
    makes the ball's contact point move at 0.02 * 50 = 1 m/s, which a platter turning at 10 rad/s matches."""
    state0 = initial_state()
    params = make_params(start=10.0, final=10.0)
    table = tt.get_turntable_velocity_under_ball(state0, T_CONTROL, params)
    rest = table - tt.get_ball_contact_velocity(state0, params)
    assert np.allclose(np.asarray(rest), 0.0, atol=1e-12)

    times = jnp.arange(0.0, 0.2, 0.001)

    def final_x(coefficients):
        run = tt.run_sphere_simulation(state0, dataclasses.replace(params, control_coefficients=coefficients), times)
        return run.ball_position[-1, 0]

    assert np.all(np.isfinite(np.asarray(jax.grad(final_x)(jnp.asarray(COEFFS)))))


def test_control_loss_gradient_wrt_both_spins_matches_finite_differences():
    """The start and final spins are fit parameters: the loss must be correctly differentiated through each."""
    times = jnp.arange(0.0, 0.2, 0.001)
    state0 = initial_state()
    target = jnp.array([0.0, 0.0, 0.02])
    base = make_params(mu_static=0.3, mu_kinetic=0.3)
    mask = times[1:] >= T_CONTROL

    def loss(parameters):
        return tt.control_loss_with_explicit_control_params(state0, parameters, base, times, target, mask)

    parameters = (jnp.asarray(COEFFS), jnp.asarray(START), jnp.asarray(FINAL))
    grad_coefficients, grad_start, grad_final = jax.grad(loss)(parameters)
    eps = 1e-6
    for index, analytic in ((1, grad_start), (2, grad_final)):
        up = tuple(p + eps if i == index else p for i, p in enumerate(parameters))
        down = tuple(p - eps if i == index else p for i, p in enumerate(parameters))
        numeric = (loss(up) - loss(down)) / (2 * eps)
        assert abs(float(analytic)) > 0, "the loss must depend on each spin"
        np.testing.assert_allclose(float(analytic), float(numeric), rtol=1e-4, atol=1e-10)
    assert np.all(np.isfinite(np.asarray(grad_coefficients)))


def test_the_optimiser_moves_both_spins_and_the_coefficients():
    times = jnp.arange(0.0, 0.3, 0.005)
    coefficients, start, final, losses = tt.optimize_fourier_amplitudes(
        initial_state(), make_params(np.zeros(3)), times, jnp.array([0.05, 0.0, 0.02]), num_iterations=30
    )
    assert coefficients.shape == (3,) and start.shape == () and final.shape == () and losses.shape == (30,)
    assert float(start) != START and float(final) != FINAL and np.any(np.asarray(coefficients) != 0.0)
    assert np.all(np.isfinite(np.asarray(losses)))


def test_the_loss_scores_times_after_control_ends_and_depends_on_the_final_spin_there():
    """A loss over only the samples after t_control_end must still respond to omega_end, which is all that drives the
    platter there. (The optimiser's own mask starts at t_control with no upper bound, so those samples count.)"""
    times = jnp.arange(0.0, RUN, 0.001)
    state0 = initial_state()
    target = jnp.array([0.0, 0.0, 0.02])
    base = make_params(mu_static=0.3, mu_kinetic=0.3)
    after_only = times[1:] > END

    def loss(final):
        parameters = (jnp.asarray(COEFFS), jnp.asarray(START), final)
        return tt.control_loss_with_explicit_control_params(state0, parameters, base, times, target, after_only)

    assert float(loss(jnp.asarray(FINAL))) > 0.0
    assert float(loss(jnp.asarray(FINAL))) != float(loss(jnp.asarray(FINAL + 1.0)))
    assert abs(float(jax.grad(loss)(jnp.asarray(FINAL)))) > 0.0



def test_contact_velocity_mismatch_matches_an_independent_calculation_and_is_differentiable():
    """With nothing scored by the tracking term, the loss is exactly the contact-point mismatch at t_control_end:
    |Ω(t) ẑ × r - (v + ω × (-R ẑ))|², from the state at the sample nearest t_control_end."""
    times = jnp.arange(0.0, RUN, 0.005)
    state0 = initial_state()
    params = make_params(mu_static=0.3, mu_kinetic=0.3)
    nothing = jnp.zeros(times[1:].shape, dtype=bool)
    target = jnp.array([0.0, 0.0, 0.02])

    loss = float(tt.control_loss(state0, params, times, target, nothing))

    rows = tt.run_sphere_simulation(state0, params, times)
    row_times = np.asarray(times[1:])
    j = int(np.argmin(np.abs(row_times - END)))
    position = np.asarray(rows.ball_position[j])
    velocity = np.asarray(rows.ball_velocity[j])
    spin = np.asarray(rows.ball_angular_velocity[j])
    omega = float(reference_omega(np.array([row_times[j]]))[0])
    table = np.cross([0.0, 0.0, omega], position)
    ball = velocity + np.cross(spin, [0.0, 0.0, -RADIUS])
    expected = float(np.sum((table - ball) ** 2))
    assert expected > 0.0, "the test must exercise a non-zero mismatch"
    np.testing.assert_allclose(loss, expected, rtol=1e-9)

    def penalty(coefficients):
        p = dataclasses.replace(params, control_coefficients=coefficients)
        return tt.control_loss(state0, p, times, target, nothing)

    gradient = np.asarray(jax.grad(penalty)(jnp.asarray(COEFFS)))
    assert np.all(np.isfinite(gradient)) and np.abs(gradient).max() > 0.0
