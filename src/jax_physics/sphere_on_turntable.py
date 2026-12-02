"""A rigid sphere rolling and slipping on a rotating turntable.

The viewer loads this file and calls `run_sphere_simulation`.

State lives in `TurntableState`, a frozen dataclass registered as a pytree so
`jax.tree.map` and `lax.scan` treat its fields as leaves. Fixed properties of
the apparatus live in `TurntableParams`, which is deliberately NOT registered:
its values are constants of a run, not things being integrated.

EVERY quantity here is expressed in the lab frame — the fixed frame the viewer
renders in, which its own code calls the "world" frame. They are the same frame
under two names. The orientation quaternion is the one entry that has to
mention both, because an orientation is a map rather than a vector: it carries
body coordinates into lab ones.

Conventions the viewer assumes (docs/simulation_viewer_contract.md §7):
  - lab frame right-handed, +x right, +y into the screen, +z up
  - quaternions are [w, x, y, z] and unit norm
  - angular velocity is expressed in the lab frame

One thing worth knowing: for a uniform sphere the inertia tensor is isotropic,
so under no torque ω is constant in BOTH frames. Euler's equations lose their
ω × Iω coupling, making ω_body constant, and d(R ω_body)/dt = R (ω_body ×
ω_body) = 0 carries that straight over to the lab frame.

Precision: importing `jax_physics.quaternions` below initialises the package,
which enables x64. That happens whether this file is run as a script or loaded
by the viewer, so both routes agree on float64.
"""

import dataclasses
from dataclasses import dataclass
import functools
import jax
import jax.numpy as jnp
import optax

from jax_physics.quaternions import normalize, quat_dot_from_omega

# ---------------------------------------------------------------------------
# State and parameters
# ---------------------------------------------------------------------------

@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TurntableState:
    ball_position: jax.Array
    ball_velocity: jax.Array
    ball_orientation: jax.Array
    ball_angular_velocity: jax.Array

    turntable_angle: jax.Array # scalar for now, rotation along +z

    @classmethod
    def from_components(cls, ball_position, ball_velocity, ball_orientation, ball_angular_velocity, turntable_angle):
        return cls(ball_position=jnp.array(ball_position), ball_velocity=jnp.array(ball_velocity), ball_orientation=jnp.array(ball_orientation), ball_angular_velocity=jnp.array(ball_angular_velocity), turntable_angle=jnp.array(turntable_angle))

    def normalized(self):
        return dataclasses.replace(self, ball_orientation=normalize(self.ball_orientation))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TurntableParams:
    ball_radius: jax.Array
    ball_mass: jax.Array

    turntable_radius: jax.Array
    turntable_thickness: jax.Array
    turntable_angular_velocity: jax.Array # along +z

    # Friction law and ambient constants. Here rather than hardcoded in the
    # force functions so they can be fitted or optimised over later: a value
    # buried in a function body is invisible to jax.grad as a parameter.
    gravity: jax.Array = 9.81
    mu_static: jax.Array = 0.2
    mu_kinetic: jax.Array = 0.1
    # Relative speed below which the static branch is used, and the exponent
    # shaping the ramp within it. Regularisation of an otherwise
    # discontinuous law, not measured properties of the surfaces.
    speed_thresh: jax.Array = 0.1
    nonlinear_power: jax.Array = 1.0

    # The control drive, active from t_control to t_control_end; after that the spin stays at control_final_omega.
    # Giving `control_start_omega` and `control_final_omega` switches it on; both None leaves the turntable at the
    # constant `turntable_angular_velocity`. The interval length t_control_end - t_control is the period of the
    # sine basis. None of these is optimised over.
    t_control: jax.Array = 0.0
    t_control_end: jax.Array = 1.0
    control_start_omega: jax.Array | None = None
    control_final_omega: jax.Array | None = None
    # An array default must come from a factory: dataclasses reject unhashable defaults.
    control_coefficients: jax.Array = dataclasses.field(default_factory=lambda: jnp.array([0.0]))

    @property
    def turntable_position(self) -> jax.Array:
        return jnp.array([0.0, 0.0, -self.turntable_thickness/2])

    @property
    def ball_inertia_tensor(self) -> jax.Array:
        return 2.0 / 5 * self.ball_mass * self.ball_radius **2 * jnp.eye(3)

    @property
    def ball_inverse_inertia_tensor(self) -> jax.Array:
        # Note: this assumes the tensor is diagonal.
        diagonal_entries = jnp.diag(self.ball_inertia_tensor)
        return jnp.diag(1 / diagonal_entries)


# ---------------------------------------------------------------------------
# Turntable drive
# ---------------------------------------------------------------------------

def fourier_helper(x, coefficients, domain_length):
    """This returns the half-range sine Fourier series on [0, domain_length]
    """
    coefficients = jnp.asarray(coefficients)  # the viewer hands over a plain list
    num_coeffs = coefficients.shape[0]
    sine_basis_template = lambda n: jnp.sin(n*jnp.pi*x / domain_length)
    n_vals = jnp.arange(1, num_coeffs + 1)
    sine_basis = sine_basis_template(n_vals)
    return jnp.sum(coefficients * sine_basis)

def turntable_angular_velocity(time, params):
    """Constant spin before t_control, a controlled interval, then the final spin held constant.

    On t_control <= time <= t_control_end, with tau = time - t_control and L = t_control_end - t_control:
        omega = start + (final - start) * tau / L + sum_k b_k sin(k pi tau / L)
    Every sine vanishes at tau = 0 and tau = L, so the drive equals `start` at t_control and `final` at
    t_control_end whatever the coefficients are, and holding `final` afterwards is continuous. At t_control it jumps
    from the constant spin to `start`; there is no continuity requirement there.
    """
    if params.control_start_omega is None and params.control_final_omega is None:
        return params.turntable_angular_velocity + 0.0 * time
    if params.control_start_omega is None or params.control_final_omega is None:
        raise ValueError("control_start_omega and control_final_omega must be given together")
    tau = time - params.t_control
    start, final = params.control_start_omega, params.control_final_omega
    length = params.t_control_end - params.t_control
    affine = start + (final - start) * tau / length
    controlled = affine + fourier_helper(tau, params.control_coefficients, length)
    after_control = jnp.where(time <= params.t_control_end, controlled, final)
    return jnp.where(time < params.t_control, params.turntable_angular_velocity, after_control)


def turntable_angular_velocity_history(params, times):
    """The drive evaluated at every time in `times`, as one vmapped call: shape (N,).

    The viewer plots this so you can see the spin the simulation actually used. It calls the same
    `turntable_angular_velocity` the integrator does, so the plot cannot drift from the dynamics.
    """
    return jax.vmap(lambda t: turntable_angular_velocity(t, params))(jnp.asarray(times))


# ---------------------------------------------------------------------------
# Contact kinematics
# ---------------------------------------------------------------------------

def get_ball_contact_radius_vector(state):
    return state.ball_position.at[2].set(0.0)

def get_velocity_from_radius_and_omega(radius, omega):
    return jnp.cross(omega, radius)

def get_turntable_velocity_under_ball(state, time, params):
    ball_contact_radius_vector = get_ball_contact_radius_vector(state)
    turntable_omega_vec = jnp.array([0.0, 0.0, turntable_angular_velocity(time, params)])
    return get_velocity_from_radius_and_omega(ball_contact_radius_vector, turntable_omega_vec)

def get_ball_contact_velocity(state, params):
    rvec = jnp.array([0, 0, -params.ball_radius])
    return state.ball_velocity + get_velocity_from_radius_and_omega(rvec, state.ball_angular_velocity)

# ---------------------------------------------------------------------------
# Friction
# ---------------------------------------------------------------------------

def friction(normal_force, relative_velocity, params):
    # jnp.linalg.norm has a NaN gradient at exactly zero, and a ball whose contact point matches the platter's
    # (e.g. a start spin that happens to be the no-slip one) sits at exactly zero relative velocity. The inner
    # where keeps sqrt away from 0, so the gradient there is 0 rather than NaN.
    # The forward value is the ordinary norm. The true gradient of the static branch is not 0 at rest; 0 is a
    # finite stand-in so the optimiser can start from a state at rest.
    speed_squared = jnp.sum(relative_velocity**2)
    relative_speed = jnp.where(speed_squared > 0, jnp.sqrt(jnp.where(speed_squared > 0, speed_squared, 1.0)), 0.0)
    relative_velocity_hat = jax.lax.cond(
        relative_speed == 0, lambda: jnp.array([0.0,0.0,0.0]), lambda: relative_velocity / relative_speed
    )
    ramp = (relative_speed / params.speed_thresh)**params.nonlinear_power
    force = normal_force * jax.lax.cond(
        relative_speed <= params.speed_thresh,
        lambda: params.mu_static * relative_velocity_hat * ramp,
        lambda: params.mu_kinetic * relative_velocity / relative_speed,
    )
    return force

def get_friction_force_on_ball(state, time, params):
    # Assume that ball is not accelerating along z for normal force:
    normal_force = params.ball_mass * params.gravity
    ball_contact_velocity = get_ball_contact_velocity(state, params)
    turntable_contact_velocity = get_turntable_velocity_under_ball(state, time, params)
    outside_table_contact_velocity = jnp.array([0.0, 0.0, 0.0])
    base_contact_velocity = jax.lax.cond(jnp.linalg.norm(get_ball_contact_radius_vector(state)) <= params.turntable_radius, lambda: turntable_contact_velocity, lambda: outside_table_contact_velocity)
    relative_velocity = base_contact_velocity - ball_contact_velocity
    return friction(normal_force, relative_velocity, params)

def compute_torque_from_radius_and_force(radius, force):
    return jnp.cross(radius, force)

def get_friction_torque_on_ball(state, time, params):
    rvec = jnp.array([0, 0, -params.ball_radius])
    force = get_friction_force_on_ball(state, time, params)
    return compute_torque_from_radius_and_force(rvec, force)

def get_air_viscosity_torque_on_ball(state, time, params):
    drag_coeff = 0*0.0000001
    ball_omega = state.ball_angular_velocity
    drag_torque = - drag_coeff * ball_omega
    return drag_torque

# ---------------------------------------------------------------------------
# Dynamics and integration
# ---------------------------------------------------------------------------

def state_derivative(state, time, params, inputs):
    ball_velocity = state.ball_velocity
    ball_angular_velocity = state.ball_angular_velocity # compute_ball_angular_velocity(state, params)
    ball_acceleration = get_friction_force_on_ball(state, time, params) / params.ball_mass
    ball_quaternion_dot = quat_dot_from_omega(state.ball_orientation, ball_angular_velocity)
    total_torque_on_ball = get_friction_torque_on_ball(state, time, params) + get_air_viscosity_torque_on_ball(state, time, params)
    ball_angular_acceleration = params.ball_inverse_inertia_tensor @ total_torque_on_ball
    turntable_angular_velocityvar = turntable_angular_velocity(time, params) #params.turntable_angular_velocity

    return TurntableState(ball_position=ball_velocity, ball_velocity=ball_acceleration, ball_orientation=ball_quaternion_dot, ball_angular_velocity=ball_angular_acceleration, turntable_angle=turntable_angular_velocityvar)

def sphere_step(state, time, next_time, params, inputs):
    dt = next_time - time
    next_state = jax.tree.map(lambda s, ds: s + ds*dt, state, state_derivative(state, time, params, inputs))
    # next_state = lock_ball_trajectory(sample_ball_trajectory, next_state, params, time) # If we want to enforce a specific ball path.
    return next_state.normalized()

@jax.jit
def run_sphere_simulation(initial_state, params, times):
    """Integrate the sphere from initial_state over times.

    Args:
        initial_state: a TurntableState holding the initial condition.
        params: a TurntableParams holding the fixed properties of the apparatus.
        times: (N,) array of sample times in seconds, strictly increasing.

    Returns:
        A TurntableState whose fields each carry a leading time axis:
        ball_position (N,3), ball_velocity (N,3), ball_orientation (N,4),
        ball_angular_velocity (N,3), turntable_angle (N,).

        If you drive this with jax.lax.scan the way harmonic_oscillator.py
        does, you will
        get N-1 rows and the initial state will be missing. That is fine — the
        adapter checks for both lengths and pairs the timestamps correctly
        either way.
    """
    def scan_f(s, x):
        state =  sphere_step(s, x[0], x[1], params, None)
        return state, state
    time_pairs = (times[0:-1], times[1:])
    _, new_states = jax.lax.scan(scan_f, initial_state, time_pairs)

    return new_states


# ---------------------------------------------------------------------------
# Experiments, not on the live path
# ---------------------------------------------------------------------------
# Kept for reference. `sphere_step` has a commented-out call to
# lock_ball_trajectory, and `state_derivative` to compute_ball_angular_velocity.

def sample_ball_trajectory(time, z):
    """A prescribed path, for checking the renderer against known motion."""
    omega = 1.0
    return jnp.array([jnp.sin(omega * time), 0.0 , z])

def lock_ball_trajectory(trajectory, old_state, params, time):
    """Override the dynamics with a prescribed path and its exact derivative."""
    z = params.ball_radius
    return dataclasses.replace(
        old_state,
        ball_position=trajectory(time, z),
        ball_velocity=jax.jacfwd(lambda t: trajectory(t, z))(time),
    )

def compute_ball_angular_velocity(state, time, params): # Used for non-slip scenario
    # v = omega x r
    # r x v = r x (omega x r) = omega (r^2) - r*(0)
    # omega = r x v / r^2
    r_vec = jnp.array([0, 0, -params.ball_radius])
    r = params.ball_radius
    v_vec = get_turntable_velocity_under_ball(state, time, params) - state.ball_velocity # Relative velocity
    return jnp.cross(r_vec, v_vec) / r**2


# ---------------------------------------------------------------------------
# Optimal Control
# ---------------------------------------------------------------------------

def theta_position(state):
    x, y = state.ball_position[..., 0], state.ball_position[..., 1]
    return jnp.arctan2(x, -y) - jnp.pi/2

def contact_velocity_mismatch(state_trajectory, times, params):
    """Squared difference between the ball's and the turntable's velocity at the contact point, at t_control_end.

    The trajectory has one row per step, for times[1:], so the row is the sample nearest t_control_end (the last row
    if t_control_end lies beyond the run). The turntable velocity is the rigid rotation extended to the ball's
    position, even if the ball has left the platter; the friction law instead switches it to zero there.
    """
    row_times = times[1:]
    end_row = jnp.argmin(jnp.abs(row_times - params.t_control_end))  # an integer index: no gradient through it
    end_state = jax.tree.map(lambda leaf: leaf[end_row], state_trajectory)
    relative_velocity = (
        get_turntable_velocity_under_ball(end_state, row_times[end_row], params)
        - get_ball_contact_velocity(end_state, params)
    )
    return jnp.sum(relative_velocity**2)

def control_loss(initial_state, params, times, controlled_position, scorable_time_mask):
    state_trajectory = run_sphere_simulation(initial_state, params, times)
    ball_position_trajectory = state_trajectory.ball_position
    ball_velocity_trajectory = state_trajectory.ball_velocity
    velocity_weight = 0.0
    num_samples = scorable_time_mask.shape[0]
    additional_weights = ((jnp.arange(1, num_samples + 1) / num_samples)**1.0)[:, None] # linear ramp, 1/N ... 1
    ball_theta_trajectory = theta_position(state_trajectory)
    # The target is a straight line from the initial position at time 0 to controlled_position at t_control_end, and
    # stays there afterwards. One row per simulated step (times[1:]), like the trajectory. The start comes from the
    # initial state, a constant with respect to the controls, not from the trajectory, which would let the optimiser
    # move the target.
    fraction = jnp.clip(times[1:] / params.t_control_end, 0.0, 1.0)[:, None]
    target_path = initial_state.ball_position + fraction * (controlled_position - initial_state.ball_position)
    tracking_loss = jnp.sum(scorable_time_mask[:, None] * additional_weights * (((ball_position_trajectory - target_path))**2 + velocity_weight*(ball_velocity_trajectory)**2))
    return tracking_loss
    #return jnp.sum(scorable_time_mask * additional_weights * (((ball_theta_trajectory - 0.0))**2))

def control_loss_with_explicit_fourier_params(initial_state, control_coefficients, params, times, controlled_position, scorable_time_mask):
    params = dataclasses.replace(params, control_coefficients=control_coefficients)
    return control_loss(initial_state, params, times, controlled_position, scorable_time_mask)

def control_loss_with_explicit_control_params(initial_state, control_parameters, params, times, controlled_position, scorable_time_mask):
    """The loss as a function of everything the optimiser fits: control_parameters = (coefficients, start, final)."""
    control_coefficients, control_start_omega, control_final_omega = control_parameters
    params = dataclasses.replace(
        params, control_coefficients=control_coefficients, control_start_omega=control_start_omega,
        control_final_omega=control_final_omega,
    )
    return control_loss(initial_state, params, times, controlled_position, scorable_time_mask)

@functools.partial(jax.jit, static_argnames="num_iterations")
def optimize_fourier_amplitudes(initial_state, params, times, controlled_position, num_iterations=100):
    """Tweaks the sine coefficients and the start and final spins to move the ball to controlled_position, with Adam.

    Starts from `params.control_coefficients`, `params.control_start_omega` and `params.control_final_omega` (the
    spins must be set: there is no control drive to fit otherwise). Returns
    (coefficients, start_omega, final_omega, losses), where losses[i] is the loss at the parameters that iteration i
    started from, so losses[0] is the loss before any update.

    Adam moves every parameter by roughly the learning rate per step, so the two spins and the coefficients share one
    step size here even though their effects on the ball differ a lot.
    """
    learning_rate = 0.001 # optax.cosine_decay_schedule(init_value=0.0005, decay_steps=num_iterations, alpha=0.0002)
    optimizer = optax.adam(learning_rate=learning_rate)
    # the viewer hands over plain lists and floats; a pytree of arrays is what Adam updates
    initial_parameters = (
        jnp.asarray(params.control_coefficients),
        jnp.asarray(params.control_start_omega, dtype=float),
        jnp.asarray(params.control_final_omega, dtype=float),
    )
    controlled_position = jnp.asarray(controlled_position)
    init_opt_state = optimizer.init(initial_parameters)
    # run_sphere_simulation returns one state per step, i.e. for times[1:], so the mask must match that length.
    # Everything after t_control scores, including the times after t_control_end, where the spin is held at final.
    scorable_time_mask = jnp.greater_equal(times[1:], params.t_control)
    def optimization_step(carry, _):
        control_parameters, opt_state = carry
        value, grad = jax.value_and_grad(lambda cp: control_loss_with_explicit_control_params(initial_state, cp, params, times, controlled_position, scorable_time_mask))(control_parameters)
        updates, new_opt_state = optimizer.update(grad, opt_state, control_parameters)
        new_control_parameters = optax.apply_updates(control_parameters, updates)
        return (new_control_parameters, new_opt_state), value
    final_carry, losses = jax.lax.scan(optimization_step, (initial_parameters, init_opt_state), length=num_iterations)
    result_coefficients, result_start_omega, result_final_omega = final_carry[0]
    return result_coefficients, result_start_omega, result_final_omega, losses
