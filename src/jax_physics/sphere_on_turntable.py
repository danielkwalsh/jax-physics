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

import jax
import jax.numpy as jnp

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
    mu_static: jax.Array = 0.05
    mu_kinetic: jax.Array = 0.3
    # Relative speed below which the static branch is used, and the exponent
    # shaping the ramp within it. Regularisation of an otherwise
    # discontinuous law, not measured properties of the surfaces.
    speed_thresh: jax.Array = 0.3
    nonlinear_power: jax.Array = 1.0

    @property
    def turntable_position(self) -> jax.Array:
        return jnp.array([0.0, 0.0, -self.turntable_thickness/2])

    @property
    def ball_inertia_tensor(self) -> jax.Array:
        return 2.0 / 5 * self.ball_mass * self.ball_radius **2 * jnp.eye(3)

    @classmethod
    def from_components(cls, ball_radius, ball_mass, turntable_radius, turntable_thickness,
                        turntable_angular_velocity, **friction):
        """Build from plain numbers. Friction constants keep their defaults
        unless named, so the viewer can stay unaware of them."""
        return cls(ball_radius, ball_mass, turntable_radius, turntable_thickness,
                   turntable_angular_velocity, **friction)


# ---------------------------------------------------------------------------
# Turntable drive
# ---------------------------------------------------------------------------

def turntable_angular_velocity(time, params):
    return params.turntable_angular_velocity # params.turntable_angular_velocity - 0.19 * jnp.exp(-time/16) * jnp.sin(2*jnp.pi/16.25*time)


# ---------------------------------------------------------------------------
# Contact kinematics
# ---------------------------------------------------------------------------

def get_ball_contact_radius_vector(state):
    return state.ball_position.at[3].set(0.0)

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
    relative_speed = jnp.linalg.norm(relative_velocity)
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


# ---------------------------------------------------------------------------
# Dynamics and integration
# ---------------------------------------------------------------------------

def state_derivative(state, time, params, inputs):
    ball_velocity = state.ball_velocity
    ball_angular_velocity = state.ball_angular_velocity # compute_ball_angular_velocity(state, params)
    ball_acceleration = get_friction_force_on_ball(state, time, params) / params.ball_mass
    ball_quaternion_dot = quat_dot_from_omega(state.ball_orientation, ball_angular_velocity)
    ball_angular_acceleration = jnp.linalg.solve(params.ball_inertia_tensor, get_friction_torque_on_ball(state, time, params))
    turntable_angular_velocityvar = turntable_angular_velocity(time, params) #params.turntable_angular_velocity

    return TurntableState(ball_position=ball_velocity, ball_velocity=ball_acceleration, ball_orientation=ball_quaternion_dot, ball_angular_velocity=ball_angular_acceleration, turntable_angle=turntable_angular_velocityvar)

def sphere_step(state, time, next_time, params, inputs):
    dt = next_time - time
    next_state = jax.tree.map(lambda s, ds: s + ds*dt, state, state_derivative(state, time, params, inputs))
    # next_state = lock_ball_trajectory(sample_ball_trajectory, next_state, params, time) # If we want to enforce a specific ball path.
    return next_state.normalized()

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
