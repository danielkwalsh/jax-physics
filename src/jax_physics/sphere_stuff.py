from dataclasses import dataclass
import dataclasses
import jax
import jax.numpy as jnp
# Rigid sphere: translation plus rotation.
# YOUR FILE. The viewer loads it by path and calls run_sphere_simulation below.

# State is a dict pytree, the same shape of thing as jax_stuff.py:
#
#   {"x":     (3,),   position, metres
#    "v":     (3,),   velocity, metres/second
#    "q":     (4,),   orientation, unit quaternion [w, x, y, z], body -> lab
#    "omega": (3,)}   angular velocity, radians/second, in the LAB frame
#
# ("omega" rather than "w" so it can't be confused with q's scalar component.)
#
# EVERY quantity here is expressed in the lab frame — the fixed frame the
# viewer renders in, which its own code calls the "world" frame. They are the
# same frame under two names. q is the one entry that has to mention both,
# because an orientation is a map rather than a vector: it carries body
# coordinates into lab ones.
#
# Conventions the viewer assumes (docs/simulation_viewer_contract.md §7):
#   - lab frame right-handed, +x right, +y up, +z toward the viewer
#   - quaternions are [w, x, y, z] and unit norm
#   - angular velocity is expressed in the lab frame
#
# Two things worth knowing:
#   - Lab-frame kinematics put the pure quaternion on the LEFT:
#     q̇ = ½ [0, ω_lab] ⊗ q. The body-frame form is q ⊗ [0, ω_body], on the
#     right. The two agree only when q is the identity, so the side is not a
#     stylistic choice. Either way, integrating does not preserve |q| = 1, so
#     you have to renormalise; the adapter rejects trajectories whose norm
#     drifts past 1e-3 rather than quietly fixing them.
#   - For a uniform sphere the inertia tensor is isotropic, so under no torque
#     ω is constant in BOTH frames. Euler's equations lose their ω × Iω
#     coupling, making ω_body constant, and d(R ω_body)/dt = R (ω_body × ω_body)
#     = 0 carries that straight over to the lab frame.

# Create the state class for the simulation:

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
        ball_orientation_normalized = self.ball_orientation / jnp.linalg.norm(self.ball_orientation)
        return dataclasses.replace(self, ball_orientation=ball_orientation_normalized)


def test_ball_trajectory(time, z):
    omega = 1.0
    return jnp.array([jnp.sin(omega * time), 0.0 , z])

def lock_ball_trajectory(test_ball_trajectory, old_state, params, time):
    z = params.ball_radius
    return dataclasses.replace(old_state, ball_position=test_ball_trajectory(time, z), ball_velocity=jax.jacfwd(lambda t: test_ball_trajectory(t, z))(time))

@dataclass(frozen=True)
class TurntableParams:
    ball_radius: jax.Array
    ball_mass: jax.Array

    turntable_radius: jax.Array
    turntable_thickness: jax.Array
    turntable_angular_velocity: jax.Array # along +z

    @property
    def turntable_position(self) -> jax.Array:
        return jnp.array([0.0, 0.0, -self.turntable_thickness/2])

    @property
    def ball_inertia_tensor(self) -> jax.Array:
        return 2.0 / 5 * self.ball_mass * self.ball_radius **2 * jnp.eye(3)

    @classmethod
    def from_components(cls, ball_radius, ball_mass, turntable_radius, turntable_thickness, turntable_angular_velocity):
        return cls(ball_radius, ball_mass, turntable_radius, turntable_thickness, turntable_angular_velocity)

def q_mult(a, b):
    a0, av = a[0], a[1:]
    b0, bv = b[0], b[1:]

    out0 = a0*b0 -  jnp.dot(av, bv)
    outv = a0*bv + b0*av + jnp.cross(av, bv)
    return jnp.array([out0, outv[0], outv[1], outv[2]])

def quat_dot_from_omega(quat, omega):
    return 0.5*q_mult(jnp.concatenate([jnp.zeros((1,)), omega], axis=0), quat)


def get_ball_contact_radius_vector(state):
    return state.ball_position.at[3].set(0.0)

def get_velocity_from_radius_and_omega(radius, omega):
    return jnp.cross(omega, radius)

def get_turntable_velocity_under_ball(state, params):
    ball_contact_radius_vector = get_ball_contact_radius_vector(state)
    turntable_omega_vec = jnp.array([0.0, 0.0, params.turntable_angular_velocity])
    return get_velocity_from_radius_and_omega(ball_contact_radius_vector, turntable_omega_vec)

def get_ball_contact_velocity(state, params):
    rvec = jnp.array([0, 0, -params.ball_radius])
    return state.ball_velocity + get_velocity_from_radius_and_omega(rvec, state.ball_angular_velocity)

def friction(normal_force, relative_velocity):
    force = normal_force * relative_velocity * 0.1
    return force

def get_friction_force_on_ball(state, params):
    # Assume that ball is not accelerating along z for normal force:
    normal_force = params.ball_mass * 9.81 * jax.lax.cond(jnp.linalg.norm(get_ball_contact_radius_vector(state)) <= params.turntable_radius, lambda: 1.0, lambda: 0.0)
    ball_contact_velocity = get_ball_contact_velocity(state, params)
    turntable_contact_velocity = get_turntable_velocity_under_ball(state, params)
    relative_velocity = turntable_contact_velocity - ball_contact_velocity
    return friction(normal_force, relative_velocity)

def compute_torque_from_radius_and_force(radius, force):
    return jnp.cross(radius, force)

def get_friction_torque_on_ball(state, params):
    rvec = jnp.array([0, 0, -params.ball_radius])
    force = get_friction_force_on_ball(state, params)
    return compute_torque_from_radius_and_force(rvec, force)


def compute_ball_angular_velocity(state, params): # Used for non-slip scenario
    # v = omega x r
    # r x v = r x (omega x r) = omega (r^2) - r*(0)
    # omega = r x v / r^2
    r_vec = jnp.array([0, 0, -params.ball_radius])
    r = params.ball_radius
    v_vec = get_turntable_velocity_under_ball(state, params) - state.ball_velocity # Relative velocity
    return jnp.cross(r_vec, v_vec) / r**2

def state_derivative(state, time, params, inputs):
    ball_velocity = state.ball_velocity
    ball_angular_velocity = state.ball_angular_velocity # compute_ball_angular_velocity(state, params)
    ball_acceleration = get_friction_force_on_ball(state, params) / params.ball_mass
    ball_quaternion_dot = quat_dot_from_omega(state.ball_orientation, ball_angular_velocity)
    ball_angular_acceleration = jnp.linalg.solve(params.ball_inertia_tensor, get_friction_torque_on_ball(state, params))
    turntable_angular_velocity = params.turntable_angular_velocity

    return TurntableState(ball_position=ball_velocity, ball_velocity=ball_acceleration, ball_orientation=ball_quaternion_dot, ball_angular_velocity=ball_angular_acceleration, turntable_angle=turntable_angular_velocity)

def sphere_step(state, time, next_time, params, inputs):
    dt = next_time - time
    next_state = jax.tree.map(lambda s, ds: s + ds*dt, state, state_derivative(state, time, params, inputs))
    # next_state = lock_ball_trajectory(test_ball_trajectory, next_state, params, time) # If we want to enforce a specific ball path.
    return next_state.normalized()

def run_sphere_simulation(initial_state, params, times):
    """Integrate the sphere from initial_state over times.

    Args:
        initial_state: dict with keys "x", "v", "q", "omega" as described above.
        times: (N,) array of sample times in seconds, strictly increasing.

    Returns:
        A dict with the same four keys, each array carrying a leading time
        axis: x (N,3), v (N,3), q (N,4), omega (N,3).

        If you drive this with jax.lax.scan the way jax_stuff.py does, you will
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
