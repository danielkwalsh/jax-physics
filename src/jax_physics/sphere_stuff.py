import jax
import jax.numpy as jnp
# Rigid sphere: translation plus rotation.
# YOUR FILE. The viewer loads it by path and calls run_sphere_simulation below.
# Nothing is implemented here on purpose — no dynamics, no placeholder motion.

# State is a dict pytree, the same shape of thing as jax_stuff.py:
#
#   {"x":     (3,),   position, metres
#    "v":     (3,),   velocity, metres/second
#    "q":     (4,),   orientation, unit quaternion [w, x, y, z], body -> world
#    "omega": (3,)}   angular velocity, radians/second, in the BODY frame
#
# ("omega" rather than "w" so it can't be confused with q's scalar component.)
#
# Conventions the viewer assumes (docs/simulation_viewer_contract.md §7):
#   - world frame right-handed, +x right, +y up, +z toward the viewer
#   - quaternions are [w, x, y, z] and unit norm
#   - angular velocity is expressed in the body frame
#
# Two things worth knowing before you start:
#   - Quaternion kinematics are q̇ = ½ q ⊗ [0, ω_body]. Integrating that does
#     not preserve |q| = 1, so you will need to renormalise. The adapter
#     rejects trajectories whose norm drifts past 1e-3 rather than quietly
#     fixing them.
#   - For a uniform sphere the inertia tensor is isotropic, so the Euler
#     equations lose their coupling term and ω_body stays constant under no
#     torque. That makes this a good first rigid body.


def run_sphere_simulation(initial_state, times):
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

    # Let's create a simple test state evolution just for fun.
    x = initial_state['x']
    v = initial_state['v']
    q = initial_state['q']
    omega = initial_state['omega']

    length = len(times)
    x_out = x * jnp.ones((length, 1))
    v_out = v * jnp.ones((length, 1))
    q_out = q * jnp.ones((length, 1))
    omega_out = omega * jnp.ones((length, 1))

    state = {
        'x': x_out,
        'v': v_out,
        'q': q_out,
        'omega': omega_out,
    }

    return state
