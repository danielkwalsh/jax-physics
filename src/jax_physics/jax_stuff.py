# Let's implement a simple physics simulation in JAX
# Start with a harmonic oscillator.

from typing import Any


import jax
import jax.numpy as jnp
import numpy as np
from plotly import graph_objects as go
from plotly.subplots import make_subplots


initial_state = {'x': jnp.array([1.0 ,0.0 ,0.0]), 'v': jnp.array([0.0 ,0.0 ,0.0])}

params = {"spring": {"k": 1.0}, "mass": {'m': 1.0}}

def spring_force(x: jax.Array, spring_constant):
    return -spring_constant * x

def mass_dynamics(state):
    x, xdot = state['x'],  state['v']
    k = params['spring']['k']
    m = params['mass']['m']
    sum_of_forces = spring_force(x, k)
    state_dot = {'x': xdot, 'v': sum_of_forces / m}
    return state_dot

def update(state, dt):
    ds = mass_dynamics(state)
    new_state = jax.tree.map(lambda s, ds: s + ds*dt, state, ds)
    return new_state

times = np.arange(0,10, 0.01)
positions = []
state = initial_state
for i, t in enumerate(times):
    if i == 0:
        pass
    else:
        dt = t - previous_t
        state = update(state, dt)

    positions.append(state['x'])
    previous_t = t
for thing in positions:
    print(thing.tolist())


fig = make_subplots(rows=1, cols=1)
fig.add_trace(go.Scatter(x=times, y=np.array(positions)[:, 0]))
fig.show()