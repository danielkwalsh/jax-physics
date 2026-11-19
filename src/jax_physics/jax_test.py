
import jax
import jax.numpy as jnp

# Physical and numerical parameters
nx = ny = 32
h = 1.0 / nx
dt = 1e-4
N = 100

# Nominal diffusivity for experimental design
alpha_nominal = 0.5

# Measurement noise standard deviation
sigma = 0.01

# Initial temperature distribution
x = jnp.arange(nx) * h
y = jnp.arange(ny) * h
X, Y = jnp.meshgrid(x, y, indexing="ij")

T0 = jnp.exp(
    -((X - 0.5)**2 + (Y - 0.5)**2) / 0.02
)
T0 = jnp.exp(
    -((X - 0.5)**2 + (Y - 0.5)**2) / 0.002
)

# Your implementation begins here.
def discrete_laplacian(T, h):
    above = jnp.roll(T, 1, axis=0)
    below = jnp.roll(T, -1, axis=0)
    left = jnp.roll(T, 1, axis=1)
    right = jnp.roll(T, -1, axis=1)
    return (above + below + left + right - 4*T) / h**2

def pde_rhs(T, alpha, h):
    return alpha * discrete_laplacian(T, h)

def one_step(T, alpha, h, dt):
    T_next =  T + dt * pde_rhs(T, alpha, h)
    return T_next

def forward_simulation(T0, alpha, h, dt, N):
    def f(T, _):
        result = one_step(T, alpha, h, dt)
        return (result, result)
    carry, accumulated = jax.lax.scan(f, T0, length=N)
    return accumulated


import plotly.express as px


for_sim = forward_simulation(T0, alpha_nominal, h, dt, N)
for i in range(N):
    if i % 10 == 0:
        fig = px.imshow(for_sim[i])
        fig.show()