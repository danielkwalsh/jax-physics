# jax-physics

Studying JAX through physics simulations.

The core idea: write down a system's energy and let autodiff produce the
equations of motion. `jax.grad` gives Hamilton's equations directly, and
`jax.hessian` plus a linear solve gives the Euler-Lagrange equations. Nothing
is hand-derived, so adding a system means writing one scalar function.

## Setup

```bash
uv sync
uv run pytest
uv run python examples/phase_portrait.py
```

`uv` reads `.python-version` and will fetch Python 3.13 if you don't have it.

## Layout

```
src/jax_physics/
    mechanics.py   equations of motion from a Hamiltonian or Lagrangian
    systems.py     energy functions: pendulum, double pendulum
examples/          runnable scripts that write plots to figures/
notebooks/         scratch work
tests/             energy conservation, analytic limits, vmap and grad
```

## A quick taste

```python
import jax.numpy as jnp
from jax_physics import lagrangian_field, pendulum_lagrangian, solve

ts = jnp.linspace(0.0, 10.0, 500)
field = lagrangian_field(pendulum_lagrangian(mass=1.0, length=1.0))
angles, velocities = solve(field, (jnp.array([2.0]), jnp.array([0.0])), ts)
```

`solve` handles one initial condition. Wrap it in `jax.vmap` to integrate a
thousand at once, or `jax.grad` to differentiate the final state with respect
to the initial one — both are tested in `tests/test_mechanics.py`.

## Two things to know

**64-bit mode is on.** Importing `jax_physics` calls
`jax.config.update("jax_enable_x64", True)`. JAX defaults to float32, which is
fine for neural networks and ruinous for long integrations — energy drift
swamps the signal. The call has to happen before any array is created, so keep
the import at the top of notebooks.

**This runs on CPU.** There is no working JAX GPU backend on Apple Silicon:
`jax-metal` was last released in October 2024 against `jaxlib 0.4`, and CUDA
needs NVIDIA hardware. That costs nothing here, since integrating a handful of
state variables is sequential and latency-bound, which is the one workload a
GPU is bad at. If a `vmap` over 10^5 initial conditions ever gets slow, the
same code runs unchanged on a cloud GPU with `jax[cuda12]`.
