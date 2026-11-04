"""Pendulum phase portrait, integrating every trajectory at once with `vmap`.

    uv run python examples/phase_portrait.py

Note the shape of the code: `solve` is written for a single initial condition,
and `vmap` turns it into a batched solver without touching it.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import plotly.graph_objects as go

from jax_physics import lagrangian_field, pendulum_lagrangian, solve

OUTPUT = Path(__file__).resolve().parent.parent / "figures" / "phase_portrait.html"


def main() -> None:
    field = lagrangian_field(pendulum_lagrangian())
    ts = jnp.linspace(0.0, 12.0, 600)

    # Start every trajectory at the bottom with a different push. Below the
    # critical speed the pendulum swings; above it, it rotates all the way over.
    speeds = jnp.linspace(1.0, 8.0, 14)[:, None]
    angles0 = jnp.zeros_like(speeds)

    batched_solve = jax.jit(jax.vmap(lambda q0, v0: solve(field, (q0, v0), ts)))
    angles, velocities = batched_solve(angles0, speeds)

    figure = go.Figure()
    for angle, velocity, speed in zip(angles, velocities, speeds[:, 0], strict=True):
        # Wrap to [-pi, pi) so rotating trajectories stay on screen.
        wrapped = (angle[:, 0] + jnp.pi) % (2 * jnp.pi) - jnp.pi
        figure.add_trace(
            go.Scattergl(
                x=wrapped,
                y=velocity[:, 0],
                mode="markers",
                marker={"size": 2},
                name=f"v0 = {speed:.1f}",
            )
        )

    figure.update_layout(
        title="Pendulum phase portrait",
        xaxis_title="angle (rad)",
        yaxis_title="angular velocity (rad/s)",
        template="plotly_dark",
    )

    OUTPUT.parent.mkdir(exist_ok=True)
    figure.write_html(OUTPUT)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
