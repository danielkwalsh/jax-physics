# jax-physics

Learning JAX by writing physics simulations, with a browser viewer to watch
them run.

The physics is hand-written and lives in `src/jax_physics/`. The viewer in
`viewer/` renders it and contains no physics of its own.

## Setup

```bash
uv sync
uv run src/jax_physics/harmonic_oscillator.py    # runs the oscillator, opens a plot
uv run pytest
```

`uv` reads `.python-version` and will fetch Python 3.13 if you don't have it.

## What's here

```
src/jax_physics/
    harmonic_oscillator.py      3D harmonic oscillator: forward Euler driven by lax.scan
    sphere_on_turntable.py
                      rigid sphere on a rotating turntable, with friction
    quaternions.py    quaternion algebra shared by the models
    studies/          self-contained investigations, not loaded by the viewer
viewer/               browser visualisation (see viewer/README.md)
docs/                 the simulation/viewer contract and an export experiment
tests/                tests for the viewer boundary, not for the physics
notebooks/            scratch work
```

## The oscillator

`harmonic_oscillator.py` integrates a mass on a spring in three dimensions. State is a
dict pytree, `{"x": (3,), "v": (3,)}`, and `spring_force` is elementwise — so
it is really three independent oscillators sharing one `k` and `m`. Give it
initial conditions on more than one axis and you get a Lissajous figure.

```python
times = np.arange(0, 10, 0.01)
history = run_simulation(update, {"x": ..., "v": ...}, times)
```

## Watch it in the browser

```bash
uv run --with jax2onnx --with onnx --with onnxruntime python viewer/export_model.py
cd viewer/frontend && npm install && npm run dev
```

Then open <http://localhost:5173>. Your `run_simulation` is compiled to a
4.8 KiB artifact and executed in WebAssembly, matching local JAX to 3.6e-7 —
no Python runs while it plays. Details in [`viewer/README.md`](viewer/README.md).

## Things to know

**Precision depends on how you start it.** `uv run src/jax_physics/harmonic_oscillator.py`
runs in **float32**. `import jax_physics.harmonic_oscillator` runs in **float64**,
because the package `__init__` calls `jax.config.update("jax_enable_x64", True)`
first. Same code, different numbers. Worth deciding deliberately — if you want
float64 everywhere, put the config call at the top of `harmonic_oscillator.py` itself.

**Forward Euler is unconditionally unstable for oscillators.** Energy grows
about 10.5% over the default 10-second run no matter how small `dt` gets;
shrinking the step slows the growth but never removes it. You can see the orbit
spiralling outward in the viewer. Semi-implicit (symplectic) Euler — update
velocity first, then use the *new* velocity for position — fixes it for free.

**This runs on CPU.** There is no working JAX GPU backend on Apple Silicon:
`jax-metal` was last released in October 2024 against `jaxlib 0.4`, and CUDA
needs NVIDIA hardware. It costs nothing here, since integrating a handful of
state variables is sequential and latency-bound, the one workload a GPU is bad
at. If a `vmap` over 10⁵ initial conditions ever gets slow, the same code runs
unchanged on a cloud GPU with `jax[cuda12]`.

## Known rough edges in harmonic_oscillator.py

Flagged, not fixed — these are yours. Full detail with acceptance tests in
[`docs/simulation_viewer_contract.md`](docs/simulation_viewer_contract.md) §6.

- The module runs the simulation and calls `fig.show()` at **import** time, so
  importing it opens a browser tab. Needs an `if __name__ == "__main__":` guard.
- `lax.scan` emits `N-1` states and omits `t = 0`, but the plot passes all `N`
  times to `go.Scatter`. Plotly truncates silently, so every plotted point is
  labelled one step early.
- `k` and `m` are module globals, so they can't be varied per call or
  differentiated with respect to.
- `run_simulation` takes an `update` argument it never uses; `step` calls the
  module-level `update` instead.
