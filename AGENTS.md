# Agent instructions

## Ground rules

- **Do not commit without explicit permission.** Make and edit files freely,
  but leave changes for review. Same for `git push`, branch creation, rebases,
  and anything else that rewrites history.
- **Do not write or modify physics.** See the ownership split below. This is
  the most important rule in this file.
- Don't add dependencies without asking. The list is deliberately short.
- Don't create documentation files unless asked.

## Ownership split

This is a repo for learning JAX, so the learning has to stay with the human.

**The student owns** everything in `src/jax_physics/`: equations of motion,
integration schemes, numerical methods, state representations, and the choice
of what to simulate. Do not write replacement physics, change an integrator,
add a solver, or quietly correct a result that looks wrong.

**Agents own** `viewer/`: the browser UI, rendering, data transport, the ONNX
export build step, tests for the boundary between the two, and deployment
plumbing.

If something in `src/jax_physics/` blocks the viewer, **report it with a
minimal suggested change and an acceptance test** rather than editing it.
`docs/simulation_viewer_contract.md` §6 is the running list of such items.

Proposing improvements to a public interface is welcome. Implementing them is
not.

## What this project is

A 3D harmonic oscillator in `src/jax_physics/jax_stuff.py`, integrated with
forward Euler driven by `jax.lax.scan`, plus a browser viewer. A rigid-sphere
model is stubbed in `src/jax_physics/sphere_stuff.py` and not yet written.

Clarity matters more than performance. Prefer the version that shows what JAX
is doing.

## Environment

Managed with `uv`. Python 3.13, pinned in `.python-version`.

```bash
uv sync                                        # create/update .venv
uv run src/jax_physics/jax_stuff.py            # run the oscillator
uv run pytest                                  # boundary tests
uv run ruff check . && uv run ruff format .
cd viewer/frontend && npm test                 # frontend tests
```

Never invoke `python` or `pip` directly; go through `uv run` / `uv add`.

The viewer's optional backend needs `--group viewer`. The ONNX export tooling
is deliberately not a project dependency — run it with
`uv run --with jax2onnx --with onnx --with onnxruntime python viewer/export_model.py`.

## Things that will trip you up

**No physics in the frontend.** The browser receives a finished trajectory of
plain numbers and plays it back. There is no JavaScript or TypeScript
implementation of any equation of motion, and a test enforces that. If the
viewer needs a new quantity, get it from the simulation.

**Rendering must never set the integration step.** Simulation time, integration
`dt`, animation frame time, and playback time are four separate things. The
trajectory is computed once, before playback. Interpolation between samples is
display-only and must never be presented as integration.

**Precision depends on the entry point.** Running `jax_stuff.py` as a script
gives float32; importing it through the `jax_physics` package gives float64,
because `__init__` enables x64. The viewer loads student files by path
specifically to reproduce the script's behaviour. Don't "fix" this by changing
which one wins — it's the student's call.

**CPU only.** There is no working JAX GPU backend on Apple Silicon. Don't
suggest `jax-metal` (last released October 2024 against `jaxlib 0.4`) or
`jax[cuda]` (needs NVIDIA hardware).

**Forward Euler on an oscillator gains energy.** The orbit spiralling outward
in the viewer is correct behaviour for the student's chosen integrator, not a
rendering bug. Don't damp it, clamp it, or switch the integrator.

**Adapters report, they don't repair.** If a trajectory has mismatched lengths,
a bad shape, or a quaternion off the unit sphere, raise with a specific message.
Never pad, truncate, renormalise, or smooth to make something work.

## Conventions

- Type annotations use builtin generics and `|`: `list[str]`, `dict[str, int]`,
  `float | None`. Never `List`, `Dict`, or `Optional` from `typing`.
- Line length 120, enforced by ruff. TypeScript is strict mode.
- Comments explain physics or a non-obvious constraint. Don't narrate the code.
- Quaternions are `[w, x, y, z]` in physics code and `(x, y, z, w)` in Three.js.
  The conversion lives only in `viewer/frontend/src/quaternion.ts`.
