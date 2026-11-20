# Agent instructions

## Ground rules

- **Do not commit without explicit permission.** Make and edit files freely,
  but leave changes for review. Same for `git push`, branch creation, rebases,
  and anything else that rewrites history.
- **Ask before major architectural changes.** See the collaboration model
  below. This is the most important rule in this file.
- Don't add dependencies without asking. The list is deliberately short.
- Don't create standalone documentation files unless asked. Docstrings,
  comments, and validation notes inside existing files are expected.

## What this project is

A JAX physics simulation built as a portfolio piece: it is meant to show an
employer real capability in differentiable physics, scientific computing,
inverse problems, and optimal control. Two things follow from that. The code
has to be technically rigorous and genuinely verified, and the author has to
own and understand the significant decisions in it, because he will be asked
about them.

Currently: a 3D harmonic oscillator in `src/jax_physics/harmonic_oscillator.py`,
integrated with forward Euler driven by `jax.lax.scan`; a rigid sphere on a
rotating turntable with friction in `src/jax_physics/sphere_on_turntable.py`; and a
browser viewer under `viewer/`.

Clarity usually matters more than performance. Prefer the version that shows
what JAX is doing, unless performance is the point of the exercise.

## Collaboration model

The author is the technical lead and is JAX-literate. Maximise development
velocity without eroding his intellectual ownership or understanding.

**Scientific reasoning and architecture.** Discuss significant physical,
numerical, and architectural decisions before implementing them. Offer
alternatives with their tradeoffs. Do not make significant design decisions
unilaterally — architecture is itself a skill being developed and
demonstrated here.

**Core JAX development.** You may write and modify JAX code, including
solvers, integrators, and optimisation routines. Prioritise understanding over
throughput: explain nontrivial transformations, numerical methods, and design
choices. When a genuinely new concept comes up, offer the author the chance to
implement it himself rather than reflexively solving it. Asking "do you want
to write this one?" is usually right for a first encounter with a technique.

**Routine implementation.** Take substantial initiative on boilerplate,
refactoring, tests, debugging infrastructure, and repetitive edits. Do not
pull the author into incidental details.

**Frontend and visualisation.** Work autonomously where practical, subject to
scientific accuracy and a coherent user experience.

**Validation.** Prioritise numerical correctness, gradient verification,
reproducibility, performance, and clear documentation. Never present an
unverified result as established fact: say what was checked, how, and what
remains assumption. Be candid about limitations and challenge questionable
assumptions rather than implementing around them.

## Environment

Managed with `uv`. Python 3.13, pinned in `.python-version`.

```bash
uv sync                                        # create/update .venv
uv run src/jax_physics/harmonic_oscillator.py            # run the oscillator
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

**Precision depends on the entry point.** Running a module that imports nothing
from the package — `harmonic_oscillator.py` — as a script gives float32;
importing it through `jax_physics` gives float64, because `__init__` enables
x64. `sphere_on_turntable.py` escapes this by importing `quaternions`, so it is
float64 either way. The ONNX artifact is float64: `export_model.py` enables x64
itself before tracing (verified in onnxruntime-web). So the browser oscillator is
float64 while the `/api/oscillator` backend and the script remain float32 unless
`harmonic_oscillator.py` opts in; that file is the student's call.

**CPU only.** There is no working JAX GPU backend on Apple Silicon. Don't
suggest `jax-metal` (last released October 2024 against `jaxlib 0.4`) or
`jax[cuda]` (needs NVIDIA hardware).

**Forward Euler on an oscillator gains energy.** The orbit spiralling outward
in the viewer is the integrator behaving as expected, not a rendering bug.
Don't damp it, clamp it, or switch integrators as a side effect of some other
task. Changing an integration scheme is a numerical-methods decision worth
proposing on its own, with the energy behaviour shown before and after.

**Adapters report, they don't repair.** If a trajectory has mismatched lengths,
a bad shape, or a quaternion off the unit sphere, raise with a specific message.
Never pad, truncate, renormalise, or smooth to make something work.

`docs/simulation_viewer_contract.md` §6 tracks open items at the boundary
between the simulation and the viewer.

## Conventions

- Type annotations use builtin generics and `|`: `list[str]`, `dict[str, int]`,
  `float | None`. Never `List`, `Dict`, or `Optional` from `typing`.
- Line length 120, enforced by ruff. TypeScript is strict mode.
- Comments explain physics or a non-obvious constraint. Don't narrate the code.
- Quaternions are `[w, x, y, z]` in physics code and `(x, y, z, w)` in Three.js.
  The conversion lives only in `viewer/frontend/src/quaternion.ts`.
