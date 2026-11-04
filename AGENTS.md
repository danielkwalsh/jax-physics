# Agent instructions

## Ground rules

- **Do not commit without explicit permission.** Make and edit files freely, but
  leave changes staged or unstaged for review. The same goes for `git push`,
  branch creation, rebases, and anything else that rewrites history.
- Don't add dependencies without asking. This is a learning repo and the
  dependency list is deliberately short.
- Don't create documentation files unless asked.

## What this project is

A repo for studying JAX, using classical mechanics as the subject matter. The
organising idea is that equations of motion should be *derived* by autodiff
from a scalar energy function, never hand-coded. If you add a system, add its
Lagrangian or Hamiltonian to `src/jax_physics/systems.py` and let
`mechanics.py` do the rest.

Clarity matters more than performance here. Prefer the version that shows what
JAX is doing.

## Environment

Managed with `uv`. Python 3.13, pinned in `.python-version`.

```bash
uv sync                                    # create/update .venv
uv run pytest                              # run tests
uv run ruff check . && uv run ruff format .
uv run python examples/phase_portrait.py
```

Never invoke `python` or `pip` directly; always go through `uv run` / `uv add`.

## Things that will trip you up

**64-bit mode.** `src/jax_physics/__init__.py` calls
`jax.config.update("jax_enable_x64", True)` at import time, and
`tests/conftest.py` repeats it. This must happen before any array is created.
Don't move or remove it — float32 produces energy drift that swamps the
physics in long integrations.

**CPU only.** There is no working JAX GPU backend on Apple Silicon. Don't
suggest `jax-metal` (last released October 2024 against `jaxlib 0.4`) or
`jax[cuda]` (needs NVIDIA hardware).

**Test tolerances are relative, not absolute.** Energy conservation is checked
as drift divided by initial energy, so the assertions stay meaningful when
masses and lengths change. Keep new tolerance checks relative. If a physics
test fails, work out whether the number is actually wrong before loosening the
bound — and if you do loosen it, say so explicitly rather than quietly editing
the threshold.

## Conventions

- Type annotations use builtin generics and `|`: `list[str]`, `dict[str, int]`,
  `float | None`. Never `List`, `Dict`, or `Optional` from `typing`.
- Line length 120, enforced by ruff.
- Keep functions general over the dimension of `q` where it's natural, so the
  same code runs a one-coordinate and an n-coordinate system.
- Comments explain physics or a non-obvious constraint. Don't narrate the code.
