# Browser-native execution of the JAX oscillator — feasibility report

**Date:** 2026-11-06 · **Time spent:** ~75 min · **Verdict: SUCCESS**

The existing `run_simulation` runs unmodified in a real browser, on WebAssembly,
agreeing with local JAX to float32 epsilon. No JavaScript reimplementation of
the physics exists anywhere in this repo.

Environment: macOS 26.4.1, Apple M5 Max, Python 3.13, `jax==0.12.0.1`
(CPU), Node v25.8.2, Chromium 156 (Playwright 1248).

---

## Result summary

| Route | Verdict | Why |
| --- | --- | --- |
| **jax2onnx → onnxruntime-web** | ✅ **adopted** | converts and executes; 3.6e-7 agreement |
| `jax.export` → StableHLO → IREE/WASM | ⛔ blocked | export works, **no browser runtime ships on npm** |
| Pyodide + `jaxlib` | ⛔ impossible | `jaxlib` is not and cannot easily be a Pyodide package |
| `jax2tf` → TensorFlow.js | ⛔ rejected | needs full TensorFlow; `@tensorflow/tfjs` last published 2024-10-21 |

## Route 1 — `jax.export` to StableHLO (works, but nothing can run it)

```bash
uv run --with flatbuffers python /tmp/export_test.py
```

Exporting the student's `run_simulation` unchanged succeeds:

```text
EXPORT OK in 0.01s | serialized 3.2 KiB
platforms: ('cpu',) | in_avals: ['float32[3]', 'float32[3]', 'float32[1000]']
stablehlo ops: [add, broadcast_in_dim, compare, constant, divide, dynamic_slice,
                dynamic_update_slice, multiply, reshape, return, slice, subtract, while]
has while loop: True
roundtrip max |diff| x: 0.0
```

`jax.lax.scan` lowers cleanly to `stablehlo.while`, and the artifact round-trips
bit-exactly. Note `jax.export` requires `flatbuffers`, which is not a JAX
dependency.

**The blocker is consumption, not production.** A StableHLO artifact needs a
runtime. IREE is the only credible candidate and it publishes nothing usable:

```text
npm registry: @iree/runtime -> HTTP 404 ;  iree-web -> HTTP 404
npm search "iree" -> 0 results ;  "stablehlo" -> 0 results
```

Building IREE's WASM runtime from source is a compiler-toolchain project, which
is explicitly out of scope. Revisit if IREE ever ships a web package.

## Route 2 — Pyodide (dead on arrival)

Pyodide's package index carries `numpy` and `scipy` but **neither `jax` nor
`jaxlib`**. `jaxlib` is a large C++ XLA binary; "Python in the browser" does not
imply `jaxlib` in the browser. Running the student's code under Pyodide would
mean rewriting it in NumPy — i.e. a second physics implementation. Rejected.

## Route 3 — jax2tf → TensorFlow.js (rejected without deep testing)

`jax.experimental.jax2tf` still exists but immediately fails with
`ModuleNotFoundError: No module named 'tensorflow'`. The path demands TensorFlow
plus `tensorflowjs` as export dependencies, and `@tensorflow/tfjs` was last
published **2024-10-21** — over two years stale — versus `onnxruntime-web`'s
2026-10-26. Strictly worse than Route 4 on every axis. Not pursued further.

## Route 4 — jax2onnx → onnxruntime-web (adopted)

`jax2onnx` 0.18.0 (published 2026-11-03, actively maintained) with
`onnxruntime-web` 1.31.1 (2026-10-26).

### Conversion

```bash
uv run --with jax2onnx --with onnx --with onnxruntime python viewer/export_model.py
```

```text
CONVERT OK in 2.3s -> 3.7 KiB
top-level ops: ['Loop', 'Slice']
ORT-CPU vs JAX  max|dx|: 3.58e-07  max|dv|: 1.86e-07
```

`lax.scan` becomes an ONNX `Loop`. The artifact is 3.7 KiB.

### Execution in a real browser

`jax2onnx` advertises `allclose_onnxruntime_web(runner="chrome")`, but the
wheel does not ship the script it invokes:

```text
onnxruntime-web/chrome validation script not found:
  .../site-packages/scripts/validate_onnxruntime_web_chrome.mjs
```

So the browser test is our own harness — `onnxruntime-web` loaded from a local
`npm install`, the model fetched over HTTP, executed in headless Chromium driven
by Playwright, and compared against a live local JAX call in the same process:

```bash
cd /tmp/webtest && npm install onnxruntime-web@1.31.1
uv run --with playwright --with jax2onnx --with onnx python /tmp/browser_run.py
```

```text
BROWSER RAN THE MODEL | wasm exec 27 ms | x dims [999, 3] v dims [999, 3]
BROWSER vs LOCAL JAX  max|dx| = 3.576e-07   max|dv| = 1.863e-07
shapes equal: True (999, 3)
first row browser: [ 1.     0.503 -0.25 ] | jax: [ 1.     0.503 -0.25 ]
last  row browser: [-0.88790715 -0.612776  0.22197679] | jax: [-0.88790745 -0.61277604  0.22197686]
```

**Tolerance: 1e-6 absolute**, with measured error 3.6e-7 — consistent with
float32 accumulation over 999 Euler steps, not a semantic difference. This is
the tolerance asserted in `tests/test_viewer_adapter.py`.

999 integration steps in 27 ms of WASM leaves enormous headroom; the simulation
is not the bottleneck.

### Do initial conditions require re-export?

**No.** `x0` and `v0` are runtime graph inputs. Duration and `dt` are too, once
the time axis is exported as a symbolic dimension:

```text
DYNAMIC EXPORT OK: 4.8 KiB
  input  in_0 [3]   in_1 [3]   in_2 ['N']
  output loop_out_1 [<dynamic>, 3]   loop_out_0 [<dynamic>, 3]
  N=  500 -> out (499, 3)  max|d| 1.49e-07
  N= 1000 -> out (999, 3)  max|d| 1.79e-07
  N= 2500 -> out (2499, 3)  max|d| 9.54e-07
```

One 4.8 KiB artifact serves every initial condition, duration, and timestep the
UI can request. This is what makes a fully static, browser-only deployment
realistic — no Python at runtime.

## Limitations and maintenance cost

1. **Re-export on physics change.** The artifact is a compiled snapshot. Edit
   `harmonic_oscillator.py` and you must re-run `viewer/export_model.py`. The viewer
   displays the artifact's build timestamp so a stale model is visible, and the
   Python backend always runs live code for comparison.
2. **`k` and `m` are baked in as constants**, because they are module globals.
   Making them arguments (contract §6c) would turn them into graph inputs.
3. **float64 export (updated).** The exporter enables x64 and traces float64 inputs; the
   graph uses only Add/Gather/Loop/Shape/Slice/Squeeze and runs correctly in onnxruntime-web
   (WASM) and native onnxruntime, agreeing with JAX to ~2e-16. Earlier text claiming float64
   is unsupported was an unverified assumption. Other ops were not tested.
4. **Output names are misleading** — `loop_out_1` is positions, `loop_out_0` is
   velocities. Always index by `session.outputNames` order, never by name. The
   adapter does this and the behaviour is pinned by a test.
5. **Export-time dependencies are heavy** (`jax2onnx` pulls flax, orbax,
   onnxruntime, netron, ~60 packages). They are deliberately **not** added to
   `pyproject.toml`; `export_model.py` is run via `uv run --with`, so the
   project's own dependency list stays short. Runtime needs none of them.
6. **COOP/COEP.** Multi-threaded WASM needs cross-origin isolation headers. We
   pin `numThreads = 1`, which is ample here and avoids the deployment
   complication entirely.

## Conclusion

Browser-native is the **default** backend. The Python backend is retained as an
equal-status alternative behind the same interface — useful for running your
live, unexported code and for diffing the two paths. Both implement
`TrajectorySource` in `frontend/src/backends/`, selectable from a dropdown, and
either can be removed without touching the viewer.
