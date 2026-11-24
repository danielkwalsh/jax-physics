"""Local HTTP service exposing the physics models as JSON.

One request returns one complete trajectory. There is no per-frame streaming:
the browser runs its own playback clock over the returned data, so rendering
can never influence the integration timestep.

    uv run --group viewer uvicorn viewer.backend.server:app --port 8000 --reload
"""

import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from viewer.backend import oscillator, sources, sphere
from viewer.backend.contract import ContractError

log = logging.getLogger(__name__)

app = FastAPI(title="jax-physics viewer backend", version="0.1.0")

# The Vite dev server runs on a different port.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _physics_error(error: Exception) -> HTTPException:
    """Turn a crash inside the physics code into a reportable response.

    This must be an HTTPException rather than a bare raise. CORSMiddleware sits
    *inside* Starlette's ServerErrorMiddleware, so an exception that escapes the
    route is turned into a 500 that carries no Access-Control-Allow-Origin
    header. The browser then blocks it and `fetch` rejects with an opaque
    network error, which looks identical to the backend being down. Raising
    HTTPException keeps the response inside CORS, so the real message arrives.
    """
    log.exception("simulation raised")
    return HTTPException(status_code=500, detail=f"{type(error).__name__} inside your simulation: {error}")


class OscillatorRequest(BaseModel):
    x0: list[float] = Field(default=[1.0, 0.0, 0.0], min_length=3, max_length=3)
    v0: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    duration: float = Field(default=10.0, gt=0)
    dt: float = Field(default=0.01, gt=0)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "simulation": str(sources.OSCILLATOR_PATH)}


@app.post("/api/oscillator")
def oscillator_trajectory(request: OscillatorRequest) -> dict:
    try:
        return oscillator.simulate_oscillator(x0=request.x0, v0=request.v0, duration=request.duration, dt=request.dt)
    except ContractError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise _physics_error(error) from error


class SphereRequest(BaseModel):
    position0: list[float] = Field(default=[0.2, 0.0, 0.02], min_length=3, max_length=3)
    velocity0: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    # Unit quaternion [w, x, y, z], body frame -> lab frame.
    orientation0: list[float] = Field(default=[1.0, 0.0, 0.0, 0.0], min_length=4, max_length=4)
    # Lab-frame angular velocity, rad/s.
    angular_velocity0: list[float] = Field(default=[100.0, 0.0, 0.0], min_length=3, max_length=3)
    # Turntable rotation about +z, radians. State, so it evolves.
    turntable_angle0: float = Field(default=0.0)
    duration: float = Field(default=10.0, gt=0)
    dt: float = Field(default=0.001, gt=0)
    # Fixed properties of the model rather than part of the state, so these go
    # to TurntableParams. They also set the drawn sizes, echoed back in meta.
    ball_radius: float = Field(default=0.02, gt=0)
    ball_mass: float = Field(default=0.024, gt=0)
    turntable_radius: float = Field(default=0.32, gt=0)
    turntable_thickness: float = Field(default=0.01, gt=0)
    # Signed: the turntable may spin either way, and 0 means stationary.
    turntable_angular_velocity: float = Field(default=9.6)
    # Optional control drive: an affine ramp from control_start_omega at t_control to control_final_omega at
    # t_control_end, plus a sine series over the same span; after t_control_end the spin stays at
    # control_final_omega. Omit control_coefficients (None) for the plain constant-spin model; sending zeros is a
    # different request.
    control_coefficients: list[float] | None = Field(default=None, max_length=64)
    t_control: float = Field(default=0.0, ge=0)
    t_control_end: float | None = Field(default=None)
    control_start_omega: float | None = Field(default=None)
    control_final_omega: float | None = Field(default=None)


class OptimizeRequest(SphereRequest):
    """A simulation request plus what the optimiser needs. The coefficients are the starting point, so they and
    the control end and the two spins are required here, unlike for a plain simulation."""

    control_coefficients: list[float] = Field(min_length=1, max_length=64)
    t_control_end: float
    control_start_omega: float
    control_final_omega: float
    target_position: list[float] = Field(min_length=3, max_length=3)
    num_iterations: int = Field(default=100, ge=1, le=sphere.MAX_ITERATIONS)


@app.post("/api/sphere")
def sphere_trajectory(request: SphereRequest) -> dict:
    """Serves the sphere once src/jax_physics/sphere_on_turntable.py is implemented.

    Returns 501 until then. No placeholder trajectory is ever produced.
    """
    try:
        return sphere.simulate_sphere(**request.model_dump())
    except sphere.SphereNotImplemented as error:
        raise HTTPException(status_code=501, detail=str(error)) from error
    except ContractError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise _physics_error(error) from error


@app.post("/api/sphere/optimize")
def sphere_optimize(request: OptimizeRequest) -> dict:
    """Find sine coefficients that steer the ball toward a target; the viewer then simulates with them."""
    try:
        return sphere.optimize_sphere(**request.model_dump())
    except sphere.SphereNotImplemented as error:
        raise HTTPException(status_code=501, detail=str(error)) from error
    except ContractError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise _physics_error(error) from error
