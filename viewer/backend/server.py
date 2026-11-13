"""Local HTTP service exposing the student's oscillator as JSON.

One request returns one complete trajectory. There is no per-frame streaming:
the browser runs its own playback clock over the returned data, so rendering
can never influence the integration timestep.

    uv run --group viewer uvicorn viewer.backend.server:app --port 8000 --reload
"""

import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from viewer.backend import oscillator, sphere, student_sim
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


def _student_error(error: Exception) -> HTTPException:
    """Turn a crash inside the student's own code into a reportable response.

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
    return {"status": "ok", "simulation": str(student_sim.SIM_PATH)}


@app.post("/api/oscillator")
def oscillator_trajectory(request: OscillatorRequest) -> dict:
    try:
        return oscillator.simulate_oscillator(x0=request.x0, v0=request.v0, duration=request.duration, dt=request.dt)
    except ContractError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise _student_error(error) from error


class SphereRequest(BaseModel):
    position0: list[float] = Field(default=[0.4, 0.0, 0.15], min_length=3, max_length=3)
    velocity0: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    # Unit quaternion [w, x, y, z], body frame -> lab frame.
    orientation0: list[float] = Field(default=[1.0, 0.0, 0.0, 0.0], min_length=4, max_length=4)
    # Lab-frame angular velocity, rad/s.
    angular_velocity0: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    # Turntable rotation about +z, radians. State, so it evolves.
    turntable_angle0: float = Field(default=0.0)
    duration: float = Field(default=10.0, gt=0)
    dt: float = Field(default=0.01, gt=0)
    # Fixed properties of the model rather than part of the state, so these go
    # to TurntableParams. They also set the drawn sizes, echoed back in meta.
    ball_radius: float = Field(default=0.15, gt=0)
    ball_mass: float = Field(default=0.2, gt=0)
    turntable_radius: float = Field(default=1.0, gt=0)
    turntable_thickness: float = Field(default=0.08, gt=0)
    # Signed: the turntable may spin either way, and 0 means stationary.
    turntable_angular_velocity: float = Field(default=1.0)


@app.post("/api/sphere")
def sphere_trajectory(request: SphereRequest) -> dict:
    """Serves the sphere once src/jax_physics/sphere_stuff.py is implemented.

    Returns 501 until then. No placeholder trajectory is ever produced.
    """
    try:
        return sphere.simulate_sphere(**request.model_dump())
    except sphere.SphereNotImplemented as error:
        raise HTTPException(status_code=501, detail=str(error)) from error
    except ContractError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise _student_error(error) from error
