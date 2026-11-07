"""Local HTTP service exposing the student's oscillator as JSON.

One request returns one complete trajectory. There is no per-frame streaming:
the browser runs its own playback clock over the returned data, so rendering
can never influence the integration timestep.

    uv run --group viewer uvicorn viewer.backend.server:app --port 8000 --reload
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from viewer.backend import adapter, sphere

app = FastAPI(title="jax-physics viewer backend", version="0.1.0")

# The Vite dev server runs on a different port.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class OscillatorRequest(BaseModel):
    x0: list[float] = Field(default=[1.0, 0.0, 0.0], min_length=3, max_length=3)
    v0: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    duration: float = Field(default=10.0, gt=0)
    dt: float = Field(default=0.01, gt=0)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "simulation": str(adapter.student_sim.SIM_PATH)}


@app.post("/api/oscillator")
def oscillator(request: OscillatorRequest) -> dict:
    try:
        return adapter.simulate_oscillator(x0=request.x0, v0=request.v0, duration=request.duration, dt=request.dt)
    except adapter.ContractError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class SphereRequest(BaseModel):
    position0: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    velocity0: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    # Unit quaternion [w, x, y, z], body frame -> world frame.
    orientation0: list[float] = Field(default=[1.0, 0.0, 0.0, 0.0], min_length=4, max_length=4)
    # Body-frame angular velocity, rad/s.
    angular_velocity0: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    duration: float = Field(default=10.0, gt=0)
    dt: float = Field(default=0.01, gt=0)


@app.post("/api/sphere")
def sphere_trajectory(request: SphereRequest) -> dict:
    """Serves the sphere once src/jax_physics/sphere_stuff.py is implemented.

    Returns 501 until then. No placeholder trajectory is ever produced.
    """
    try:
        return sphere.simulate_sphere(**request.model_dump())
    except sphere.SphereNotImplemented as error:
        raise HTTPException(status_code=501, detail=str(error)) from error
    except adapter.ContractError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
