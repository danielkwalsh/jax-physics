"""Tests for the simulation/viewer boundary.

These assert that the viewer shows the student's real JAX output, unaltered.
They deliberately do not test the physics itself — that is student-owned.
"""

import dataclasses
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from viewer.backend import loader, oscillator, sources, sphere
from viewer.backend.contract import ContractError, build_times

REPO = Path(__file__).resolve().parents[1]
FRONTEND_SRC = REPO / "viewer" / "frontend" / "src"


@pytest.fixture(scope="module")
def module():
    return sources.load()


def test_importing_the_physics_module_is_silent(capfd):
    """The shim must neutralise the import-time print and fig.show()."""
    sources.reset()
    sources.load()
    out, _ = capfd.readouterr()
    assert out == "", f"importing the physics module leaked stdout: {out[:200]!r}"


def test_the_real_jax_simulator_is_invoked(module, monkeypatch):
    calls = []
    original = module.run_simulation

    def spy(update, initial_state, times):
        calls.append((initial_state, times))
        return original(update, initial_state, times)

    monkeypatch.setattr(module, "run_simulation", spy)
    oscillator.simulate_oscillator([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], duration=1.0, dt=0.01)

    assert len(calls) == 1, "adapter must call the student's run_simulation exactly once"


def test_initial_conditions_reach_the_simulator(module, monkeypatch):
    seen = {}
    original = module.run_simulation
    monkeypatch.setattr(
        module,
        "run_simulation",
        lambda u, s, t: (seen.update(x=np.asarray(s["x"]), v=np.asarray(s["v"]), n=len(t)), original(u, s, t))[1],
    )
    oscillator.simulate_oscillator([0.3, -0.7, 2.0], [1.5, 0.0, -0.2], duration=2.0, dt=0.01)

    assert seen["x"].tolist() == pytest.approx([0.3, -0.7, 2.0])
    assert seen["v"].tolist() == pytest.approx([1.5, 0.0, -0.2])
    assert seen["n"] == 200


def test_initial_conditions_actually_change_the_output():
    a = oscillator.simulate_oscillator([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 5.0, 0.01)
    b = oscillator.simulate_oscillator([2.0, 0.0, 0.0], [0.0, 0.0, 0.0], 5.0, 0.01)
    assert not np.allclose(a["positions"], b["positions"]), "controls must affect the simulation"
    # Linear system: doubling x0 doubles the response.
    assert np.allclose(np.array(b["positions"]), 2 * np.array(a["positions"]), rtol=1e-5)


def test_all_three_spatial_components_are_live():
    result = oscillator.simulate_oscillator([1.0, 0.5, -0.25], [0.0, 0.3, 0.0], 10.0, 0.01)
    amplitude = np.abs(np.array(result["positions"])).max(axis=0)
    assert (amplitude > 0.2).all(), f"expected motion on all 3 axes, got {amplitude}"


def test_shapes_and_lengths_are_consistent():
    result = oscillator.simulate_oscillator([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 10.0, 0.01)
    n = len(result["times"])
    assert n == 999, "arange(0,10,0.01) gives 1000 times; scan emits 999 states"
    assert np.array(result["positions"]).shape == (n, 3)
    assert np.array(result["velocities"]).shape == (n, 3)


def test_times_are_monotonic_and_offset_by_one_step():
    """Contract §4: state i belongs to times[i+1]; t0 is absent and declared."""
    result = oscillator.simulate_oscillator([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0, 0.01)
    times = np.array(result["times"])
    assert (np.diff(times) > 0).all()
    assert times[0] == pytest.approx(0.01, abs=1e-6), "first sample is one dt in, not t=0"
    assert result["meta"]["includes_initial_state"] is False


def test_adapter_does_not_alter_the_trajectory(module):
    """The strongest guarantee: transported values equal a direct JAX call."""
    import jax.numpy as jnp

    x0, v0 = [1.0, 0.5, -0.25], [0.0, 0.3, 0.0]
    times = build_times(10.0, 0.01)
    direct = module.run_simulation(
        module.update, {"x": jnp.asarray(x0, jnp.float32), "v": jnp.asarray(v0, jnp.float32)}, times
    )

    result = oscillator.simulate_oscillator(x0, v0, 10.0, 0.01)
    assert np.array_equal(np.array(result["positions"]), np.asarray(direct["x"], dtype=np.float64))
    assert np.array_equal(np.array(result["velocities"]), np.asarray(direct["v"], dtype=np.float64))


@pytest.mark.parametrize(
    ("x0", "v0", "duration", "dt"),
    [
        ([1.0, 0.0], [0.0, 0.0, 0.0], 10.0, 0.01),  # wrong dimension
        ([float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0], 10.0, 0.01),  # non-finite
        ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], -1.0, 0.01),  # negative duration
        ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 10.0, 0.0),  # zero dt
        ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.01, 1.0),  # dt larger than duration
        ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 10.0, 1e-7),  # step count explodes
    ],
)
def test_invalid_input_raises_rather_than_being_silently_fixed(x0, v0, duration, dt):
    with pytest.raises(ContractError):
        oscillator.simulate_oscillator(x0, v0, duration, dt)


def test_inconsistent_simulator_output_is_reported(module, monkeypatch):
    import jax.numpy as jnp

    monkeypatch.setattr(module, "run_simulation", lambda u, s, t: {"x": jnp.zeros((5, 3)), "v": jnp.zeros((5, 3))})
    with pytest.raises(ContractError, match="does not match expected"):
        oscillator.simulate_oscillator([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 10.0, 0.01)


def test_rendering_cannot_influence_the_integration_step():
    """dt comes only from the request; nothing frame-related is an input."""
    import inspect

    signature = inspect.signature(oscillator.simulate_oscillator)
    assert set(signature.parameters) == {"x0", "v0", "duration", "dt"}

    coarse = oscillator.simulate_oscillator([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0, 0.01)
    fine = oscillator.simulate_oscillator([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0, 0.001)
    assert coarse["meta"]["dt"] == 0.01 and len(coarse["times"]) == 99
    assert fine["meta"]["dt"] == 0.001 and len(fine["times"]) == 999


def test_the_viewer_finds_physics_only_by_hardcoded_path():
    """Both models are located the same way: one path, one named function."""
    assert sources.OSCILLATOR_PATH.name == "harmonic_oscillator.py"
    assert sources.OSCILLATOR_PATH.parent.name == "jax_physics"
    assert sphere.SPHERE_PATH.parent == sources.OSCILLATOR_PATH.parent
    assert sphere.ENTRY_POINT == "run_sphere_simulation"


def test_a_renamed_entry_point_fails_loudly(module, monkeypatch):
    monkeypatch.delattr(module, "run_simulation")
    with pytest.raises(AttributeError, match="run_simulation"):
        sources.oscillator_module.entry_point("run_simulation")


def test_entry_point_resolves_a_dotted_path(tmp_path):
    """An alternative constructor on a class must be as reachable as a function."""
    path = tmp_path / "dotted.py"
    path.write_text("class State:\n    @classmethod\n    def from_components(cls, a):\n        return ('built', a)\n")
    handle = loader.PhysicsModule(path, "dotted_physics_module")

    assert handle.entry_point("State.from_components")(1) == ("built", 1)

    with pytest.raises(AttributeError, match="must define `from_wire`"):
        handle.entry_point("State.from_wire")
    with pytest.raises(AttributeError, match="must define `Missing`"):
        handle.entry_point("Missing.from_components")


def test_entry_point_rejects_a_non_callable(tmp_path):
    path = tmp_path / "notcallable.py"
    path.write_text("TIMESTEP = 0.01\n")
    handle = loader.PhysicsModule(path, "notcallable_physics_module")
    with pytest.raises(AttributeError, match="is not callable"):
        handle.entry_point("TIMESTEP")


def test_editing_a_physics_file_is_picked_up_without_a_restart(tmp_path):
    """A long-running server must not serve the version it first imported."""
    path = tmp_path / "edited.py"
    path.write_text("VALUE = 1\n")
    handle = loader.PhysicsModule(path, "edited_physics_module")
    assert handle.load().VALUE == 1

    # st_mtime has coarse resolution on some filesystems; step it explicitly
    # rather than sleeping, so the test stays fast and deterministic.
    path.write_text("VALUE = 2\n")
    os.utime(path, (time.time() + 1, time.time() + 1))

    assert handle.load().VALUE == 2


# --- sphere scaffold -------------------------------------------------------


def test_sphere_physics_lives_in_the_physics_package():
    """The dynamics live in jax_physics. The viewer only transports them."""
    assert sphere.SPHERE_PATH.exists(), "the sphere model should be present"
    assert sphere.SPHERE_PATH.parts[-3:] == ("src", "jax_physics", "sphere_on_turntable.py")

    # Comments and error messages are allowed to discuss dynamics; executable
    # lines are not, so strip anything that is purely a comment before looking.
    code = "\n".join(
        line for line in Path(sphere.__file__).read_text().splitlines() if not line.lstrip().startswith("#")
    )
    for banned in ("jnp.sin", "jnp.cos", "cross(", "inertia", "0.5 * dt"):
        assert banned not in code, f"viewer must contain no dynamics, found {banned}"


def test_unimplemented_entry_point_refuses_rather_than_inventing_motion(monkeypatch):
    """A NotImplementedError must surface as a refusal, never as fake data."""

    def not_written(initial_state, params, times):
        raise NotImplementedError("not written yet")

    fake = _FakeSphereModule(None)
    fake.run = not_written
    monkeypatch.setattr(sphere, "_sphere", fake)

    assert sphere.is_implemented() is False
    with pytest.raises(sphere.SphereNotImplemented):
        sphere.simulate_sphere(duration=1.0, dt=0.01)


@dataclass
class _FakeState:
    """Stands in for the student's registered dataclass.

    Deliberately not registered with JAX: the adapter reads it with
    `dataclasses.fields`, so it must work on any plain dataclass.
    """

    ball_position: object
    ball_velocity: object
    ball_orientation: object
    ball_angular_velocity: object
    turntable_angle: object


@dataclass
class _FakeParams:
    ball_radius: object
    ball_mass: object
    turntable_radius: object
    turntable_thickness: object
    turntable_angular_velocity: object

    @property
    def turntable_position(self):
        return [0.0, 0.0, -self.turntable_thickness / 2]


class _FakeSphereModule:
    """Stands in for the student's module so the adapter can be tested."""

    def __init__(self, result):
        self.result = result
        self.exists = True
        self.run = lambda initial_state, params, times: self.result
        self.factory_calls = []
        self.params_calls = []

    def _make_initial_state(self, position, velocity, orientation, angular_velocity, turntable_angle):
        self.factory_calls.append((position, velocity, orientation, angular_velocity, turntable_angle))
        return _FakeState(position, velocity, orientation, angular_velocity, turntable_angle)

    def _make_params(self, **kwargs):
        self.params_calls.append(kwargs)
        return _FakeParams(**kwargs)

    def entry_point(self, name):
        if name == sphere.STATE_FACTORY:
            return self._make_initial_state
        if name == sphere.PARAMS_FACTORY:
            return self._make_params
        if name == sphere.ENTRY_POINT:
            return self.run
        raise AttributeError(f"unexpected entry point {name!r}")


def _sphere_history(rows, quaternion=None):
    quaternion = quaternion if quaternion is not None else np.tile([1.0, 0, 0, 0], (rows, 1))
    return _FakeState(
        ball_position=np.zeros((rows, 3)),
        ball_velocity=np.zeros((rows, 3)),
        ball_orientation=quaternion,
        ball_angular_velocity=np.zeros((rows, 3)),
        turntable_angle=np.zeros(rows),
    )


@pytest.mark.parametrize(("rows", "includes_initial"), [(100, True), (99, False)])
def test_sphere_accepts_both_trajectory_length_conventions(monkeypatch, rows, includes_initial):
    monkeypatch.setattr(sphere, "_sphere", _FakeSphereModule(_sphere_history(rows)))
    result = sphere.simulate_sphere(duration=1.0, dt=0.01)

    assert len(result["times"]) == rows
    assert np.array(result["ball_orientations"]).shape == (rows, 4)
    assert np.array(result["turntable_angles"]).shape == (rows,), "a scalar quantity stacks to (N,)"
    assert result["meta"]["includes_initial_state"] is includes_initial
    assert result["meta"]["quaternion_order"] == "wxyz"
    assert result["meta"]["angular_velocity_frame"] == "lab"
    assert result["meta"]["quaternion_frame"] == "body_to_lab"


def test_sphere_rejects_a_wrong_shape(monkeypatch):
    bad = _sphere_history(99)
    bad.ball_orientation = np.zeros((99, 3))
    monkeypatch.setattr(sphere, "_sphere", _FakeSphereModule(bad))
    with pytest.raises(ContractError, match="ball_orientation has shape"):
        sphere.simulate_sphere(duration=1.0, dt=0.01)


def test_sphere_rejects_quaternion_drift_instead_of_renormalising(monkeypatch):
    drifting = np.tile([1.02, 0.0, 0.0, 0.0], (99, 1))
    monkeypatch.setattr(sphere, "_sphere", _FakeSphereModule(_sphere_history(99, drifting)))
    with pytest.raises(ContractError, match="unit sphere"):
        sphere.simulate_sphere(duration=1.0, dt=0.01)


def test_sphere_rejects_a_non_unit_initial_orientation():
    with pytest.raises(ContractError, match="unit quaternion"):
        sphere.simulate_sphere(orientation0=[1.0, 1.0, 0.0, 0.0], duration=1.0, dt=0.01)


def test_sphere_rejects_a_dict_state(monkeypatch):
    """The dict representation was replaced, not deprecated."""
    as_dict = dataclasses.asdict(_sphere_history(99))
    monkeypatch.setattr(sphere, "_sphere", _FakeSphereModule(as_dict))
    with pytest.raises(ContractError, match="no longer accepted"):
        sphere.simulate_sphere(duration=1.0, dt=0.01)


def test_a_contract_quantity_may_be_a_property(monkeypatch):
    """Derived quantities need not be stored. Leaves are the independent ones."""

    @dataclass
    class Derived:
        ball_position: object
        ball_velocity: object
        ball_orientation: object
        turntable_angle: object

        @property
        def ball_angular_velocity(self):
            return np.zeros((self.ball_position.shape[0], 3))

    rows = 99
    history = Derived(np.zeros((rows, 3)), np.zeros((rows, 3)), np.tile([1.0, 0, 0, 0], (rows, 1)), np.zeros(rows))
    monkeypatch.setattr(sphere, "_sphere", _FakeSphereModule(history))

    result = sphere.simulate_sphere(duration=1.0, dt=0.01)
    assert np.array(result["ball_angular_velocities"]).shape == (rows, 3)


def test_a_raising_property_is_blamed_not_reported_as_missing(monkeypatch):
    """hasattr() swallows AttributeError, which would misdiagnose a typo.

    A property whose body raises AttributeError must not be reported as a
    property the student forgot to write.
    """

    class Broken(_FakeParams):
        @property
        def turntable_position(self):
            raise AttributeError("module 'jax' has no attribute 'array'")

    fake = _FakeSphereModule(_sphere_history(99))
    fake._make_params = lambda **kwargs: Broken(**kwargs)
    monkeypatch.setattr(sphere, "_sphere", fake)

    with pytest.raises(ContractError) as caught:
        sphere.simulate_sphere(duration=1.0, dt=0.01)
    assert "has no attribute 'array'" in str(caught.value), "the real cause must survive"
    assert "must expose" not in str(caught.value), "it exists; do not tell them to write it"


def test_a_property_of_the_wrong_shape_is_still_rejected(monkeypatch):
    """Relaxing *where* a quantity comes from must not relax what it must be."""

    @dataclass
    class BadDerived:
        ball_position: object
        ball_velocity: object
        ball_orientation: object
        turntable_angle: object

        @property
        def ball_angular_velocity(self):
            return np.zeros((self.ball_position.shape[0], 2))

    rows = 99
    history = BadDerived(np.zeros((rows, 3)), np.zeros((rows, 3)), np.tile([1.0, 0, 0, 0], (rows, 1)), np.zeros(rows))
    monkeypatch.setattr(sphere, "_sphere", _FakeSphereModule(history))

    with pytest.raises(ContractError, match="ball_angular_velocity has shape"):
        sphere.simulate_sphere(duration=1.0, dt=0.01)


def test_sphere_reports_a_missing_field_by_name(monkeypatch):
    @dataclass
    class Partial:
        ball_position: object
        ball_velocity: object
        ball_orientation: object

    rows = 99
    partial = Partial(np.zeros((rows, 3)), np.zeros((rows, 3)), np.tile([1.0, 0, 0, 0], (rows, 1)))
    monkeypatch.setattr(sphere, "_sphere", _FakeSphereModule(partial))
    with pytest.raises(ContractError, match=r"missing \['ball_angular_velocity', 'turntable_angle'\]"):
        sphere.simulate_sphere(duration=1.0, dt=0.01)


def test_the_student_builds_the_state_not_the_adapter(monkeypatch):
    """The adapter hands over validated plain floats and nothing more.

    Passing arrays would silently choose a dtype on the student's behalf,
    which is the decision this split exists to leave with them.
    """
    fake = _FakeSphereModule(_sphere_history(99))
    monkeypatch.setattr(sphere, "_sphere", fake)
    sphere.simulate_sphere(position0=[1.0, 2.0, 3.0], orientation0=[1.0, 0.0, 0.0, 0.0], duration=1.0, dt=0.01)

    assert len(fake.factory_calls) == 1, "the adapter must call the state factory exactly once"
    position, _velocity, orientation, _omega, _angle = fake.factory_calls[0]
    assert position == [1.0, 2.0, 3.0]
    assert len(orientation) == 4
    for component in (*position, *orientation):
        assert type(component) is float, "the factory must receive plain floats, not numpy scalars"


def test_params_reach_the_student_as_a_plain_float(monkeypatch):
    """Radius is a model parameter, so it goes through SphereParams, not the state."""
    fake = _FakeSphereModule(_sphere_history(99))
    monkeypatch.setattr(sphere, "_sphere", fake)
    result = sphere.simulate_sphere(duration=1.0, dt=0.01, ball_radius=0.25, turntable_thickness=0.1)

    assert fake.params_calls == [
        {
            "ball_radius": 0.25,
            "ball_mass": 0.024,
            "turntable_radius": 0.32,
            "turntable_thickness": 0.1,
            "turntable_angular_velocity": 9.6,
        }
    ], "parameters go by keyword, so inserting one cannot shift the others"
    for value in fake.params_calls[0].values():
        assert type(value) is float, "the factory must choose its own array type"
    assert result["meta"]["ball_radius"] == 0.25, "the renderer draws the size the model ran with"
    assert "ball_radius" not in result, "a parameter is not part of the trajectory"


def test_turntable_position_is_read_from_the_students_property(monkeypatch):
    """The renderer must not recompute a geometry the simulation defines."""
    fake = _FakeSphereModule(_sphere_history(99))
    monkeypatch.setattr(sphere, "_sphere", fake)
    result = sphere.simulate_sphere(duration=1.0, dt=0.01, turntable_thickness=0.2)

    assert result["meta"]["turntable_position"] == [0.0, 0.0, -0.1]


def test_a_turntable_may_spin_either_way_or_not_at_all(monkeypatch):
    """Angular velocity is signed, unlike the lengths."""
    fake = _FakeSphereModule(_sphere_history(99))
    monkeypatch.setattr(sphere, "_sphere", fake)
    for spin in (-2.0, 0.0, 2.0):
        sphere.simulate_sphere(duration=1.0, dt=0.01, turntable_angular_velocity=spin)
        assert fake.params_calls[-1]["turntable_angular_velocity"] == spin


@pytest.mark.parametrize("name", ["ball_radius", "ball_mass", "turntable_radius", "turntable_thickness"])
@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_sphere_rejects_a_nonphysical_magnitude(name, bad):
    with pytest.raises(ContractError, match=f"{name} must be"):
        sphere.simulate_sphere(duration=1.0, dt=0.01, **{name: bad})


def test_a_missing_params_factory_explains_what_to_write(monkeypatch):
    class NoParams(_FakeSphereModule):
        def entry_point(self, name):
            if name == sphere.PARAMS_FACTORY:
                raise AttributeError("sphere_on_turntable.py must define `SphereParams`; found []")
            return super().entry_point(name)

    monkeypatch.setattr(sphere, "_sphere", NoParams(_sphere_history(99)))
    with pytest.raises(ContractError, match=sphere.PARAMS_FACTORY):
        sphere.simulate_sphere(duration=1.0, dt=0.01)


def test_a_missing_state_factory_explains_what_to_write(monkeypatch):
    class NoFactory(_FakeSphereModule):
        def entry_point(self, name):
            if name == sphere.STATE_FACTORY:
                raise AttributeError(f"sphere_on_turntable.py must define `{name}`; found []")
            return self.run

    monkeypatch.setattr(sphere, "_sphere", NoFactory(_sphere_history(99)))
    with pytest.raises(ContractError, match=sphere.STATE_FACTORY):
        sphere.simulate_sphere(duration=1.0, dt=0.01)


def test_no_javascript_physics_model_exists():
    """The frontend must marshal data, never compute forces."""
    banned = ("spring", "spring_constant", "massdynamics", "eulerstep", "integrate(")
    offenders = []
    for path in FRONTEND_SRC.rglob("*.ts"):
        lowered = path.read_text().lower()
        for term in banned:
            if term in lowered:
                offenders.append(f"{path.relative_to(REPO)}: {term}")
    assert not offenders, f"frontend appears to reimplement physics: {offenders}"


@pytest.mark.skipif(
    not (REPO / "viewer/frontend/public/models/oscillator.onnx").exists(),
    reason="run viewer/export_model.py to build the browser artifact",
)
def test_exported_model_matches_the_jax_simulator(module):
    """The browser path must agree with local JAX to the documented tolerance."""
    ort = pytest.importorskip("onnxruntime")
    import jax
    import jax.numpy as jnp

    session = ort.InferenceSession(
        str(REPO / "viewer/frontend/public/models/oscillator.onnx"),
        providers=["CPUExecutionProvider"],
    )
    names = [i.name for i in session.get_inputs()]
    x0 = np.array([1.0, 0.5, -0.25], np.float64)
    v0 = np.array([0.0, 0.3, 0.0], np.float64)
    times = np.arange(0.0, 10.0, 0.01, dtype=np.float64)

    got = session.run(None, dict(zip(names, [x0, v0, times], strict=True)))
    with jax.enable_x64(True):
        want = module.run_simulation(module.update, {"x": jnp.asarray(x0), "v": jnp.asarray(v0)}, jnp.asarray(times))

    # Output order, not output names: loop_out_1 is positions. Pinned here.
    assert np.abs(got[0] - np.asarray(want["x"])).max() < 1e-12
    assert np.abs(got[1] - np.asarray(want["v"])).max() < 1e-12
