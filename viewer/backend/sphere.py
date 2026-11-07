"""Interface for the future rigid-sphere model. NOT IMPLEMENTED BY DESIGN.

The viewer owns the rendering; the student owns the dynamics. This file defines
the shape of the trajectory the sphere view expects so that implementing it is
a drop-in. It deliberately contains no rotational dynamics and generates no
synthetic motion.

Conventions (see docs/simulation_viewer_contract.md §7):
  - world frame right-handed, +x right, +y up, +z toward viewer
  - quaternion ordering [w, x, y, z], unit norm
  - active rotation, body frame -> world frame
  - angular velocity in the BODY frame, rad/s
"""

from typing import Protocol

import numpy as np


class SphereTrajectory(Protocol):
    """Plain-array result the sphere view can render."""

    times: np.ndarray  # (N,)    seconds, strictly increasing
    positions: np.ndarray  # (N, 3) metres
    velocities: np.ndarray  # (N, 3) metres/second
    orientations: np.ndarray  # (N, 4) unit quaternion [w, x, y, z]
    angular_velocities: np.ndarray  # (N, 3) rad/s, body frame


def simulate_sphere(
    position0: np.ndarray,
    velocity0: np.ndarray,
    orientation0: np.ndarray,
    angular_velocity0: np.ndarray,
    duration: float,
    dt: float,
) -> SphereTrajectory:
    """Integrate rigid-sphere translation and rotation.

    STUDENT-OWNED. Implement this in JAX when you reach rigid-body dynamics.

    Args:
        position0: (3,) metres.
        velocity0: (3,) metres/second.
        orientation0: (4,) unit quaternion [w, x, y, z], body -> world.
        angular_velocity0: (3,) rad/s in the body frame.
        duration: seconds.
        dt: integration timestep in seconds.

    Returns:
        An object satisfying `SphereTrajectory`, with every array of length N
        and `times` strictly increasing.
    """
    raise NotImplementedError(
        "Rigid-sphere dynamics are student-owned. Implement this in JAX and "
        "return arrays matching the SphereTrajectory protocol; the viewer will "
        "render it without further changes. See docs/simulation_viewer_contract.md §7."
    )
