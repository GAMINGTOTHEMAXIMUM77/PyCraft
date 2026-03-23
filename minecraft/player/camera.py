"""First-person camera with mouse look."""
import math
import numpy as np
from minecraft.utils.constants import (
    FOV_RAD, NEAR_PLANE, FAR_PLANE, ASPECT_RATIO, MOUSE_SENSITIVITY
)
from minecraft.utils.math_helpers import look_at, perspective


class Camera:
    """First-person camera."""

    def __init__(self, position=None):
        self.position = np.array(
            position if position else [8.0, 12.0, 8.0], dtype=np.float64
        )
        self.yaw = -math.pi / 2  # looking along -Z
        self.pitch = -0.4  # slightly looking down

        self._projection = perspective(FOV_RAD, ASPECT_RATIO, NEAR_PLANE, FAR_PLANE)

    @property
    def front(self):
        """Forward direction vector."""
        fx = math.cos(self.yaw) * math.cos(self.pitch)
        fy = math.sin(self.pitch)
        fz = math.sin(self.yaw) * math.cos(self.pitch)
        f = np.array([fx, fy, fz], dtype=np.float64)
        n = np.linalg.norm(f)
        return f / n if n > 1e-10 else f

    @property
    def right(self):
        """Right direction vector."""
        up = np.array([0.0, 1.0, 0.0])
        r = np.cross(self.front, up)
        n = np.linalg.norm(r)
        return r / n if n > 1e-10 else r

    def rotate(self, dx, dy):
        """Rotate camera by mouse delta."""
        self.yaw += dx * MOUSE_SENSITIVITY
        self.pitch -= dy * MOUSE_SENSITIVITY
        # Clamp pitch to avoid gimbal lock
        self.pitch = max(-math.pi / 2 + 0.01, min(math.pi / 2 - 0.01, self.pitch))

    def get_view_matrix(self):
        """Compute the view matrix."""
        target = self.position + self.front
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        return look_at(self.position, target, up)

    def get_projection_matrix(self):
        """Return the projection matrix."""
        return self._projection

    def get_vp_matrix(self):
        """Return View-Projection matrix."""
        return self._projection @ self.get_view_matrix()
