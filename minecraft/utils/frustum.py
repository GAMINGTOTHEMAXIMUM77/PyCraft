"""View frustum culling for chunk rendering optimization.

Optimized with pre-computed plane normals for fast AABB tests.
"""
import numpy as np
from minecraft.utils.constants import CHUNK_SIZE

_PADDING = 4.0


class Frustum:
    """Extracts frustum planes from a VP matrix and tests AABB visibility."""

    __slots__ = ('planes', '_plane_normals', '_plane_d')

    def __init__(self):
        self.planes = np.zeros((6, 4), dtype=np.float64)
        self._plane_normals = np.zeros((6, 3), dtype=np.float64)
        self._plane_d = np.zeros(6, dtype=np.float64)

    def update(self, vp_matrix):
        """Extract 6 frustum planes from the View-Projection matrix."""
        m = np.asarray(vp_matrix, dtype=np.float64)

        self.planes[0] = m[3] + m[0]  # Left
        self.planes[1] = m[3] - m[0]  # Right
        self.planes[2] = m[3] + m[1]  # Bottom
        self.planes[3] = m[3] - m[1]  # Top
        self.planes[4] = m[3] + m[2]  # Near
        self.planes[5] = m[3] - m[2]  # Far

        # Normalize and cache components
        for i in range(6):
            length = np.linalg.norm(self.planes[i, :3])
            if length > 1e-10:
                self.planes[i] /= length
            self._plane_normals[i] = self.planes[i, :3]
            self._plane_d[i] = self.planes[i, 3]

    def is_chunk_visible(self, cx, cz):
        """Test if a chunk's AABB is inside or intersecting the frustum."""
        min_x = cx * CHUNK_SIZE - _PADDING
        max_x = (cx + 1) * CHUNK_SIZE + _PADDING
        min_y = -_PADDING
        max_y = CHUNK_SIZE + _PADDING
        min_z = cz * CHUNK_SIZE - _PADDING
        max_z = (cz + 1) * CHUNK_SIZE + _PADDING

        normals = self._plane_normals
        d = self._plane_d

        for i in range(6):
            a, b, c = normals[i, 0], normals[i, 1], normals[i, 2]
            px = max_x if a >= 0 else min_x
            py = max_y if b >= 0 else min_y
            pz = max_z if c >= 0 else min_z

            if a * px + b * py + c * pz + d[i] < 0:
                return False

        return True
