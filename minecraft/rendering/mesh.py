"""Mesh data structures."""
import numpy as np


class Mesh:
    """Holds vertex data for GPU upload.

    Vertex format: [x, y, z, r, g, b, nx, ny, nz] - 9 floats per vertex.
    """

    def __init__(self, vertices=None):
        if vertices is not None:
            self.vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        else:
            self.vertices = np.zeros((0, 9), dtype=np.float32)

    @property
    def vertex_count(self):
        return self.vertices.shape[0] if len(self.vertices.shape) == 2 else 0

    @property
    def byte_size(self):
        return self.vertices.nbytes

    def get_flat_data(self):
        return self.vertices.flatten().tobytes()


def create_crosshair_vertices(width, height, size=15, thickness=2):
    """Create crosshair overlay vertices in NDC space."""
    sx = thickness / width
    sy = thickness / height
    lx = size / width
    ly = size / height

    verts = []
    verts.extend([
        -lx, -sy, 1.0, 1.0, 1.0,
         lx, -sy, 1.0, 1.0, 1.0,
         lx,  sy, 1.0, 1.0, 1.0,
        -lx, -sy, 1.0, 1.0, 1.0,
         lx,  sy, 1.0, 1.0, 1.0,
        -lx,  sy, 1.0, 1.0, 1.0,
    ])
    verts.extend([
        -sx, -ly, 1.0, 1.0, 1.0,
         sx, -ly, 1.0, 1.0, 1.0,
         sx,  ly, 1.0, 1.0, 1.0,
        -sx, -ly, 1.0, 1.0, 1.0,
         sx,  ly, 1.0, 1.0, 1.0,
        -sx,  ly, 1.0, 1.0, 1.0,
    ])
    return np.array(verts, dtype=np.float32)


def create_highlight_vertices(x, y, z):
    """Create wireframe highlight box around block at (x,y,z).

    Renders 12 edges as thin quads for a clear wireframe effect.
    Uses white color for visibility against all backgrounds.
    Returns vertices [x,y,z, r,g,b, nx,ny,nz].
    """
    e = 0.003  # expansion to avoid z-fighting
    t = 0.02   # line thickness
    x0, y0, z0 = x - e, y - e, z - e
    x1, y1, z1 = x + 1 + e, y + 1 + e, z + 1 + e

    verts = []
    r, g, b = 0.05, 0.05, 0.05  # near-black for contrast

    def quad(p0, p1, p2, p3, n):
        """Add two triangles for a quad."""
        for p in [p0, p1, p2, p0, p2, p3]:
            verts.extend([p[0], p[1], p[2], r, g, b, n[0], n[1], n[2]])

    # 12 edges of the cube as thin rectangular strips

    # 4 edges along Y axis (vertical)
    for ex, ez in [(x0, z0), (x1, z0), (x0, z1), (x1, z1)]:
        quad(
            (ex - t, y0, ez - t), (ex + t, y0, ez - t),
            (ex + t, y1, ez - t), (ex - t, y1, ez - t),
            (0, 0, -1)
        )
        quad(
            (ex - t, y0, ez + t), (ex + t, y0, ez + t),
            (ex + t, y1, ez + t), (ex - t, y1, ez + t),
            (0, 0, 1)
        )

    # 4 edges along X axis (horizontal, bottom and top)
    for ey, ez in [(y0, z0), (y1, z0), (y0, z1), (y1, z1)]:
        quad(
            (x0, ey - t, ez - t), (x1, ey - t, ez - t),
            (x1, ey + t, ez - t), (x0, ey + t, ez - t),
            (0, 0, -1)
        )
        quad(
            (x0, ey - t, ez + t), (x1, ey - t, ez + t),
            (x1, ey + t, ez + t), (x0, ey + t, ez + t),
            (0, 0, 1)
        )

    # 4 edges along Z axis (horizontal, bottom and top)
    for ex, ey in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]:
        quad(
            (ex - t, ey - t, z0), (ex + t, ey - t, z0),
            (ex + t, ey + t, z0), (ex - t, ey + t, z0),
            (0, 0, -1)
        )
        quad(
            (ex - t, ey - t, z1), (ex + t, ey - t, z1),
            (ex + t, ey + t, z1), (ex - t, ey + t, z1),
            (0, 0, 1)
        )

    return np.array(verts, dtype=np.float32)
