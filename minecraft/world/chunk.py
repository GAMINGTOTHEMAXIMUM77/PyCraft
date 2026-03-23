"""Chunk data structure and greedy meshing with texture UV support.

Optimized with numpy vectorization for fast face mask computation.
"""
import numpy as np
from minecraft.utils.constants import CHUNK_SIZE, AIR, WATER, LEAVES
from minecraft.world.block import is_transparent
from minecraft.rendering.textures import get_tex_id

# Pre-compute transparency lookup table for all block IDs (0-255)
_TRANSPARENT_LUT = np.zeros(256, dtype=np.bool_)
for _bid in range(256):
    _TRANSPARENT_LUT[_bid] = is_transparent(_bid)


class Chunk:
    """A 16x16x16 voxel chunk at chunk coordinates (cx, cz).

    Vertex format: [x, y, z, u, v, tex_id, nx, ny, nz] - 9 floats per vertex.
    Two separate meshes: solid blocks and water blocks.
    """

    def __init__(self, cx=0, cz=0):
        self.cx = cx
        self.cz = cz
        self.blocks = np.zeros(
            (CHUNK_SIZE, CHUNK_SIZE, CHUNK_SIZE), dtype=np.uint8
        )
        self.original_blocks = None
        self.modified = False
        self.mesh_vertices = None
        self.water_vertices = None
        self.mesh_dirty = True
        self.gpu_buffer = None
        self.gpu_vertex_count = 0
        self.water_gpu_buffer = None
        self.water_vertex_count = 0
        self.neighbors = {}

    def snapshot_original(self):
        self.original_blocks = self.blocks.copy()

    def get_block(self, x, y, z):
        if 0 <= x < CHUNK_SIZE and 0 <= y < CHUNK_SIZE and 0 <= z < CHUNK_SIZE:
            return int(self.blocks[x, y, z])
        return AIR

    def set_block(self, x, y, z, block_id):
        if 0 <= x < CHUNK_SIZE and 0 <= y < CHUNK_SIZE and 0 <= z < CHUNK_SIZE:
            self.blocks[x, y, z] = block_id
            self.mesh_dirty = True
            self.modified = True

    def _get_neighbor_block(self, x, y, z):
        if 0 <= x < CHUNK_SIZE and 0 <= y < CHUNK_SIZE and 0 <= z < CHUNK_SIZE:
            return int(self.blocks[x, y, z])
        if y < 0 or y >= CHUNK_SIZE:
            return AIR
        dx, dz = 0, 0
        nx, nz = x, z
        if x < 0:
            dx = -1
            nx = x + CHUNK_SIZE
        elif x >= CHUNK_SIZE:
            dx = 1
            nx = x - CHUNK_SIZE
        if z < 0:
            dz = -1
            nz = z + CHUNK_SIZE
        elif z >= CHUNK_SIZE:
            dz = 1
            nz = z - CHUNK_SIZE
        neighbor = self.neighbors.get((dx, dz))
        if neighbor is not None:
            return neighbor.get_block(nx, y, nz)
        return AIR

    def _get_neighbor_slice(self, axis, direction, d):
        """Get a CHUNK_SIZE x CHUNK_SIZE slice of neighbor block IDs.
        
        For internal slices, returns the adjacent slice from self.blocks.
        For boundary slices, fetches from neighbor chunks.
        """
        S = CHUNK_SIZE
        nd = d + direction
        
        if 0 <= nd < S:
            # Internal - just index the blocks array
            if axis == 0:
                return self.blocks[nd, :, :].copy()
            elif axis == 1:
                return self.blocks[:, nd, :].copy()
            else:
                return self.blocks[:, :, nd].copy()
        
        # Boundary - need neighbor chunk data
        result = np.zeros((S, S), dtype=np.uint8)
        
        if axis == 0:
            # x boundary
            dx = direction
            nb = self.neighbors.get((dx, 0))
            if nb is not None:
                nx = 0 if direction == 1 else S - 1
                result[:, :] = nb.blocks[nx, :, :]
            # else stays AIR (0)
            return result
        elif axis == 1:
            # y boundary - always AIR (above/below chunk)
            return result
        else:
            # z boundary
            dz = direction
            nb = self.neighbors.get((0, dz))
            if nb is not None:
                nz = 0 if direction == 1 else S - 1
                result[:, :] = nb.blocks[:, :, nz]
            return result

    def build_mesh(self):
        """Generate mesh using greedy meshing with numpy-accelerated face detection."""
        solid_verts = []
        water_verts = []
        world_ox = self.cx * CHUNK_SIZE
        world_oz = self.cz * CHUNK_SIZE

        for axis in range(3):
            for direction in [-1, 1]:
                self._greedy_mesh_face_fast(
                    axis, direction, solid_verts, water_verts,
                    world_ox, world_oz
                )

        if solid_verts:
            self.mesh_vertices = np.array(solid_verts, dtype=np.float32)
        else:
            self.mesh_vertices = np.zeros((0, 9), dtype=np.float32)

        if water_verts:
            self.water_vertices = np.array(water_verts, dtype=np.float32)
        else:
            self.water_vertices = np.zeros((0, 9), dtype=np.float32)

        self.mesh_dirty = False
        return self.mesh_vertices

    def _greedy_mesh_face_fast(self, axis, direction, solid_verts, water_verts,
                                world_ox, world_oz):
        """Greedy meshing with numpy-vectorized face mask computation.
        
        Leaves are rendered with the SOLID pipeline (alpha test via discard).
        Only water uses the transparent/water pipeline.
        """
        S = CHUNK_SIZE
        u_axis = (axis + 1) % 3
        v_axis = (axis + 2) % 3

        normal = [0.0, 0.0, 0.0]
        normal[axis] = float(direction)

        blocks = self.blocks

        for d in range(S):
            # Get the current slice of blocks for this layer
            if axis == 0:
                current_slice = blocks[d, :, :]  # shape (S, S) indexed by (u=y, v=z)
            elif axis == 1:
                current_slice = blocks[:, d, :]  # shape (S, S) indexed by (u=x, v=z)
            else:
                current_slice = blocks[:, :, d]  # shape (S, S) indexed by (u=x, v=y)

            # Get neighbor slice
            neighbor_slice = self._get_neighbor_slice(axis, direction, d)

            # Vectorized face visibility computation
            is_air_current = (current_slice == AIR)
            is_water_current = (current_slice == WATER)
            is_leaves_current = (current_slice == LEAVES)
            
            neighbor_transparent = _TRANSPARENT_LUT[neighbor_slice]
            is_air_neighbor = (neighbor_slice == AIR)
            is_water_neighbor = (neighbor_slice == WATER)
            is_leaves_neighbor = (neighbor_slice == LEAVES)

            # Solid blocks (not air, not water, not leaves): show face if neighbor is transparent
            solid_block_mask = ~is_air_current & ~is_water_current & ~is_leaves_current
            solid_mask_2d = np.where(solid_block_mask & neighbor_transparent, current_slice, 0).astype(np.int32)

            # Leaves: render with SOLID pipeline (alpha test), show face if neighbor is air or water
            # (but NOT if neighbor is also leaves - avoid internal faces)
            leaves_visible = is_leaves_current & (is_air_neighbor | is_water_neighbor | (~is_leaves_neighbor & neighbor_transparent))
            leaves_mask_2d = np.where(leaves_visible, current_slice, 0).astype(np.int32)
            
            # Merge leaves into solid mask (leaves use solid pipeline for proper depth writing)
            # Where leaves_mask_2d is nonzero, overwrite solid_mask_2d
            combined_solid = np.where(leaves_mask_2d != 0, leaves_mask_2d, solid_mask_2d)

            # Water: only show face if neighbor is air
            water_visible = is_water_current & is_air_neighbor
            water_mask_2d = np.where(water_visible, current_slice, 0).astype(np.int32)

            # Greedy mesh each mask
            if np.any(combined_solid):
                self._greedy_mesh_mask(
                    combined_solid, axis, direction, d, u_axis, v_axis,
                    normal, solid_verts, world_ox, world_oz
                )
            if np.any(water_mask_2d):
                self._greedy_mesh_mask(
                    water_mask_2d, axis, direction, d, u_axis, v_axis,
                    normal, water_verts, world_ox, world_oz
                )

    def _greedy_mesh_mask(self, mask, axis, direction, d, u_axis, v_axis,
                          normal, vertices, world_ox, world_oz):
        """Greedy mesh a 2D mask into vertices with UV coordinates."""
        S = CHUNK_SIZE
        visited = np.zeros((S, S), dtype=bool)

        for u in range(S):
            for v in range(S):
                if mask[u, v] == 0 or visited[u, v]:
                    continue

                block_id = mask[u, v]

                w = 1
                while (v + w < S and mask[u, v + w] == block_id
                       and not visited[u, v + w]):
                    w += 1

                h = 1
                done = False
                while u + h < S and not done:
                    for k in range(w):
                        if (mask[u + h, v + k] != block_id
                                or visited[u + h, v + k]):
                            done = True
                            break
                    if not done:
                        h += 1

                for du in range(h):
                    for dv in range(w):
                        visited[u + du, v + dv] = True

                tex_id = get_tex_id(block_id, axis, direction)

                face_offset = 1.0 if direction == 1 else 0.0
                wo = [float(world_ox), 0.0, float(world_oz)]

                corners = []
                uvs = []
                for cu, cv in [(0, 0), (1, 0), (1, 1), (0, 1)]:
                    p = [0.0, 0.0, 0.0]
                    p[axis] = float(d) + face_offset
                    p[u_axis] = float(u + cu * h)
                    p[v_axis] = float(v + cv * w)
                    p[0] += wo[0]
                    p[2] += wo[2]
                    corners.append(p)
                    if axis == 1:
                        uvs.append((float(cu * h), float(cv * w)))
                    elif u_axis == 1:
                        uvs.append((float(cv * w),
                                    float(h) - float(cu * h)))
                    else:
                        uvs.append((float(cu * h),
                                    float(w) - float(cv * w)))

                if direction == 1:
                    indices = [0, 1, 2, 0, 2, 3]
                else:
                    indices = [0, 2, 1, 0, 3, 2]

                for idx in indices:
                    p = corners[idx]
                    uv = uvs[idx]
                    vertices.append([
                        p[0], p[1], p[2],
                        uv[0], uv[1], tex_id,
                        normal[0], normal[1], normal[2]
                    ])
