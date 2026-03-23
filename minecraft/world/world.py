"""World manager - handles multiple chunks, loading/unloading, threading, save/load.

Optimized: uses all CPU cores for chunk generation and mesh building.
"""
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from minecraft.utils.constants import CHUNK_SIZE, RENDER_DISTANCE, AIR
from minecraft.world.chunk import Chunk
from minecraft.world.world_gen import generate_chunk_terrain
from minecraft.utils.save_load import apply_modifications

# Use a good number of workers based on available cores
_NUM_WORKERS = min(max(os.cpu_count() or 4, 4), 16)


class World:
    """Manages a dictionary of chunks keyed by (cx, cz)."""

    def __init__(self, save_data=None):
        self.chunks = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=_NUM_WORKERS)
        self._pending = set()
        self._ready_queue = []
        self._ready_lock = threading.Lock()
        self._dirty_set = set()
        self._saved_modifications = {}
        if save_data and "modified_chunks" in save_data:
            for key_str, mods in save_data["modified_chunks"].items():
                cx, cz = map(int, key_str.split(","))
                self._saved_modifications[(cx, cz)] = mods

    def get_chunk(self, cx, cz):
        return self.chunks.get((cx, cz))

    def get_block(self, wx, wy, wz):
        cx = wx >> 4 if wx >= 0 else ~(~wx >> 4)
        cz = wz >> 4 if wz >= 0 else ~(~wz >> 4)
        lx = wx - cx * CHUNK_SIZE
        ly = wy
        lz = wz - cz * CHUNK_SIZE
        chunk = self.chunks.get((cx, cz))
        if chunk is None:
            return AIR
        return chunk.get_block(lx, ly, lz)

    def set_block(self, wx, wy, wz, block_id):
        cx = wx >> 4 if wx >= 0 else ~(~wx >> 4)
        cz = wz >> 4 if wz >= 0 else ~(~wz >> 4)
        lx = wx - cx * CHUNK_SIZE
        ly = wy
        lz = wz - cz * CHUNK_SIZE
        chunk = self.chunks.get((cx, cz))
        if chunk is None:
            return None
        chunk.set_block(lx, ly, lz, block_id)
        affected = [(cx, cz)]
        if lx == 0:
            affected.append((cx - 1, cz))
        if lx == CHUNK_SIZE - 1:
            affected.append((cx + 1, cz))
        if lz == 0:
            affected.append((cx, cz - 1))
        if lz == CHUNK_SIZE - 1:
            affected.append((cx, cz + 1))
        for acx, acz in affected[1:]:
            ac = self.chunks.get((acx, acz))
            if ac:
                ac.mesh_dirty = True
                self._dirty_set.add((acx, acz))
        return affected

    def _world_to_chunk(self, wx, wz):
        cx = wx >> 4 if wx >= 0 else ~(~wx >> 4)
        cz = wz >> 4 if wz >= 0 else ~(~wz >> 4)
        return cx, cz

    def update(self, player_pos):
        pcx, pcz = self._world_to_chunk(int(player_pos[0]), int(player_pos[2]))
        rd = RENDER_DISTANCE

        with self._ready_lock:
            for cx, cz, chunk in self._ready_queue:
                if (cx, cz) not in self.chunks:
                    self.chunks[(cx, cz)] = chunk
                    self._update_neighbors(cx, cz)
                self._pending.discard((cx, cz))
            self._ready_queue.clear()

        needed = set()
        for dx in range(-rd, rd + 1):
            for dz in range(-rd, rd + 1):
                needed.add((pcx + dx, pcz + dz))

        for key in needed:
            if key not in self.chunks and key not in self._pending:
                self._pending.add(key)
                self._executor.submit(self._generate_chunk, key[0], key[1])

        to_remove = []
        for key in list(self.chunks.keys()):
            if abs(key[0] - pcx) > rd + 1 or abs(key[1] - pcz) > rd + 1:
                to_remove.append(key)
        for key in to_remove:
            chunk = self.chunks.pop(key, None)
            if chunk:
                for (dx, dz), nb in list(chunk.neighbors.items()):
                    nb.neighbors.pop((-dx, -dz), None)
                chunk.neighbors.clear()

    def _generate_chunk(self, cx, cz):
        chunk = Chunk(cx, cz)
        generate_chunk_terrain(chunk.blocks, cx, cz)
        chunk.snapshot_original()

        mods = self._saved_modifications.get((cx, cz))
        if mods:
            apply_modifications(chunk, mods)
            chunk.modified = True

        chunk.mesh_dirty = True
        with self._ready_lock:
            self._ready_queue.append((cx, cz, chunk))
            self._dirty_set.add((cx, cz))

    def _update_neighbors(self, cx, cz):
        chunk = self.chunks.get((cx, cz))
        if not chunk:
            return
        for dx, dz in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nb = self.chunks.get((cx + dx, cz + dz))
            if nb:
                chunk.neighbors[(dx, dz)] = nb
                nb.neighbors[(-dx, -dz)] = chunk
                nb.mesh_dirty = True
                self._dirty_set.add((cx + dx, cz + dz))
        chunk.mesh_dirty = True
        self._dirty_set.add((cx, cz))

    def mark_dirty(self, cx, cz):
        chunk = self.chunks.get((cx, cz))
        if chunk:
            chunk.mesh_dirty = True
            self._dirty_set.add((cx, cz))

    def get_dirty_chunks(self):
        result = []
        to_remove = []
        for key in list(self._dirty_set):
            chunk = self.chunks.get(key)
            if chunk and chunk.mesh_dirty:
                result.append(chunk)
            else:
                to_remove.append(key)
        for key in to_remove:
            self._dirty_set.discard(key)
        return result

    def get_loaded_chunks(self):
        return list(self.chunks.values())
