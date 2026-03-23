"""Procedural terrain generation using simplex noise with biomes and trees.

Optimized with cached noise lookups and vectorized terrain fill.
"""
import numpy as np
from opensimplex import OpenSimplex
from minecraft.utils.constants import (
    CHUNK_SIZE, AIR, GRASS, DIRT, STONE, SAND, WATER, WOOD, LEAVES, SEA_LEVEL,
)
from minecraft.world.biomes import get_blended_height_params, DESERT

# Global noise generators with fixed seeds
_noise = OpenSimplex(seed=42)
_noise2 = OpenSimplex(seed=99)
_tree_noise = OpenSimplex(seed=777)

NOISE_SCALE_2 = 0.05

# Tree parameters
TREE_NOISE_SCALE = 0.8
TREE_THRESHOLD = 0.72
TREE_MIN_HEIGHT = 4
TREE_MAX_HEIGHT = 5
TREE_CANOPY_RADIUS = 2
TREE_CANOPY_HEIGHT = 2

# Cache for noise values to avoid recomputation
_height_cache = {}
_CACHE_MAX_SIZE = 50000


def _get_height(world_x, world_z, base_height, amplitude, noise_scale):
    """Get terrain height at a world (x, z) coordinate using layered noise."""
    # Check cache
    cache_key = (world_x, world_z)
    cached = _height_cache.get(cache_key)
    if cached is not None:
        n1, n2_val = cached
    else:
        n1 = _noise.noise2(world_x * noise_scale, world_z * noise_scale)
        n2_val = _noise2.noise2(world_x * NOISE_SCALE_2, world_z * NOISE_SCALE_2) * 0.5
        # Manage cache size
        if len(_height_cache) > _CACHE_MAX_SIZE:
            _height_cache.clear()
        _height_cache[cache_key] = (n1, n2_val)
    
    combined = (n1 + n2_val) / 1.5
    height = int(base_height + combined * amplitude)
    return max(1, min(height, CHUNK_SIZE - 1))


def _should_place_tree(world_x, world_z):
    n = _tree_noise.noise2(world_x * TREE_NOISE_SCALE, world_z * TREE_NOISE_SCALE)
    return n > TREE_THRESHOLD


def _get_tree_height(world_x, world_z):
    n = abs(_tree_noise.noise2(world_x * 0.3 + 100, world_z * 0.3 + 100))
    return TREE_MIN_HEIGHT + int(n * (TREE_MAX_HEIGHT - TREE_MIN_HEIGHT + 1))


def generate_chunk_terrain(blocks, cx, cz):
    """Fill a chunk's block array based on its chunk coordinates.

    Uses biome system for varied terrain, water, and tree generation.
    """
    blocks[:] = AIR

    ox = cx * CHUNK_SIZE
    oz = cz * CHUNK_SIZE
    S = CHUNK_SIZE

    # First pass: generate terrain using vectorized column fill
    height_map = np.zeros((S, S), dtype=np.int32)
    biome_map = [[None] * S for _ in range(S)]

    for lx in range(S):
        wx = ox + lx
        for lz in range(S):
            wz = oz + lz

            base_height, amplitude, noise_scale, biome = get_blended_height_params(wx, wz)
            height = _get_height(wx, wz, base_height, amplitude, noise_scale)
            height_map[lx, lz] = height
            biome_map[lx][lz] = biome

            # Vectorized column fill
            if height >= 0:
                # Stone layer (bottom to height - subsurface_depth)
                stone_top = max(0, height - biome.subsurface_depth)
                if stone_top > 0:
                    blocks[lx, 0:stone_top, lz] = STONE
                
                # Subsurface layer
                sub_bottom = stone_top
                sub_top = height  # exclusive of surface
                if sub_top > sub_bottom:
                    blocks[lx, sub_bottom:sub_top, lz] = biome.subsurface_block
                
                # Surface block
                if height < SEA_LEVEL:
                    blocks[lx, height, lz] = biome.subsurface_block
                else:
                    blocks[lx, height, lz] = biome.surface_block
                
                # Water above terrain up to sea level
                if height < SEA_LEVEL:
                    blocks[lx, height + 1:SEA_LEVEL + 1, lz] = WATER

    # Second pass: place trees
    for lx in range(S):
        wx = ox + lx
        for lz in range(S):
            wz = oz + lz
            biome = biome_map[lx][lz]
            height = height_map[lx, lz]

            if biome is DESERT:
                continue
            if height <= SEA_LEVEL:
                continue
            surface = blocks[lx, height, lz]
            if surface != GRASS:
                continue

            if not _should_place_tree(wx, wz):
                continue

            tree_h = _get_tree_height(wx, wz)

            if height + tree_h + TREE_CANOPY_HEIGHT >= S:
                continue

            # Place trunk
            blocks[lx, height + 1:height + tree_h + 1, lz] = WOOD

            # Place canopy
            canopy_base = height + tree_h - 1
            for dy in range(TREE_CANOPY_HEIGHT + 1):
                cy = canopy_base + dy
                if cy < 0 or cy >= S:
                    continue
                radius = TREE_CANOPY_RADIUS if dy <= 1 else TREE_CANOPY_RADIUS - 1

                for dx in range(-radius, radius + 1):
                    for dz_off in range(-radius, radius + 1):
                        if abs(dx) == radius and abs(dz_off) == radius:
                            continue
                        nlx = lx + dx
                        nlz = lz + dz_off
                        if 0 <= nlx < S and 0 <= nlz < S:
                            if blocks[nlx, cy, nlz] == AIR:
                                blocks[nlx, cy, nlz] = LEAVES
