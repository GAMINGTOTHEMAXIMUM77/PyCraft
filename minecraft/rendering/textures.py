"""Procedural texture atlas generation."""
import numpy as np
from minecraft.utils.constants import (
    GRASS, DIRT, STONE, SAND, WATER, WOOD, LEAVES, COBBLESTONE,
)

# Texture atlas layout: horizontal strip, each texture 16x16 RGBA
# Index 0: grass_top
# Index 1: grass_side
# Index 2: dirt
# Index 3: stone
# Index 4: sand
# Index 5: water
# Index 6: wood_top (log cross-section)
# Index 7: wood_side (bark)
# Index 8: leaves
# Index 9: cobblestone
NUM_TEXTURES = 10
TEX_SIZE = 16

# Texture indices
TEX_GRASS_TOP = 0
TEX_GRASS_SIDE = 1
TEX_DIRT = 2
TEX_STONE = 3
TEX_SAND = 4
TEX_WATER = 5
TEX_WOOD_TOP = 6
TEX_WOOD_SIDE = 7
TEX_LEAVES = 8
TEX_COBBLESTONE = 9


def _hash_noise(x, y, seed=0):
    """Simple deterministic hash noise for texture generation."""
    n = x * 374761393 + y * 668265263 + seed * 1274126177
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    return (n & 0xFF) / 255.0  # 0-1


def _generate_grass_top():
    """Green grass top texture with variation."""
    img = np.zeros((TEX_SIZE, TEX_SIZE, 4), dtype=np.uint8)
    for y in range(TEX_SIZE):
        for x in range(TEX_SIZE):
            noise = _hash_noise(x, y, 42)
            r = int(70 + noise * 30)
            g = int(150 + noise * 50)
            b = int(50 + noise * 20)
            img[y, x] = [r, g, b, 255]
    return img


def _generate_grass_side():
    """Grass side: green top edge, brown bottom."""
    img = np.zeros((TEX_SIZE, TEX_SIZE, 4), dtype=np.uint8)
    for y in range(TEX_SIZE):
        for x in range(TEX_SIZE):
            noise = _hash_noise(x, y, 57)
            if y < 4:  # top green band
                r = int(70 + noise * 30)
                g = int(140 + noise * 40)
                b = int(50 + noise * 15)
            else:  # dirt portion
                r = int(130 + noise * 25)
                g = int(90 + noise * 15)
                b = int(55 + noise * 10)
            img[y, x] = [r, g, b, 255]
    return img


def _generate_dirt():
    """Brown dirt texture with variation."""
    img = np.zeros((TEX_SIZE, TEX_SIZE, 4), dtype=np.uint8)
    for y in range(TEX_SIZE):
        for x in range(TEX_SIZE):
            noise = _hash_noise(x, y, 73)
            r = int(130 + noise * 30)
            g = int(85 + noise * 20)
            b = int(50 + noise * 15)
            img[y, x] = [r, g, b, 255]
    return img


def _generate_stone():
    """Grey stone texture with specs."""
    img = np.zeros((TEX_SIZE, TEX_SIZE, 4), dtype=np.uint8)
    for y in range(TEX_SIZE):
        for x in range(TEX_SIZE):
            noise = _hash_noise(x, y, 91)
            base = int(115 + noise * 40)
            # Add occasional darker specs
            spec = _hash_noise(x, y, 200)
            if spec > 0.85:
                base = int(base * 0.7)
            img[y, x] = [base, base, base, 255]
    return img


def _generate_sand():
    """Tan/beige sand texture."""
    img = np.zeros((TEX_SIZE, TEX_SIZE, 4), dtype=np.uint8)
    for y in range(TEX_SIZE):
        for x in range(TEX_SIZE):
            noise = _hash_noise(x, y, 113)
            r = int(210 + noise * 20)
            g = int(195 + noise * 15)
            b = int(140 + noise * 20)
            img[y, x] = [r, g, b, 255]
    return img


def _generate_water():
    """Blue semi-transparent water texture."""
    img = np.zeros((TEX_SIZE, TEX_SIZE, 4), dtype=np.uint8)
    for y in range(TEX_SIZE):
        for x in range(TEX_SIZE):
            noise = _hash_noise(x, y, 137)
            r = int(30 + noise * 20)
            g = int(80 + noise * 30)
            b = int(180 + noise * 30)
            img[y, x] = [r, g, b, 178]  # alpha ~0.7
    return img


def _generate_wood_top():
    """Wood log cross-section (rings pattern)."""
    img = np.zeros((TEX_SIZE, TEX_SIZE, 4), dtype=np.uint8)
    cx, cy = TEX_SIZE // 2, TEX_SIZE // 2
    for y in range(TEX_SIZE):
        for x in range(TEX_SIZE):
            noise = _hash_noise(x, y, 151)
            dist = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
            ring = int(dist * 2) % 3
            if ring == 0:
                r, g, b = int(160 + noise * 20), int(120 + noise * 15), int(70 + noise * 10)
            elif ring == 1:
                r, g, b = int(140 + noise * 15), int(100 + noise * 10), int(55 + noise * 8)
            else:
                r, g, b = int(150 + noise * 18), int(110 + noise * 12), int(62 + noise * 9)
            img[y, x] = [r, g, b, 255]
    return img


def _generate_wood_side():
    """Wood bark texture with vertical grain."""
    img = np.zeros((TEX_SIZE, TEX_SIZE, 4), dtype=np.uint8)
    for y in range(TEX_SIZE):
        for x in range(TEX_SIZE):
            noise = _hash_noise(x, y, 163)
            # Vertical grain pattern
            grain = _hash_noise(x, y * 3, 170)
            stripe = (x + int(noise * 2)) % 4
            if stripe < 2:
                r = int(100 + grain * 25)
                g = int(70 + grain * 18)
                b = int(35 + grain * 12)
            else:
                r = int(85 + grain * 20)
                g = int(58 + grain * 15)
                b = int(28 + grain * 10)
            img[y, x] = [r, g, b, 255]
    return img


def _generate_leaves():
    """Green leaf texture with gaps."""
    img = np.zeros((TEX_SIZE, TEX_SIZE, 4), dtype=np.uint8)
    for y in range(TEX_SIZE):
        for x in range(TEX_SIZE):
            noise = _hash_noise(x, y, 179)
            gap = _hash_noise(x, y, 190)
            if gap > 0.85:
                # Small transparent gaps
                r, g, b, a = 20, 80, 15, 100
            else:
                r = int(30 + noise * 40)
                g = int(120 + noise * 60)
                b = int(20 + noise * 25)
                a = 240
            img[y, x] = [r, g, b, a]
    return img


def _generate_cobblestone():
    """Grey cobblestone texture with irregular patterns."""
    img = np.zeros((TEX_SIZE, TEX_SIZE, 4), dtype=np.uint8)
    for y in range(TEX_SIZE):
        for x in range(TEX_SIZE):
            noise = _hash_noise(x, y, 197)
            mortar = _hash_noise(x * 3, y * 3, 210)
            # Create stone-like pattern with mortar lines
            if mortar > 0.88:
                # Mortar/crack lines
                base = int(80 + noise * 20)
            else:
                base = int(105 + noise * 45)
                # Add color variation for stone patches
                patch = _hash_noise(x // 3, y // 3, 220)
                if patch > 0.6:
                    base = int(base * 0.85)
            img[y, x] = [base, int(base * 0.98), int(base * 0.95), 255]
    return img


def generate_texture_atlas():
    """Generate the full texture atlas as a numpy array.

    Returns:
        numpy array of shape (16, 160, 4) dtype uint8 (RGBA)
        Layout: 10 textures side by side, each 16x16
    """
    atlas = np.zeros((TEX_SIZE, TEX_SIZE * NUM_TEXTURES, 4), dtype=np.uint8)

    textures = [
        _generate_grass_top(),    # index 0
        _generate_grass_side(),   # index 1
        _generate_dirt(),         # index 2
        _generate_stone(),        # index 3
        _generate_sand(),         # index 4
        _generate_water(),        # index 5
        _generate_wood_top(),     # index 6
        _generate_wood_side(),    # index 7
        _generate_leaves(),       # index 8
        _generate_cobblestone(),  # index 9
    ]

    for i, tex in enumerate(textures):
        atlas[:, i * TEX_SIZE:(i + 1) * TEX_SIZE, :] = tex

    return atlas


def get_tex_id(block_id, axis, direction):
    """Get texture atlas index for a block face.

    Args:
        block_id: Block type ID
        axis: 0=X, 1=Y, 2=Z
        direction: -1 or 1

    Returns:
        Float texture index (0-9)
    """
    if block_id == GRASS:
        if axis == 1 and direction == 1:
            return float(TEX_GRASS_TOP)    # top face
        elif axis == 1 and direction == -1:
            return float(TEX_DIRT)          # bottom face
        else:
            return float(TEX_GRASS_SIDE)    # side faces
    elif block_id == DIRT:
        return float(TEX_DIRT)
    elif block_id == STONE:
        return float(TEX_STONE)
    elif block_id == SAND:
        return float(TEX_SAND)
    elif block_id == WATER:
        return float(TEX_WATER)
    elif block_id == WOOD:
        if axis == 1:  # top/bottom
            return float(TEX_WOOD_TOP)
        else:
            return float(TEX_WOOD_SIDE)
    elif block_id == LEAVES:
        return float(TEX_LEAVES)
    elif block_id == COBBLESTONE:
        return float(TEX_COBBLESTONE)
    else:
        return float(TEX_DIRT)  # fallback
