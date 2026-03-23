"""Block type definitions."""
from minecraft.utils.constants import (
    AIR, GRASS, DIRT, STONE, SAND, WATER, WOOD, LEAVES, COBBLESTONE,
)


class BlockType:
    """Defines a block type with ID, name, and color."""
    def __init__(self, block_id, name, color, transparent=False):
        self.block_id = block_id
        self.name = name
        self.color = color  # (r, g, b) floats 0-1
        self.transparent = transparent


# Block type registry
BLOCK_TYPES = {
    AIR:         BlockType(AIR,         "Air",         (0.0, 0.0, 0.0), transparent=True),
    GRASS:       BlockType(GRASS,       "Grass",       (0.35, 0.70, 0.25)),
    DIRT:        BlockType(DIRT,        "Dirt",        (0.55, 0.36, 0.20)),
    STONE:       BlockType(STONE,       "Stone",       (0.50, 0.50, 0.50)),
    SAND:        BlockType(SAND,        "Sand",        (0.86, 0.80, 0.56)),
    WATER:       BlockType(WATER,       "Water",       (0.20, 0.40, 0.80), transparent=True),
    WOOD:        BlockType(WOOD,        "Wood",        (0.45, 0.30, 0.15)),
    LEAVES:      BlockType(LEAVES,      "Leaves",      (0.20, 0.55, 0.15), transparent=True),
    COBBLESTONE: BlockType(COBBLESTONE, "Cobblestone", (0.40, 0.40, 0.40)),
}


def get_block_color(block_id):
    """Get RGB color tuple for a block ID."""
    bt = BLOCK_TYPES.get(block_id)
    if bt:
        return bt.color
    return (1.0, 0.0, 1.0)  # magenta for unknown


def is_solid(block_id):
    """Check if a block is solid for collision (not air, not water, not leaves)."""
    return block_id != AIR and block_id != WATER


def is_transparent(block_id):
    """Check if a block is transparent (air, water, or leaves)."""
    bt = BLOCK_TYPES.get(block_id)
    if bt:
        return bt.transparent
    return True
