"""Player inventory system."""
from minecraft.utils.constants import GRASS, DIRT, STONE, SAND, WOOD, LEAVES, COBBLESTONE


class Inventory:
    """Tracks the player's selected block type and hotbar."""

    HOTBAR_BLOCKS = [GRASS, DIRT, STONE, SAND, WOOD, LEAVES, COBBLESTONE]
    HOTBAR_NAMES = {
        GRASS: "Grass", DIRT: "Dirt", STONE: "Stone", SAND: "Sand",
        WOOD: "Wood", LEAVES: "Leaves", COBBLESTONE: "Cobblestone",
    }
    HOTBAR_SIZE = len(HOTBAR_BLOCKS)

    def __init__(self):
        self.selected_index = 0  # 0-based index into HOTBAR_BLOCKS

    @property
    def selected_block(self):
        """Return the currently selected block ID."""
        return self.HOTBAR_BLOCKS[self.selected_index]

    @property
    def selected_name(self):
        """Return the name of the currently selected block."""
        return self.HOTBAR_NAMES[self.selected_block]

    def select_index(self, index):
        """Select a hotbar slot by 0-based index."""
        if 0 <= index < self.HOTBAR_SIZE:
            self.selected_index = index

    def select_block(self, block_id):
        """Select by block ID."""
        if block_id in self.HOTBAR_BLOCKS:
            self.selected_index = self.HOTBAR_BLOCKS.index(block_id)

    def scroll(self, direction):
        """Scroll hotbar. direction > 0 = next, < 0 = previous."""
        if direction > 0:
            self.selected_index = (self.selected_index + 1) % self.HOTBAR_SIZE
        elif direction < 0:
            self.selected_index = (self.selected_index - 1) % self.HOTBAR_SIZE
