"""Save/Load system for world persistence.

Saves modified chunks, player position, and inventory state to disk.
Uses zlib-compressed JSON for efficient storage.
"""
import json
import zlib
import os
import numpy as np

from minecraft.utils.constants import SAVE_DIR, SAVE_FILE, CHUNK_SIZE


def _get_save_path():
    """Get the full path to the save file."""
    save_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), SAVE_DIR)
    os.makedirs(save_dir, exist_ok=True)
    return os.path.join(save_dir, SAVE_FILE)


def save_world(world, player):
    """Save modified chunks and player state to disk.

    Args:
        world: World instance with chunks dict
        player: Player instance with position and inventory
    """
    save_data = {
        "version": 2,
        "player": {
            "position": player.position.tolist(),
            "yaw": float(player.camera.yaw),
            "pitch": float(player.camera.pitch),
            "selected_index": player.inventory.selected_index,
        },
        "modified_chunks": {},
    }

    # Save only modified chunks (those that differ from procedural generation)
    for (cx, cz), chunk in world.chunks.items():
        if chunk.modified:
            key = f"{cx},{cz}"
            # Store block data as a compact list of (x, y, z, block_id) for modified blocks
            modifications = []
            for x in range(CHUNK_SIZE):
                for y in range(CHUNK_SIZE):
                    for z in range(CHUNK_SIZE):
                        block_id = int(chunk.blocks[x, y, z])
                        orig = int(chunk.original_blocks[x, y, z])
                        if block_id != orig:
                            modifications.append([x, y, z, block_id])
            if modifications:
                save_data["modified_chunks"][key] = modifications

    # Compress and write
    json_bytes = json.dumps(save_data).encode("utf-8")
    compressed = zlib.compress(json_bytes, level=6)

    save_path = _get_save_path()
    with open(save_path, "wb") as f:
        f.write(compressed)

    num_modified = len(save_data["modified_chunks"])
    print(f"World saved: {num_modified} modified chunks ({len(compressed)} bytes)")
    return True


def load_world():
    """Load saved world data from disk.

    Returns:
        dict with player state and modifications, or None if no save exists.
    """
    save_path = _get_save_path()
    if not os.path.exists(save_path):
        return None

    try:
        with open(save_path, "rb") as f:
            compressed = f.read()
        json_bytes = zlib.decompress(compressed)
        save_data = json.loads(json_bytes.decode("utf-8"))
        print(f"World loaded: {len(save_data.get('modified_chunks', {}))} modified chunks")
        return save_data
    except Exception as e:
        print(f"Failed to load save: {e}")
        return None


def apply_modifications(chunk, modifications):
    """Apply saved modifications to a freshly generated chunk.

    Args:
        chunk: Chunk instance (already generated with terrain)
        modifications: list of [x, y, z, block_id] entries
    """
    for x, y, z, block_id in modifications:
        chunk.blocks[x, y, z] = block_id
    chunk.mesh_dirty = True


def has_save():
    """Check if a save file exists."""
    return os.path.exists(_get_save_path())


def delete_save():
    """Delete the save file."""
    save_path = _get_save_path()
    if os.path.exists(save_path):
        os.remove(save_path)
        print("Save file deleted.")
