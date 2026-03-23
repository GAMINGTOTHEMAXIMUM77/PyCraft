"""Game constants."""
import math

# Window
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
WINDOW_TITLE = "Python Minecraft Clone (Vulkan)"

# Chunk
CHUNK_SIZE = 16

# World
RENDER_DISTANCE = 4  # chunks in each horizontal direction
SEA_LEVEL = 7        # water fills below this y level

# Camera
FOV = 70.0  # degrees
FOV_RAD = math.radians(FOV)
NEAR_PLANE = 0.1
FAR_PLANE = 300.0
ASPECT_RATIO = WINDOW_WIDTH / WINDOW_HEIGHT

# Player
MOVE_SPEED = 8.0  # blocks per second
MOUSE_SENSITIVITY = 0.002

# Player hitbox (AABB)
PLAYER_WIDTH = 0.6    # blocks wide (total)
PLAYER_HEIGHT = 1.8   # blocks tall (total)
PLAYER_EYE_HEIGHT = 1.62  # eye level from feet

# Physics
GRAVITY = -28.0        # blocks/s^2 (negative = downward)
JUMP_VELOCITY = 8.6    # blocks/s (gives ~1.25 block jump height)
TERMINAL_VELOCITY = -50.0
PHYSICS_TICK_RATE = 60  # ticks per second
PHYSICS_DT = 1.0 / PHYSICS_TICK_RATE

# Raycasting
RAY_MAX_DIST = 8.0
RAY_STEP = 0.01

# Block IDs
AIR = 0
GRASS = 1
DIRT = 2
STONE = 3
SAND = 4
WATER = 5
WOOD = 6
LEAVES = 7
COBBLESTONE = 8

# Fog
FOG_COLOR = (0.53, 0.81, 0.92)  # same as sky color
FOG_START_FACTOR = 0.4   # fog starts at this fraction of max distance
FOG_END_FACTOR = 0.9     # fog fully opaque at this fraction

# Save file
SAVE_DIR = "saves"
SAVE_FILE = "world.dat"
