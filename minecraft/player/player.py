"""Player state, physics, collision, and controls."""
import numpy as np
import math
from minecraft.player.camera import Camera
from minecraft.player.inventory import Inventory
from minecraft.utils.constants import (
    MOVE_SPEED, CHUNK_SIZE, AIR, GRASS, DIRT, STONE, WATER,
    WOOD, LEAVES, COBBLESTONE, RAY_MAX_DIST,
    PLAYER_WIDTH, PLAYER_HEIGHT, PLAYER_EYE_HEIGHT,
    GRAVITY, JUMP_VELOCITY, TERMINAL_VELOCITY,
)
from minecraft.utils.math_helpers import ray_block_intersect
from minecraft.world.block import is_solid


class Player:
    """Manages player state, movement, physics, and block interaction."""

    def __init__(self):
        self.camera = Camera()
        self.inventory = Inventory()
        self.target_block = None   # (wx, wy, wz) world coordinates
        self.target_face = None

        # Physics state
        # Position is the player's FEET position
        self._feet_pos = np.array([8.0, 14.0, 8.0], dtype=np.float64)
        self.velocity = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.grounded = False
        self.creative_fly = False  # Q/E override gravity

    @property
    def selected_block(self):
        return self.inventory.selected_block

    @property
    def position(self):
        """Feet position."""
        return self._feet_pos

    @position.setter
    def position(self, value):
        self._feet_pos = np.array(value, dtype=np.float64)

    def _sync_camera(self):
        """Sync camera position to feet + eye height."""
        self.camera.position[0] = self._feet_pos[0]
        self.camera.position[1] = self._feet_pos[1] + PLAYER_EYE_HEIGHT
        self.camera.position[2] = self._feet_pos[2]

    def move(self, forward, right, up, dt):
        """Calculate desired horizontal movement and apply creative fly.
        
        Horizontal movement is applied with collision detection.
        up != 0 enables creative fly mode (overrides gravity).
        """
        speed = MOVE_SPEED * dt
        front = self.camera.front.copy()
        front_flat = np.array([front[0], 0.0, front[2]])
        n = np.linalg.norm(front_flat)
        if n > 1e-10:
            front_flat /= n

        right_vec = self.camera.right.copy()
        right_flat = np.array([right_vec[0], 0.0, right_vec[2]])
        n = np.linalg.norm(right_flat)
        if n > 1e-10:
            right_flat /= n

        # Horizontal desired velocity
        desired = np.zeros(3, dtype=np.float64)
        desired += front_flat * forward * speed
        desired += right_flat * right * speed

        # Creative fly mode
        if up != 0.0:
            self.creative_fly = True
            desired[1] += up * speed
            self.velocity[1] = 0.0  # cancel gravity
        else:
            # Only disable creative fly when grounded
            if self.grounded:
                self.creative_fly = False

        # Apply horizontal movement to velocity for collision
        self._feet_pos += desired

    def jump(self):
        """Initiate a jump if grounded and not in creative fly."""
        if self.grounded and not self.creative_fly:
            self.velocity[1] = JUMP_VELOCITY
            self.grounded = False

    def physics_tick(self, dt, world):
        """Run one physics tick: gravity, collision detection."""
        if not self.creative_fly:
            # Apply gravity
            self.velocity[1] += GRAVITY * dt
            if self.velocity[1] < TERMINAL_VELOCITY:
                self.velocity[1] = TERMINAL_VELOCITY

            # Apply vertical velocity
            self._feet_pos[1] += self.velocity[1] * dt

        # Collision detection & resolution
        self._resolve_collisions(world)

        # Sync camera
        self._sync_camera()

    def _resolve_collisions(self, world):
        """AABB collision resolution against world blocks."""
        half_w = PLAYER_WIDTH / 2.0
        px, py, pz = self._feet_pos

        # Player AABB: centered on X/Z, feet at py, top at py + PLAYER_HEIGHT
        min_x = px - half_w
        max_x = px + half_w
        min_y = py
        max_y = py + PLAYER_HEIGHT
        min_z = pz - half_w
        max_z = pz + half_w

        # Check all blocks that intersect with player AABB
        # Block coordinates that overlap
        bx_min = int(math.floor(min_x))
        bx_max = int(math.floor(max_x))
        by_min = int(math.floor(min_y))
        by_max = int(math.floor(max_y))
        bz_min = int(math.floor(min_z))
        bz_max = int(math.floor(max_z))

        self.grounded = False

        # Resolve Y first (gravity), then X, then Z
        # Y resolution
        for bx in range(bx_min, bx_max + 1):
            for bz in range(bz_min, bz_max + 1):
                for by in range(by_min, by_max + 1):
                    if by < 0 or by >= CHUNK_SIZE:
                        continue
                    block = world.get_block(bx, by, bz)
                    if not is_solid(block):
                        continue

                    # Block AABB
                    block_min_x = bx
                    block_max_x = bx + 1.0
                    block_min_y = by
                    block_max_y = by + 1.0
                    block_min_z = bz
                    block_max_z = bz + 1.0

                    # Check overlap
                    if not (min_x < block_max_x and max_x > block_min_x and
                            min_y < block_max_y and max_y > block_min_y and
                            min_z < block_max_z and max_z > block_min_z):
                        continue

                    # Calculate overlap on each axis
                    overlap_y_down = block_max_y - min_y  # push up
                    overlap_y_up = max_y - block_min_y    # push down

                    if self.velocity[1] <= 0 and overlap_y_down < overlap_y_up and overlap_y_down < 0.5:
                        # Landing on top of block
                        self._feet_pos[1] = block_max_y
                        self.velocity[1] = 0.0
                        self.grounded = True
                    elif self.velocity[1] > 0 and overlap_y_up < overlap_y_down and overlap_y_up < 0.5:
                        # Hit ceiling
                        self._feet_pos[1] = block_min_y - PLAYER_HEIGHT
                        self.velocity[1] = 0.0

        # Recalculate AABB after Y resolution
        px, py, pz = self._feet_pos
        min_x = px - half_w
        max_x = px + half_w
        min_y = py
        max_y = py + PLAYER_HEIGHT
        min_z = pz - half_w
        max_z = pz + half_w

        bx_min = int(math.floor(min_x))
        bx_max = int(math.floor(max_x))
        by_min = int(math.floor(min_y))
        by_max = int(math.floor(max_y))
        bz_min = int(math.floor(min_z))
        bz_max = int(math.floor(max_z))

        # X resolution
        for bx in range(bx_min, bx_max + 1):
            for bz in range(bz_min, bz_max + 1):
                for by in range(by_min, by_max + 1):
                    if by < 0 or by >= CHUNK_SIZE:
                        continue
                    block = world.get_block(bx, by, bz)
                    if not is_solid(block):
                        continue

                    block_min_x = bx
                    block_max_x = bx + 1.0
                    block_min_y = by
                    block_max_y = by + 1.0
                    block_min_z = bz
                    block_max_z = bz + 1.0

                    if not (min_x < block_max_x and max_x > block_min_x and
                            min_y < block_max_y and max_y > block_min_y and
                            min_z < block_max_z and max_z > block_min_z):
                        continue

                    overlap_x_pos = max_x - block_min_x
                    overlap_x_neg = block_max_x - min_x

                    if overlap_x_pos < overlap_x_neg:
                        self._feet_pos[0] -= overlap_x_pos
                    else:
                        self._feet_pos[0] += overlap_x_neg

                    # Recalculate
                    px = self._feet_pos[0]
                    min_x = px - half_w
                    max_x = px + half_w

        # Recalculate for Z
        pz = self._feet_pos[2]
        min_z = pz - half_w
        max_z = pz + half_w
        bz_min = int(math.floor(min_z))
        bz_max = int(math.floor(max_z))

        # Z resolution
        for bx in range(bx_min, bx_max + 1):
            for bz in range(bz_min, bz_max + 1):
                for by in range(by_min, by_max + 1):
                    if by < 0 or by >= CHUNK_SIZE:
                        continue
                    block = world.get_block(bx, by, bz)
                    if not is_solid(block):
                        continue

                    block_min_x = bx
                    block_max_x = bx + 1.0
                    block_min_y = by
                    block_max_y = by + 1.0
                    block_min_z = bz
                    block_max_z = bz + 1.0

                    min_x_curr = self._feet_pos[0] - half_w
                    max_x_curr = self._feet_pos[0] + half_w

                    if not (min_x_curr < block_max_x and max_x_curr > block_min_x and
                            min_y < block_max_y and max_y > block_min_y and
                            min_z < block_max_z and max_z > block_min_z):
                        continue

                    overlap_z_pos = max_z - block_min_z
                    overlap_z_neg = block_max_z - min_z

                    if overlap_z_pos < overlap_z_neg:
                        self._feet_pos[2] -= overlap_z_pos
                    else:
                        self._feet_pos[2] += overlap_z_neg

                    pz = self._feet_pos[2]
                    min_z = pz - half_w
                    max_z = pz + half_w

        # Ground check: check one tick below feet
        ground_check_y = int(math.floor(self._feet_pos[1] - 0.01))
        if ground_check_y >= 0 and ground_check_y < CHUNK_SIZE:
            px = self._feet_pos[0]
            pz = self._feet_pos[2]
            for bx in range(int(math.floor(px - half_w)), int(math.floor(px + half_w)) + 1):
                for bz in range(int(math.floor(pz - half_w)), int(math.floor(pz + half_w)) + 1):
                    block = world.get_block(bx, ground_check_y, bz)
                    if is_solid(block):
                        # Check X/Z overlap
                        if (px + half_w > bx and px - half_w < bx + 1 and
                                pz + half_w > bz and pz - half_w < bz + 1):
                            # Check if feet are resting on top
                            if abs(self._feet_pos[1] - (ground_check_y + 1)) < 0.05:
                                self.grounded = True

    def update_target(self, world):
        """Raycast from camera to find target block across chunks."""
        origin = self.camera.position
        direction = self.camera.front

        hits = ray_block_intersect(origin, direction, RAY_MAX_DIST)

        self.target_block = None
        self.target_face = None

        for ix, iy, iz, face in hits:
            if iy < 0 or iy >= CHUNK_SIZE:
                continue
            block = world.get_block(ix, iy, iz)
            if block != AIR:
                self.target_block = (ix, iy, iz)
                self.target_face = face
                return

    def break_block(self, world):
        """Break the targeted block. Water blocks are unbreakable."""
        if self.target_block:
            wx, wy, wz = self.target_block
            block = world.get_block(wx, wy, wz)
            if block == WATER:
                return None  # water is indestructible
            affected = world.set_block(wx, wy, wz, AIR)
            self.target_block = None
            return affected
        return None

    def place_block(self, world):
        """Place a block adjacent to the targeted face."""
        if self.target_block and self.target_face is not None:
            wx = self.target_block[0] + int(self.target_face[0])
            wy = self.target_block[1] + int(self.target_face[1])
            wz = self.target_block[2] + int(self.target_face[2])
            if 0 <= wy < CHUNK_SIZE:
                if world.get_block(wx, wy, wz) == AIR:
                    # Don't place block inside player
                    half_w = PLAYER_WIDTH / 2.0
                    px, py, pz = self._feet_pos
                    if (px + half_w > wx and px - half_w < wx + 1 and
                            py + PLAYER_HEIGHT > wy and py < wy + 1 and
                            pz + half_w > wz and pz - half_w < wz + 1):
                        return None
                    affected = world.set_block(wx, wy, wz, self.selected_block)
                    return affected
        return None

    def select_block(self, block_id):
        """Select a block type to place."""
        self.inventory.select_block(block_id)
