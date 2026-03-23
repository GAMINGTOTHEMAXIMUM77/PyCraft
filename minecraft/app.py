"""Main game loop with save/load, pause menu, and performance optimizations."""
import time
import math
import glfw
import numpy as np
from rendercanvas.glfw import get_glfw_present_info

from minecraft.utils.constants import (
    WINDOW_WIDTH, WINDOW_HEIGHT, WINDOW_TITLE,
    GRASS, DIRT, STONE, SAND, WATER, WOOD, LEAVES, COBBLESTONE,
    CHUNK_SIZE, RENDER_DISTANCE,
    PHYSICS_DT, PLAYER_EYE_HEIGHT,
)
from minecraft.world.world import World
from minecraft.world.block import BLOCK_TYPES
from minecraft.player.player import Player
from minecraft.rendering.renderer import Renderer
from minecraft.rendering.mesh import Mesh, create_highlight_vertices
from minecraft.ui.hud import HUD
from minecraft.ui.pause_menu import PauseMenu
from minecraft.utils.save_load import save_world, load_world

# Max mesh rebuilds per frame to keep frame rate stable
MAX_MESH_REBUILDS_PER_FRAME = 8


class App:
    """Main application / game loop."""

    def __init__(self):
        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")

        glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
        glfw.window_hint(glfw.RESIZABLE, glfw.FALSE)
        self.window = glfw.create_window(
            WINDOW_WIDTH, WINDOW_HEIGHT, WINDOW_TITLE, None, None
        )
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Failed to create GLFW window")

        present_info = get_glfw_present_info(self.window)
        physical_size = glfw.get_framebuffer_size(self.window)
        self.renderer = Renderer(present_info, physical_size)

        self.save_data = load_world()
        self.world = World(save_data=self.save_data)

        self.player = Player()
        if self.save_data and "player" in self.save_data:
            pd = self.save_data["player"]
            self.player.position = np.array(pd["position"], dtype=np.float64)
            self.player.camera.yaw = pd.get("yaw", 0.0)
            self.player.camera.pitch = pd.get("pitch", 0.0)
            self.player.inventory.selected_index = pd.get("selected_index", 0)
        else:
            self.player.position = np.array([8.0, 14.0, 8.0], dtype=np.float64)
        self.player._sync_camera()

        self.hud = HUD(WINDOW_WIDTH, WINDOW_HEIGHT)
        self.pause_menu = PauseMenu(WINDOW_WIDTH, WINDOW_HEIGHT)
        self.paused = False

        # Input state
        self.keys = {}
        self.mouse_captured = False
        self.last_mouse_x = WINDOW_WIDTH / 2
        self.last_mouse_y = WINDOW_HEIGHT / 2
        self.first_mouse = True
        self.left_click_pending = False
        self.right_click_pending = False
        self.scroll_pending = 0

        glfw.set_key_callback(self.window, self._on_key)
        glfw.set_mouse_button_callback(self.window, self._on_mouse_button)
        glfw.set_cursor_pos_callback(self.window, self._on_cursor_pos)
        glfw.set_scroll_callback(self.window, self._on_scroll)

        # Timing
        self.last_time = time.perf_counter()
        self.physics_accumulator = 0.0
        self.frame_count = 0
        self.fps_timer = 0.0
        self._update_tick = 0

        # No parallel mesh building - must happen on main thread for thread safety
        # (chunk.neighbors can be modified by world update thread concurrently)

    def _on_key(self, window, key, scancode, action, mods):
        if action == glfw.PRESS:
            self.keys[key] = True
            if key == glfw.KEY_ESCAPE:
                if self.paused:
                    self._resume_game()
                elif self.mouse_captured:
                    self._pause_game()
                else:
                    glfw.set_window_should_close(self.window, True)
            elif not self.paused:
                if key == glfw.KEY_1:
                    self.player.inventory.select_index(0)
                elif key == glfw.KEY_2:
                    self.player.inventory.select_index(1)
                elif key == glfw.KEY_3:
                    self.player.inventory.select_index(2)
                elif key == glfw.KEY_4:
                    self.player.inventory.select_index(3)
                elif key == glfw.KEY_5:
                    self.player.inventory.select_index(4)
                elif key == glfw.KEY_6:
                    self.player.inventory.select_index(5)
                elif key == glfw.KEY_7:
                    self.player.inventory.select_index(6)
                elif key == glfw.KEY_SPACE:
                    self.player.jump()
        elif action == glfw.RELEASE:
            self.keys[key] = False

    def _on_mouse_button(self, window, button, action, mods):
        if action == glfw.PRESS:
            if self.paused:
                mx, my = glfw.get_cursor_pos(self.window)
                btn = self.pause_menu.get_button_at(mx, my)
                if btn == "resume":
                    self._resume_game()
                elif btn == "quit":
                    self._save_and_quit()
                return

            if not self.mouse_captured:
                self.mouse_captured = True
                glfw.set_input_mode(self.window, glfw.CURSOR, glfw.CURSOR_DISABLED)
                self.first_mouse = True
                return
            if button == glfw.MOUSE_BUTTON_LEFT:
                self.left_click_pending = True
            elif button == glfw.MOUSE_BUTTON_RIGHT:
                self.right_click_pending = True

    def _on_cursor_pos(self, window, xpos, ypos):
        if self.paused:
            if self.pause_menu.set_hover(xpos, ypos):
                self.pause_menu._cached_verts = None
            return
        if not self.mouse_captured:
            return
        if self.first_mouse:
            self.last_mouse_x = xpos
            self.last_mouse_y = ypos
            self.first_mouse = False
            return

        dx = xpos - self.last_mouse_x
        dy = ypos - self.last_mouse_y
        self.last_mouse_x = xpos
        self.last_mouse_y = ypos

        self.player.camera.rotate(dx, dy)

    def _on_scroll(self, window, xoffset, yoffset):
        if not self.mouse_captured or self.paused:
            return
        if yoffset > 0:
            self.scroll_pending -= 1
        elif yoffset < 0:
            self.scroll_pending += 1

    def _pause_game(self):
        self.paused = True
        self.mouse_captured = False
        self.pause_menu._cached_verts = None
        self.pause_menu._hover_button = None
        glfw.set_input_mode(self.window, glfw.CURSOR, glfw.CURSOR_NORMAL)

    def _resume_game(self):
        self.paused = False
        self.mouse_captured = True
        glfw.set_input_mode(self.window, glfw.CURSOR, glfw.CURSOR_DISABLED)
        self.first_mouse = True

    def _save_and_quit(self):
        save_world(self.world, self.player)
        glfw.set_window_should_close(self.window, True)

    def _process_input(self, dt):
        if self.paused:
            return

        forward = 0.0
        right = 0.0
        up = 0.0

        if self.keys.get(glfw.KEY_W, False):
            forward += 1.0
        if self.keys.get(glfw.KEY_S, False):
            forward -= 1.0
        if self.keys.get(glfw.KEY_D, False):
            right += 1.0
        if self.keys.get(glfw.KEY_A, False):
            right -= 1.0
        if self.keys.get(glfw.KEY_Q, False):
            up += 1.0
        if self.keys.get(glfw.KEY_E, False):
            up -= 1.0

        self.player.move(forward, right, up, dt)

        if self.scroll_pending != 0:
            self.player.inventory.scroll(self.scroll_pending)
            self.scroll_pending = 0

    def _update(self, dt):
        if self.paused:
            self.hud.tick_fps()
            pause_verts = self.pause_menu.build_vertices()
            self.renderer.update_hud(pause_verts)
            return

        self._update_tick += 1

        # Update world - load/unload chunks (throttled to every 2 frames)
        if self._update_tick % 2 == 0:
            self.world.update(self.player.camera.position)

        # Raycast for block targeting
        self.player.update_target(self.world)

        # Handle clicks
        if self.left_click_pending:
            self.player.break_block(self.world)
            self.left_click_pending = False

        if self.right_click_pending:
            self.player.place_block(self.world)
            self.right_click_pending = False

        # Rebuild dirty chunk meshes on main thread (thread-safe)
        dirty = self.world.get_dirty_chunks()
        rebuilt = 0
        for chunk in dirty:
            if rebuilt >= MAX_MESH_REBUILDS_PER_FRAME:
                break
            chunk.build_mesh()
            self.renderer.update_chunk_buffer(chunk)
            rebuilt += 1

        # Clean up GPU buffers for unloaded chunks (throttled)
        if self._update_tick % 10 == 0:
            loaded_keys = set(self.world.chunks.keys())
            for key in list(self.renderer.chunk_buffers.keys()):
                if key not in loaded_keys:
                    self.renderer.remove_chunk_buffer(key[0], key[1])

        # Update highlight
        if self.player.target_block:
            wx, wy, wz = self.player.target_block
            block = self.world.get_block(wx, wy, wz)
            if block != WATER:
                highlight_data = create_highlight_vertices(wx, wy, wz)
                self.renderer.update_highlight(highlight_data)
            else:
                self.renderer.update_highlight(None)
        else:
            self.renderer.update_highlight(None)

        # Update HUD
        self.hud.tick_fps()
        hud_verts = self.hud.build_vertices(self.player.inventory.selected_index)
        self.renderer.update_hud(hud_verts)

    def _is_underwater(self):
        cam = self.player.camera.position
        bx = int(math.floor(cam[0]))
        by = int(math.floor(cam[1]))
        bz = int(math.floor(cam[2]))
        return self.world.get_block(bx, by, bz) == WATER

    def _render(self):
        vp = self.player.camera.get_vp_matrix()
        cam_pos = self.player.camera.position
        underwater = self._is_underwater()
        self.renderer.render(vp, cam_pos, underwater=underwater)

    def run(self):
        """Main game loop with fixed-timestep physics."""
        print(f"Starting {WINDOW_TITLE}")
        print(f"Multi-chunk world with render distance {RENDER_DISTANCE}")
        print(f"Features: Textures, Biomes, Water, Fog, Trees, Save/Load")
        print(f"Controls: WASD=move, Mouse=look, Space=jump, Q/E=fly up/down")
        print(f"          1-7=select block, Scroll=cycle blocks")
        print(f"          Left-click=break, Right-click=place")
        print(f"          Click window to capture mouse, ESC=pause menu")
        print(f"Blocks: Grass, Dirt, Stone, Sand, Wood, Leaves, Cobblestone")

        while not glfw.window_should_close(self.window):
            glfw.poll_events()

            now = time.perf_counter()
            frame_dt = now - self.last_time
            self.last_time = now
            frame_dt = min(frame_dt, 0.1)

            self._process_input(frame_dt)

            if not self.paused:
                self.physics_accumulator += frame_dt
                while self.physics_accumulator >= PHYSICS_DT:
                    self.player.physics_tick(PHYSICS_DT, self.world)
                    self.physics_accumulator -= PHYSICS_DT

            self._update(frame_dt)
            self._render()

            # FPS in window title
            self.frame_count += 1
            self.fps_timer += frame_dt
            if self.fps_timer >= 2.0:
                fps = self.frame_count / self.fps_timer
                block_name = BLOCK_TYPES[self.player.selected_block].name
                pos = self.player.camera.position
                nc = len(self.world.chunks)
                grounded = "G" if self.player.grounded else "F"
                paused_str = " | PAUSED" if self.paused else ""
                glfw.set_window_title(
                    self.window,
                    f"{WINDOW_TITLE} | FPS: {fps:.0f} | Chunks: {nc} | "
                    f"Block: {block_name} | {grounded} | "
                    f"Pos: ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}){paused_str}"
                )
                self.frame_count = 0
                self.fps_timer = 0.0

        # Auto-save on quit
        print("Saving world...")
        save_world(self.world, self.player)

        glfw.destroy_window(self.window)
        glfw.terminate()
        print("Goodbye!")
