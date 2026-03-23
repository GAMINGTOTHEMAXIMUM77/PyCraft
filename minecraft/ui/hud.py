"""HUD rendering - crosshair, hotbar, FPS counter.

Generates 2D overlay vertex data in NDC space for the crosshair pipeline.
Vertex format: [x, y, r, g, b] - 5 floats per vertex.
"""
import numpy as np
import time

from minecraft.utils.constants import WINDOW_WIDTH, WINDOW_HEIGHT
from minecraft.world.block import BLOCK_TYPES
from minecraft.player.inventory import Inventory


class HUD:
    """Manages all HUD elements and generates vertex data."""

    def __init__(self, width=WINDOW_WIDTH, height=WINDOW_HEIGHT):
        self.width = width
        self.height = height

        # FPS tracking
        self._frame_count = 0
        self._fps_timer = 0.0
        self.fps = 0.0
        self._last_time = time.perf_counter()

        # Cached vertex data
        self._dirty = True
        self._cached_verts = None
        self._last_selected = -1

    def tick_fps(self):
        """Call once per frame to update FPS counter."""
        now = time.perf_counter()
        dt = now - self._last_time
        self._last_time = now
        self._frame_count += 1
        self._fps_timer += dt
        if self._fps_timer >= 0.5:
            self.fps = self._frame_count / self._fps_timer
            self._frame_count = 0
            self._fps_timer = 0.0
            self._dirty = True

    def build_vertices(self, selected_index):
        """Build all HUD overlay vertices. Returns np.array of float32."""
        if not self._dirty and selected_index == self._last_selected and self._cached_verts is not None:
            return self._cached_verts

        self._last_selected = selected_index
        verts = []
        verts.extend(self._crosshair_verts())
        verts.extend(self._hotbar_verts(selected_index))
        verts.extend(self._fps_verts())

        self._cached_verts = np.array(verts, dtype=np.float32)
        self._dirty = True
        return self._cached_verts

    def _crosshair_verts(self):
        """White cross in center of screen."""
        w, h = self.width, self.height
        size = 15
        thickness = 2
        sx = thickness / w
        sy = thickness / h
        lx = size / w
        ly = size / h
        c = (1.0, 1.0, 1.0)

        verts = []
        verts.extend([
            -lx, -sy, *c,  lx, -sy, *c,  lx, sy, *c,
            -lx, -sy, *c,  lx, sy, *c,  -lx, sy, *c,
        ])
        verts.extend([
            -sx, -ly, *c,  sx, -ly, *c,  sx, ly, *c,
            -sx, -ly, *c,  sx, ly, *c,  -sx, ly, *c,
        ])
        return verts

    def _hotbar_verts(self, selected_index):
        """Hotbar at bottom-center with dynamic number of slots."""
        w, h = self.width, self.height
        verts = []

        slot_size_px = 50
        slot_gap_px = 4
        border_px = 3
        num_slots = Inventory.HOTBAR_SIZE
        hotbar_blocks = Inventory.HOTBAR_BLOCKS

        total_width_px = num_slots * slot_size_px + (num_slots - 1) * slot_gap_px
        start_x_px = (w - total_width_px) / 2
        bottom_margin_px = 20
        start_y_px = bottom_margin_px

        for i in range(num_slots):
            sx_px = start_x_px + i * (slot_size_px + slot_gap_px)
            sy_px = start_y_px

            x0 = (sx_px / w) * 2.0 - 1.0
            x1 = ((sx_px + slot_size_px) / w) * 2.0 - 1.0
            y0 = (sy_px / h) * 2.0 - 1.0
            y1 = ((sy_px + slot_size_px) / h) * 2.0 - 1.0

            # Background
            bg = (0.15, 0.15, 0.15)
            verts.extend([
                x0, y0, *bg,  x1, y0, *bg,  x1, y1, *bg,
                x0, y0, *bg,  x1, y1, *bg,  x0, y1, *bg,
            ])

            # Border
            if i == selected_index:
                bc = (1.0, 1.0, 1.0)
            else:
                bc = (0.4, 0.4, 0.4)

            bpx = border_px
            # Top border
            by0_t = y1 - (bpx / h) * 2.0
            by1_t = y1
            verts.extend([
                x0, by0_t, *bc,  x1, by0_t, *bc,  x1, by1_t, *bc,
                x0, by0_t, *bc,  x1, by1_t, *bc,  x0, by1_t, *bc,
            ])
            # Bottom border
            by0_b = y0
            by1_b = y0 + (bpx / h) * 2.0
            verts.extend([
                x0, by0_b, *bc,  x1, by0_b, *bc,  x1, by1_b, *bc,
                x0, by0_b, *bc,  x1, by1_b, *bc,  x0, by1_b, *bc,
            ])
            # Left border
            lbx1 = x0 + (bpx / w) * 2.0
            verts.extend([
                x0, y0, *bc,  lbx1, y0, *bc,  lbx1, y1, *bc,
                x0, y0, *bc,  lbx1, y1, *bc,  x0, y1, *bc,
            ])
            # Right border
            rbx0 = x1 - (bpx / w) * 2.0
            verts.extend([
                rbx0, y0, *bc,  x1, y0, *bc,  x1, y1, *bc,
                rbx0, y0, *bc,  x1, y1, *bc,  rbx0, y1, *bc,
            ])

            # Block color preview
            block_id = hotbar_blocks[i]
            bt = BLOCK_TYPES.get(block_id)
            if bt:
                cr, cg, cb = bt.color
            else:
                cr, cg, cb = 1.0, 0.0, 1.0

            inner_margin_px = 8
            ix0 = ((sx_px + inner_margin_px) / w) * 2.0 - 1.0
            ix1 = ((sx_px + slot_size_px - inner_margin_px) / w) * 2.0 - 1.0
            iy0 = ((sy_px + inner_margin_px) / h) * 2.0 - 1.0
            iy1 = ((sy_px + slot_size_px - inner_margin_px) / h) * 2.0 - 1.0
            verts.extend([
                ix0, iy0, cr, cg, cb,  ix1, iy0, cr, cg, cb,  ix1, iy1, cr, cg, cb,
                ix0, iy0, cr, cg, cb,  ix1, iy1, cr, cg, cb,  ix0, iy1, cr, cg, cb,
            ])

        return verts

    def _fps_verts(self):
        """FPS counter in top-left corner as colored bar indicator."""
        w, h = self.width, self.height
        verts = []

        bar_w_px = 120
        bar_h_px = 16
        margin_px = 10

        x0 = (margin_px / w) * 2.0 - 1.0
        x1 = ((margin_px + bar_w_px) / w) * 2.0 - 1.0
        y1 = 1.0 - (margin_px / h) * 2.0
        y0 = 1.0 - ((margin_px + bar_h_px) / h) * 2.0

        bg = (0.1, 0.1, 0.1)
        verts.extend([
            x0, y0, *bg,  x1, y0, *bg,  x1, y1, *bg,
            x0, y0, *bg,  x1, y1, *bg,  x0, y1, *bg,
        ])

        fps_ratio = min(self.fps / 120.0, 1.0)

        if self.fps >= 55:
            fc = (0.2, 0.8, 0.2)
        elif self.fps >= 30:
            fc = (0.9, 0.8, 0.1)
        else:
            fc = (0.9, 0.2, 0.2)

        inner = 2
        ix0 = x0 + (inner / w) * 2.0
        iy0 = y0 + (inner / h) * 2.0
        iy1 = y1 - (inner / h) * 2.0
        ifx1 = x0 + (inner / w) * 2.0 + (bar_w_px - 2 * inner) / w * 2.0 * fps_ratio

        verts.extend([
            ix0, iy0, *fc,  ifx1, iy0, *fc,  ifx1, iy1, *fc,
            ix0, iy0, *fc,  ifx1, iy1, *fc,  ix0, iy1, *fc,
        ])

        return verts
