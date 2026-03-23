"""Polished pause menu overlay with Resume and Quit buttons.

Generates 2D overlay vertex data in NDC space.
Vertex format: [x, y, r, g, b] - 5 floats per vertex.
"""
import numpy as np
from minecraft.utils.constants import WINDOW_WIDTH, WINDOW_HEIGHT


class PauseMenu:
    """Pause menu with dark overlay, title bar, and styled buttons."""

    BUTTON_WIDTH_PX = 260
    BUTTON_HEIGHT_PX = 52
    BUTTON_GAP_PX = 18
    PANEL_PADDING_PX = 40
    TITLE_BAR_HEIGHT_PX = 14
    TITLE_BAR_WIDTH_PX = 180

    def __init__(self, width=WINDOW_WIDTH, height=WINDOW_HEIGHT):
        self.width = width
        self.height = height
        self._cached_verts = None
        self._hover_button = None  # "resume", "quit", or None

    def set_hover(self, mouse_x, mouse_y):
        """Update hover state based on mouse position. Returns True if changed."""
        old = self._hover_button
        self._hover_button = self.get_button_at(mouse_x, mouse_y)
        if old != self._hover_button:
            self._cached_verts = None  # invalidate cache
            return True
        return False

    def build_vertices(self):
        """Build pause menu overlay vertices."""
        if self._cached_verts is not None:
            return self._cached_verts

        w, h = self.width, self.height
        verts = []

        # ── 1. Semi-transparent dark overlay (full screen) ──
        # Darker overlay (rendered with alpha 0.8 via shader)
        oc = (0.05, 0.05, 0.08)
        verts.extend([
            -1.0, -1.0, *oc,  1.0, -1.0, *oc,  1.0, 1.0, *oc,
            -1.0, -1.0, *oc,  1.0, 1.0, *oc,  -1.0, 1.0, *oc,
        ])

        # ── 2. Center panel background (subtle darker card) ──
        panel_w = self.BUTTON_WIDTH_PX + self.PANEL_PADDING_PX * 2
        panel_h = (self.TITLE_BAR_HEIGHT_PX + 30 +
                   self.BUTTON_HEIGHT_PX * 2 + self.BUTTON_GAP_PX +
                   self.PANEL_PADDING_PX * 2)
        panel_cy = h / 2 + 10
        px0 = ((w / 2 - panel_w / 2) / w) * 2.0 - 1.0
        px1 = ((w / 2 + panel_w / 2) / w) * 2.0 - 1.0
        py0 = ((panel_cy - panel_h / 2) / h) * 2.0 - 1.0
        py1 = ((panel_cy + panel_h / 2) / h) * 2.0 - 1.0
        pc = (0.12, 0.12, 0.15)
        verts.extend([
            px0, py0, *pc, px1, py0, *pc, px1, py1, *pc,
            px0, py0, *pc, px1, py1, *pc, px0, py1, *pc,
        ])

        # Panel border (thin highlight)
        self._add_rect_border(verts, px0, py0, px1, py1, 2, (0.3, 0.3, 0.35))

        # ── 3. Title "PAUSED" indicator bar ──
        title_w = self.TITLE_BAR_WIDTH_PX
        title_h = self.TITLE_BAR_HEIGHT_PX
        # Position title near top of panel
        title_cy = panel_cy + panel_h / 2 - self.PANEL_PADDING_PX - title_h / 2
        tx0 = ((w / 2 - title_w / 2) / w) * 2.0 - 1.0
        tx1 = ((w / 2 + title_w / 2) / w) * 2.0 - 1.0
        ty0 = ((title_cy - title_h / 2) / h) * 2.0 - 1.0
        ty1 = ((title_cy + title_h / 2) / h) * 2.0 - 1.0

        # Title bar with gradient-like effect (lighter top, darker bottom)
        tc_top = (0.85, 0.85, 0.90)
        tc_bot = (0.65, 0.65, 0.70)
        verts.extend([
            tx0, ty0, *tc_bot, tx1, ty0, *tc_bot, tx1, ty1, *tc_top,
            tx0, ty0, *tc_bot, tx1, ty1, *tc_top, tx0, ty1, *tc_top,
        ])

        # Decorative lines flanking the title
        line_h = 3
        line_gap = 8
        lly0 = ((title_cy - line_h / 2) / h) * 2.0 - 1.0
        lly1 = ((title_cy + line_h / 2) / h) * 2.0 - 1.0
        line_color = (0.45, 0.45, 0.50)

        # Left decorative line
        llx0 = ((w / 2 - title_w / 2 - 60) / w) * 2.0 - 1.0
        llx1 = ((w / 2 - title_w / 2 - line_gap) / w) * 2.0 - 1.0
        verts.extend([
            llx0, lly0, *line_color, llx1, lly0, *line_color, llx1, lly1, *line_color,
            llx0, lly0, *line_color, llx1, lly1, *line_color, llx0, lly1, *line_color,
        ])

        # Right decorative line
        rlx0 = ((w / 2 + title_w / 2 + line_gap) / w) * 2.0 - 1.0
        rlx1 = ((w / 2 + title_w / 2 + 60) / w) * 2.0 - 1.0
        verts.extend([
            rlx0, lly0, *line_color, rlx1, lly0, *line_color, rlx1, lly1, *line_color,
            rlx0, lly0, *line_color, rlx1, lly1, *line_color, rlx0, lly1, *line_color,
        ])

        # ── 4. Resume button ──
        resume_cy = title_cy - title_h / 2 - 30 - self.BUTTON_HEIGHT_PX / 2
        is_resume_hover = (self._hover_button == "resume")
        resume_verts = self._styled_button_verts(
            w / 2, resume_cy,
            self.BUTTON_WIDTH_PX, self.BUTTON_HEIGHT_PX,
            base_color=(0.22, 0.55, 0.22),
            hover_color=(0.28, 0.68, 0.28),
            border_color=(0.35, 0.75, 0.35),
            label_color=(0.95, 0.95, 0.95),
            hovered=is_resume_hover,
        )
        verts.extend(resume_verts)

        # ── 5. Quit button ──
        quit_cy = resume_cy - self.BUTTON_HEIGHT_PX / 2 - self.BUTTON_GAP_PX - self.BUTTON_HEIGHT_PX / 2
        is_quit_hover = (self._hover_button == "quit")
        quit_verts = self._styled_button_verts(
            w / 2, quit_cy,
            self.BUTTON_WIDTH_PX, self.BUTTON_HEIGHT_PX,
            base_color=(0.55, 0.20, 0.20),
            hover_color=(0.70, 0.28, 0.28),
            border_color=(0.78, 0.35, 0.35),
            label_color=(0.95, 0.95, 0.95),
            hovered=is_quit_hover,
        )
        verts.extend(quit_verts)

        # Store button positions for hit testing
        self._resume_cy = resume_cy
        self._quit_cy = quit_cy

        self._cached_verts = np.array(verts, dtype=np.float32)
        return self._cached_verts

    def _styled_button_verts(self, center_x, center_y, width, height,
                              base_color, hover_color, border_color,
                              label_color, hovered=False):
        """Generate vertices for a polished button with shadow and hover effect."""
        w, h = self.width, self.height
        verts = []

        bg = hover_color if hovered else base_color

        x0 = ((center_x - width / 2) / w) * 2.0 - 1.0
        x1 = ((center_x + width / 2) / w) * 2.0 - 1.0
        y0 = ((center_y - height / 2) / h) * 2.0 - 1.0
        y1 = ((center_y + height / 2) / h) * 2.0 - 1.0

        # Shadow (offset down-right by 3px)
        sx = (3 / w) * 2.0
        sy = (3 / h) * 2.0
        sc = (0.0, 0.0, 0.0)
        verts.extend([
            x0 + sx, y0 - sy, *sc, x1 + sx, y0 - sy, *sc, x1 + sx, y1 - sy, *sc,
            x0 + sx, y0 - sy, *sc, x1 + sx, y1 - sy, *sc, x0 + sx, y1 - sy, *sc,
        ])

        # Button background with subtle gradient (lighter at top)
        bg_top = tuple(min(1.0, c + 0.08) for c in bg)
        bg_bot = tuple(max(0.0, c - 0.05) for c in bg)
        verts.extend([
            x0, y0, *bg_bot, x1, y0, *bg_bot, x1, y1, *bg_top,
            x0, y0, *bg_bot, x1, y1, *bg_top, x0, y1, *bg_top,
        ])

        # Border (2px)
        bc = border_color if hovered else tuple(c * 0.7 for c in border_color)
        self._add_rect_border(verts, x0, y0, x1, y1, 2, bc)

        # Inner highlight line at top (1px, lighter)
        hl = tuple(min(1.0, c + 0.15) for c in bg)
        hlpy = (1 / h) * 2.0
        verts.extend([
            x0, y1 - hlpy, *hl, x1, y1 - hlpy, *hl, x1, y1, *hl,
            x0, y1 - hlpy, *hl, x1, y1, *hl, x0, y1, *hl,
        ])

        # Label indicator (horizontal bar in center)
        label_w = width * 0.45
        label_h = 5
        lx0 = ((center_x - label_w / 2) / w) * 2.0 - 1.0
        lx1 = ((center_x + label_w / 2) / w) * 2.0 - 1.0
        ly0 = ((center_y - label_h / 2) / h) * 2.0 - 1.0
        ly1 = ((center_y + label_h / 2) / h) * 2.0 - 1.0
        verts.extend([
            lx0, ly0, *label_color, lx1, ly0, *label_color, lx1, ly1, *label_color,
            lx0, ly0, *label_color, lx1, ly1, *label_color, lx0, ly1, *label_color,
        ])

        return verts

    def _add_rect_border(self, verts, x0, y0, x1, y1, thickness_px, color):
        """Add border quads around a rectangle."""
        w, h = self.width, self.height
        bpx = (thickness_px / w) * 2.0
        bpy = (thickness_px / h) * 2.0
        bc = color

        # Top
        verts.extend([
            x0, y1 - bpy, *bc, x1, y1 - bpy, *bc, x1, y1, *bc,
            x0, y1 - bpy, *bc, x1, y1, *bc, x0, y1, *bc,
        ])
        # Bottom
        verts.extend([
            x0, y0, *bc, x1, y0, *bc, x1, y0 + bpy, *bc,
            x0, y0, *bc, x1, y0 + bpy, *bc, x0, y0 + bpy, *bc,
        ])
        # Left
        verts.extend([
            x0, y0, *bc, x0 + bpx, y0, *bc, x0 + bpx, y1, *bc,
            x0, y0, *bc, x0 + bpx, y1, *bc, x0, y1, *bc,
        ])
        # Right
        verts.extend([
            x1 - bpx, y0, *bc, x1, y0, *bc, x1, y1, *bc,
            x1 - bpx, y0, *bc, x1, y1, *bc, x1 - bpx, y1, *bc,
        ])

    def get_button_at(self, mouse_x, mouse_y):
        """Check if mouse position is over a button.

        Args:
            mouse_x: pixel x from left
            mouse_y: pixel y from top (GLFW convention)

        Returns:
            "resume", "quit", or None
        """
        w, h = self.width, self.height
        # Convert GLFW coords (top-left origin) to bottom-left
        my = h - mouse_y

        cx = w / 2
        bw2 = self.BUTTON_WIDTH_PX / 2
        bh2 = self.BUTTON_HEIGHT_PX / 2

        # We need to compute button centers the same way build_vertices does
        # Title position
        panel_h = (self.TITLE_BAR_HEIGHT_PX + 30 +
                   self.BUTTON_HEIGHT_PX * 2 + self.BUTTON_GAP_PX +
                   self.PANEL_PADDING_PX * 2)
        panel_cy = h / 2 + 10
        title_cy = panel_cy + panel_h / 2 - self.PANEL_PADDING_PX - self.TITLE_BAR_HEIGHT_PX / 2

        resume_cy = title_cy - self.TITLE_BAR_HEIGHT_PX / 2 - 30 - self.BUTTON_HEIGHT_PX / 2
        quit_cy = resume_cy - self.BUTTON_HEIGHT_PX / 2 - self.BUTTON_GAP_PX - self.BUTTON_HEIGHT_PX / 2

        # Resume button
        if (cx - bw2 <= mouse_x <= cx + bw2 and
                resume_cy - bh2 <= my <= resume_cy + bh2):
            return "resume"

        # Quit button
        if (cx - bw2 <= mouse_x <= cx + bw2 and
                quit_cy - bh2 <= my <= quit_cy + bh2):
            return "quit"

        return None
