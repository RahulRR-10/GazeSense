"""Full-screen dwell keyboard driven by gaze coordinates.

Implements the complete QWERTY layout with dwell-to-select interaction:
look at a key for 800 ms to type it.
"""

import math
import time

import pygame

# ── Keyboard layout ────────────────────────────────────
KEYS = [
    list("QWERTYUIOP"),
    list("ASDFGHJKL"),
    list("ZXCVBNM") + ["SPACE", "DEL"],
]
DWELL_MS = 800

# ── Colour palette (dark, high-contrast for accessibility) ──
BG            = (12, 12, 28)
TEXT_BAR_BG   = (22, 24, 42)
TEXT_BAR_EDGE = (45, 50, 75)
KEY_BG        = (32, 35, 55)
KEY_EDGE      = (55, 58, 78)
KEY_GAZE_BG   = (15, 55, 85)
KEY_GAZE_EDGE = (0, 150, 210)
KEY_FLASH     = (0, 230, 170)
TEXT_DIM      = (150, 155, 170)
TEXT_BRIGHT   = (235, 237, 245)
ARC_COLOR     = (0, 220, 160)
CURSOR_COLOR  = (255, 75, 75)
LABEL_COLOR   = (80, 85, 110)


class DwellKeyboard:
    """Gaze-driven on-screen keyboard with dwell selection."""

    def __init__(self, screen_w, screen_h):
        self.sw = screen_w
        self.sh = screen_h
        self.text = ""

        # Dwell state
        self.dwell_key = None
        self.dwell_start = None

        # Gaze position (updated from tracking thread)
        self.gaze = (screen_w // 2, screen_h // 2)

        # Hysteresis snap: when set, cursor draws at key center
        self._snap_pos = None

        # Selection flash effect
        self._flash_key = None
        self._flash_end = 0.0

        # Pre-compute key rectangles
        self.key_rects: dict[str, pygame.Rect] = {}
        self._build_layout()

        # Pre-load fonts (pygame must be initialised before this)
        self._font_key = pygame.font.SysFont(
            "Segoe UI", int(self.sh * 0.035), bold=True
        )
        self._font_special = pygame.font.SysFont(
            "Segoe UI", int(self.sh * 0.025), bold=True
        )
        self._font_text = pygame.font.SysFont(
            "Segoe UI", int(self.sh * 0.042)
        )
        self._font_label = pygame.font.SysFont(
            "Segoe UI", int(self.sh * 0.018)
        )

    # ── Layout ─────────────────────────────────────────
    def _build_layout(self):
        key_w = int(self.sw * 0.080)
        key_h = int(self.sh * 0.105)
        gap = int(self.sw * 0.007)

        # Keyboard starts at ~52 % screen height
        top_y = int(self.sh * 0.52)

        for ri, row in enumerate(KEYS):
            widths: list[int] = []
            for k in row:
                if k == "SPACE":
                    widths.append(key_w * 3 + gap * 2)
                elif k == "DEL":
                    widths.append(int(key_w * 1.6))
                else:
                    widths.append(key_w)

            total_w = sum(widths) + gap * (len(row) - 1)
            x = (self.sw - total_w) // 2
            y = top_y + ri * (key_h + gap)

            for ki, k in enumerate(row):
                self.key_rects[k] = pygame.Rect(x, y, widths[ki], key_h)
                x += widths[ki] + gap

    # ── Public API ─────────────────────────────────────
    def update_gaze(self, x, y):
        """Set the current gaze position (called from the tracking thread)."""
        self.gaze = (int(x), int(y))

    def get_key_at(self, x, y):
        """Return the key label under *(x, y)*, or ``None``.

        Uses hysteresis: once a key is being dwelled on, its hit area
        is inflated so brief jitter at the border doesn't reset dwell.
        """
        for key, rect in self.key_rects.items():
            if rect.collidepoint(x, y):
                return key
        if self.dwell_key is not None:
            rect = self.key_rects.get(self.dwell_key)
            if rect:
                margin = int(self.sw * 0.015)
                if rect.inflate(margin * 2, margin * 2).collidepoint(x, y):
                    return self.dwell_key
        return None

    def tick(self):
        """Advance the dwell timer and select a key if dwell threshold is met."""
        key = self.get_key_at(*self.gaze)
        if key == self.dwell_key and key is not None:
            if time.time() - self.dwell_start > DWELL_MS / 1000:
                self._select(key)
                self._flash_key = key
                self._flash_end = time.time() + 0.18
                self.dwell_key = None
                self._snap_pos = None
            else:
                rect = self.key_rects[key]
                if rect.collidepoint(*self.gaze):
                    self._snap_pos = None
                else:
                    self._snap_pos = rect.center
        else:
            self.dwell_key = key
            self.dwell_start = time.time()
            if key is not None:
                rect = self.key_rects[key]
                if not rect.collidepoint(*self.gaze):
                    self._snap_pos = rect.center
                else:
                    self._snap_pos = None
            else:
                self._snap_pos = None

    def _select(self, key):
        if key == "DEL":
            self.text = self.text[:-1]
        elif key == "SPACE":
            self.text += " "
        else:
            self.text += key

    # ── Drawing ────────────────────────────────────────
    def draw(self, surface):
        """Render the full keyboard, text bar and gaze cursor."""
        surface.fill(BG)
        self._draw_text_bar(surface)
        self._draw_keys(surface)
        self._draw_cursor(surface)

    # -- text output bar --------------------------------
    def _draw_text_bar(self, surface):
        mx = int(self.sw * 0.06)
        bar = pygame.Rect(
            mx, int(self.sh * 0.06),
            self.sw - 2 * mx, int(self.sh * 0.11),
        )

        pygame.draw.rect(surface, TEXT_BAR_BG, bar, border_radius=14)
        pygame.draw.rect(surface, TEXT_BAR_EDGE, bar, 2, border_radius=14)

        # "OUTPUT" label above the bar
        lbl = self._font_label.render("OUTPUT", True, LABEL_COLOR)
        surface.blit(lbl, (bar.x + 16, bar.y - lbl.get_height() - 2))

        # Typed text with blinking cursor
        cursor_char = "│" if int(time.time() * 2) % 2 == 0 else " "
        display = self.text + cursor_char
        ts = self._font_text.render(display, True, TEXT_BRIGHT)

        clip_w = bar.width - 30
        ty = bar.centery - ts.get_height() // 2
        if ts.get_width() > clip_w:
            # Show the rightmost portion so the cursor stays visible
            src = pygame.Rect(
                ts.get_width() - clip_w, 0, clip_w, ts.get_height()
            )
            surface.blit(ts, (bar.x + 15, ty), src)
        else:
            surface.blit(ts, (bar.x + 15, ty))

    # -- keys -------------------------------------------
    def _draw_keys(self, surface):
        now = time.time()

        for key, rect in self.key_rects.items():
            is_flash = key == self._flash_key and now < self._flash_end
            is_hover = key == self.dwell_key and not is_flash

            # Colour selection
            if is_flash:
                bg, edge, tc = KEY_FLASH, KEY_FLASH, BG
            elif is_hover:
                bg, edge, tc = KEY_GAZE_BG, KEY_GAZE_EDGE, TEXT_BRIGHT
            else:
                bg, edge, tc = KEY_BG, KEY_EDGE, TEXT_DIM

            # Key body
            pygame.draw.rect(surface, bg, rect, border_radius=10)
            pygame.draw.rect(surface, edge, rect, 2, border_radius=10)

            # Label
            if key in ("SPACE", "DEL"):
                font = self._font_special
                label = key
            else:
                font = self._font_key
                label = key
            ts = font.render(label, True, tc)
            surface.blit(
                ts,
                (rect.centerx - ts.get_width() // 2,
                 rect.centery - ts.get_height() // 2),
            )

            # Dwell progress arc (clockwise from 12 o'clock)
            if is_hover and self.dwell_start:
                progress = min(
                    (now - self.dwell_start) / (DWELL_MS / 1000), 1.0
                )
                if progress > 0.01:
                    rad = min(rect.w, rect.h) // 2 - 5
                    arc_rect = pygame.Rect(
                        rect.centerx - rad, rect.centery - rad,
                        rad * 2, rad * 2,
                    )
                    start = math.pi / 2
                    end = start - progress * 2 * math.pi
                    pygame.draw.arc(
                        surface, ARC_COLOR, arc_rect, end, start, 3
                    )

    # -- gaze cursor ------------------------------------
    def _draw_cursor(self, surface):
        if self._snap_pos is not None:
            gx, gy = self._snap_pos
        else:
            gx, gy = self.gaze

        # Soft glow rings
        for r in range(14, 5, -2):
            s = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
            a = max(8, 50 - (r - 5) * 8)
            pygame.draw.circle(s, (*CURSOR_COLOR, a), (r, r), r)
            surface.blit(s, (gx - r, gy - r))

        # Core dot
        pygame.draw.circle(surface, CURSOR_COLOR, (gx, gy), 4)
