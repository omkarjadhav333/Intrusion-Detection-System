"""
zone_manager.py
Handles drawing, storing, and querying detection zones.
Supports multiple named zones, each with its own colour and alert level.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Zone:
    name: str
    points: list[tuple[int, int]] = field(default_factory=list)
    color: tuple[int, int, int] = (0, 0, 255)   # BGR
    alert_level: str = "HIGH"
    locked: bool = False

    # ── geometry helpers ──────────────────────────────────────────────
    def contour(self) -> np.ndarray:
        return np.array(self.points, dtype=np.int32).reshape((-1, 1, 2))

    def contains(self, x: int, y: int) -> bool:
        """Return True if the point (x, y) is inside this zone."""
        if len(self.points) < 3:
            return False
        result = cv2.pointPolygonTest(self.contour(), (float(x), float(y)), False)
        return result >= 0

    def is_valid(self) -> bool:
        return len(self.points) >= 3


class ZoneManager:
    """
    Manages one or more detection zones.

    Usage
    -----
    zm = ZoneManager(zone_configs)
    zm.set_mouse_callback(window_name)   # wire mouse to draw
    zm.lock_current()                    # call on ENTER key
    zm.draw(frame)                       # render on every frame
    active_zones = zm.locked_zones()     # query for detection
    """

    def __init__(self, zone_configs: list[dict]) -> None:
        self._configs = zone_configs
        self._zones: list[Zone] = []
        self._active_idx: int = 0        # zone currently being drawn
        self._drawing: bool = True
        self._init_zones()

    # ── initialisation ────────────────────────────────────────────────
    def _init_zones(self) -> None:
        for cfg in self._configs:
            color = tuple(cfg.get("color", [0, 0, 255]))
            self._zones.append(Zone(
                name=cfg.get("name", f"Zone {len(self._zones)+1}"),
                color=color,
                alert_level=cfg.get("alert_level", "HIGH"),
            ))
        if not self._zones:
            self._zones.append(Zone(name="Zone A"))
        logger.info("ZoneManager initialised with %d zone slot(s)", len(self._zones))

    # ── mouse interaction ─────────────────────────────────────────────
    def set_mouse_callback(self, window_name: str) -> None:
        cv2.setMouseCallback(window_name, self._on_mouse)

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and self._drawing:
            zone = self._current_zone()
            if zone and not zone.locked:
                zone.points.append((x, y))

        elif event == cv2.EVENT_RBUTTONDOWN and self._drawing:
            # right-click removes last point
            zone = self._current_zone()
            if zone and zone.points and not zone.locked:
                zone.points.pop()

    # ── control ───────────────────────────────────────────────────────
    def lock_current(self) -> bool:
        """Lock the active zone. Returns True on success, False if not enough points."""
        zone = self._current_zone()
        if zone is None:
            return False
        if not zone.is_valid():
            logger.warning("Zone '%s' needs at least 3 points — not locked.", zone.name)
            return False

        zone.locked = True
        logger.info("Zone '%s' locked with %d points.", zone.name, len(zone.points))

        # advance to next zone if available
        if self._active_idx + 1 < len(self._zones):
            self._active_idx += 1
        else:
            self._drawing = False
            logger.info("All zones defined. Detection active.")
        return True

    def is_drawing(self) -> bool:
        return self._drawing

    def locked_zones(self) -> list[Zone]:
        return [z for z in self._zones if z.locked]

    def all_ready(self) -> bool:
        """True once at least one zone is locked."""
        return bool(self.locked_zones())

    # ── rendering ─────────────────────────────────────────────────────
    def draw(self, frame: np.ndarray, fill_active: bool = False) -> None:
        """Render all zones onto *frame* in-place."""
        h, w = frame.shape[:2]

        for zone in self._zones:
            if len(zone.points) < 1:
                continue

            pts = np.array(zone.points, dtype=np.int32)

            # fill locked zones semi-transparently
            if zone.locked and len(zone.points) >= 3:
                overlay = frame.copy()
                cv2.fillPoly(overlay, [pts.reshape((-1, 1, 2))], zone.color)
                cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
                cv2.polylines(frame, [pts.reshape((-1, 1, 2))],
                              isClosed=True, color=zone.color, thickness=2)
                # zone label
                cx = int(pts[:, 0].mean())
                cy = int(pts[:, 1].mean())
                self._label(frame, zone.name, cx, cy, zone.color)

            else:
                # still drawing — show line path and dots
                for i in range(len(zone.points) - 1):
                    cv2.line(frame, zone.points[i], zone.points[i + 1], zone.color, 2)
                for pt in zone.points:
                    cv2.circle(frame, pt, 4, zone.color, -1)

        self._draw_hud_hint(frame)

    # ── helpers ───────────────────────────────────────────────────────
    def _current_zone(self) -> Optional[Zone]:
        if 0 <= self._active_idx < len(self._zones):
            return self._zones[self._active_idx]
        return None

    @staticmethod
    def _label(frame: np.ndarray, text: str, cx: int, cy: int,
               color: tuple) -> None:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (cx - tw//2 - 4, cy - th - 4),
                      (cx + tw//2 + 4, cy + 4), (0, 0, 0), -1)
        cv2.putText(frame, text, (cx - tw//2, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    def _draw_hud_hint(self, frame: np.ndarray) -> None:
        if not self._drawing:
            return
        zone = self._current_zone()
        if zone is None:
            return
        hint = (f"Drawing: {zone.name}  |  "
                "LClick=add point  RClick=undo  ENTER=lock zone  Q=quit")
        h = frame.shape[0]
        cv2.rectangle(frame, (0, h - 28), (frame.shape[1], h), (0, 0, 0), -1)
        cv2.putText(frame, hint, (10, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)
