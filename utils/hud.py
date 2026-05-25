"""
hud.py
Renders a professional semi-transparent heads-up display onto the live
frame: status panel, per-zone counters, FPS, cooldown bar, and alerts.
"""
from __future__ import annotations

import time
from collections import deque
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from core.detector import TrackedObject


# Colour palette (BGR)
_RED    = (40,  40,  220)
_GREEN  = (60,  200, 60)
_AMBER  = (0,   180, 230)
_WHITE  = (240, 240, 240)
_LGRAY  = (180, 180, 180)
_BLACK  = (0,   0,   0)
_PANEL  = (20,  20,  20)


class HUD:
    """
    Call HUD.render(frame, ...) once per frame.
    The object keeps a rolling FPS buffer internally.
    """

    def __init__(self, cfg: dict) -> None:
        self._show_fps    = cfg.get("show_fps", True)
        self._show_tid    = cfg.get("show_track_id", True)
        self._show_dwell  = cfg.get("show_dwell_time", True)
        self._show_conf   = cfg.get("show_confidence", True)
        self._opacity     = float(cfg.get("hud_opacity", 0.6))

        self._frame_times: deque[float] = deque(maxlen=30)
        self._alert_flash_until = 0.0

    # ── public ────────────────────────────────────────────────────────
    def render(
        self,
        frame: np.ndarray,
        objects: list["TrackedObject"],
        intrusion_count: int,
        cooldown_remaining: float,
        cooldown_total: float,
        is_drawing: bool,
    ) -> None:
        now = time.time()
        self._frame_times.append(now)

        if is_drawing:
            return   # zone editor handles its own hints

        h, w = frame.shape[:2]
        intruder_active = len(objects) > 0

        # ── red flash border on detection ────────────────────────────
        if intruder_active:
            self._alert_flash_until = now + 0.4
        if now < self._alert_flash_until:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 220), 6)

        # ── top-left status panel ─────────────────────────────────────
        self._draw_panel(frame, objects, intrusion_count,
                         cooldown_remaining, cooldown_total, w)

        # ── bottom bar: FPS + timestamp ───────────────────────────────
        self._draw_bottom_bar(frame, w, h)

        # ── big INTRUSION DETECTED banner ────────────────────────────
        if intruder_active:
            self._draw_alert_banner(frame, objects, w)

    # ── private helpers ───────────────────────────────────────────────
    def _draw_panel(
        self,
        frame: np.ndarray,
        objects: list,
        intrusion_count: int,
        cooldown_rem: float,
        cooldown_total: float,
        w: int,
    ) -> None:
        panel_w = 260
        lines = [
            ("STATUS",  "INTRUSION" if objects else "CLEAR",
             _RED if objects else _GREEN),
            ("EVENTS",  str(intrusion_count),        _WHITE),
            ("IN ZONE", str(len(objects)),            _AMBER if objects else _WHITE),
        ]
        # count by class
        class_counts: dict[str, int] = {}
        for obj in objects:
            class_counts[obj.label] = class_counts.get(obj.label, 0) + 1
        for lbl, cnt in class_counts.items():
            lines.append((lbl.upper(), str(cnt), _LGRAY))

        row_h  = 24
        pad    = 10
        panel_h = pad + len(lines) * row_h + 14 + pad   # +14 for cooldown bar

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), _PANEL, -1)
        cv2.addWeighted(overlay, self._opacity, frame, 1 - self._opacity, 0, frame)

        # border
        cv2.rectangle(frame, (0, 0), (panel_w, panel_h),
                      _RED if objects else (60, 60, 60), 1)

        y = pad + 16
        for key, val, color in lines:
            cv2.putText(frame, key, (pad, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, _LGRAY, 1, cv2.LINE_AA)
            cv2.putText(frame, val, (panel_w - pad - 4, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)
            cv2.line(frame, (pad, y + 4), (panel_w - pad, y + 4),
                     (40, 40, 40), 1)
            y += row_h

        # cooldown progress bar
        bar_x, bar_y = pad, y + 4
        bar_w = panel_w - 2 * pad
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 6),
                      (50, 50, 50), -1)
        if cooldown_total > 0:
            filled = int(bar_w * (1 - cooldown_rem / cooldown_total))
            cv2.rectangle(frame, (bar_x, bar_y),
                          (bar_x + filled, bar_y + 6), _GREEN, -1)
        cv2.putText(frame, "ALERT READY" if cooldown_rem == 0 else
                    f"COOLDOWN {cooldown_rem:.1f}s",
                    (bar_x, bar_y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, _LGRAY, 1, cv2.LINE_AA)

    def _draw_bottom_bar(self, frame: np.ndarray, w: int, h: int) -> None:
        from datetime import datetime
        ts  = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        fps = self._fps()

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 26), (w, h), _PANEL, -1)
        cv2.addWeighted(overlay, self._opacity, frame, 1 - self._opacity, 0, frame)

        cv2.putText(frame, ts, (10, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, _LGRAY, 1, cv2.LINE_AA)
        fps_text = f"FPS  {fps:.1f}"
        (tw, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(frame, fps_text, (w - tw - 10, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    _GREEN if fps >= 20 else _AMBER, 1, cv2.LINE_AA)

    def _draw_alert_banner(
        self, frame: np.ndarray, objects: list, w: int
    ) -> None:
        banner = "!!!  INTRUSION DETECTED  !!!"
        (bw, bh), _ = cv2.getTextSize(
            banner, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
        bx = (w - bw) // 2
        by = 60
        cv2.rectangle(frame, (bx - 8, by - bh - 6),
                      (bx + bw + 8, by + 6), _BLACK, -1)
        cv2.putText(frame, banner, (bx, by),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, _RED, 2, cv2.LINE_AA)

    def _fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        elapsed = self._frame_times[-1] - self._frame_times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._frame_times) - 1) / elapsed
