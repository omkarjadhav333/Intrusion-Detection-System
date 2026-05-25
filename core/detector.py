"""
detector.py
Wraps YOLOv8 with object tracking, confidence filtering, and per-track
dwell-time measurement inside each zone.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

from core.zone_manager import Zone

logger = logging.getLogger(__name__)


@dataclass
class TrackedObject:
    track_id: int
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]   # x1 y1 x2 y2
    center: tuple[int, int]
    zone_name: Optional[str] = None
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)

    @property
    def dwell_seconds(self) -> float:
        return self.last_seen - self.first_seen

    def update(self, bbox: tuple, center: tuple, confidence: float) -> None:
        self.bbox = bbox
        self.center = center
        self.confidence = confidence
        self.last_seen = time.time()


class Detector:
    """
    Wraps YOLO tracking.  Call detect() each frame to get a list of
    TrackedObject instances that are currently inside any locked zone.
    """

    def __init__(self, cfg: dict) -> None:
        weights = cfg["weights"]
        self._conf   = cfg["confidence"]
        self._iou    = cfg["iou_threshold"]
        self._device = cfg["device"]
        self._classes = None   # set via set_intruder_classes()

        weights_path = Path(__file__).parent.parent / weights
        source = str(weights_path) if weights_path.exists() else weights

        logger.info("Loading YOLO model: %s (device=%s)", source, self._device)
        try:
            self._model = YOLO(source)
        except Exception as exc:
            logger.critical("Failed to load model: %s", exc)
            raise

        # track_id → TrackedObject  (persists across frames)
        self._active: dict[int, TrackedObject] = {}

    # ── configuration ─────────────────────────────────────────────────
    def set_intruder_classes(self, class_names: list[str]) -> None:
        # build set of YOLO class indices for fast lookup
        name_to_id = {v: k for k, v in self._model.names.items()}
        self._classes = {name_to_id[n] for n in class_names if n in name_to_id}
        missing = [n for n in class_names if n not in name_to_id]
        if missing:
            logger.warning("Unknown class names (ignored): %s", missing)
        logger.info("Watching %d class(es): %s", len(self._classes), class_names)

    # ── main detection loop ────────────────────────────────────────────
    def detect(self, frame: np.ndarray,
               zones: list[Zone]) -> list[TrackedObject]:
        """
        Run tracking on *frame*, filter to intruder classes and zone
        membership.  Returns only objects currently inside a zone.
        """
        try:
            results = self._model.track(
                frame,
                conf=self._conf,
                iou=self._iou,
                classes=list(self._classes) if self._classes is not None else None,
                persist=True,
                verbose=False,
                device=self._device,
            )[0]
        except Exception as exc:
            logger.error("Detection error: %s", exc)
            return []

        current_ids: set[int] = set()
        intruders: list[TrackedObject] = []

        if results.boxes is None:
            return []

        for box in results.boxes:
            # some frames return None track ids while tracker initialises
            if box.id is None:
                continue

            track_id = int(box.id[0])
            cls_id   = int(box.cls[0])
            conf     = float(box.conf[0])
            label    = self._model.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy   = (x1 + x2) // 2, (y1 + y2) // 2

            # check which zone (if any) contains this object
            matched_zone: Optional[Zone] = None
            for zone in zones:
                if zone.contains(cx, cy):
                    matched_zone = zone
                    break

            if matched_zone is None:
                # object left all zones — clear dwell timer
                self._active.pop(track_id, None)
                continue

            current_ids.add(track_id)

            if track_id in self._active:
                obj = self._active[track_id]
                obj.update((x1, y1, x2, y2), (cx, cy), conf)
                obj.zone_name = matched_zone.name
            else:
                obj = TrackedObject(
                    track_id=track_id,
                    label=label,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    center=(cx, cy),
                    zone_name=matched_zone.name,
                )
                self._active[track_id] = obj
                logger.debug("New track %d (%s) entered %s",
                             track_id, label, matched_zone.name)

            intruders.append(obj)

        # purge stale tracks (not seen this frame but still stored)
        stale = [tid for tid in self._active if tid not in current_ids]
        for tid in stale:
            self._active.pop(tid)

        return intruders

    # ── drawing ────────────────────────────────────────────────────────
    @staticmethod
    def draw_objects(frame: np.ndarray,
                     objects: list[TrackedObject],
                     show_conf: bool = True,
                     show_track_id: bool = True,
                     show_dwell: bool = True) -> None:
        """Annotate *frame* in-place with bounding boxes and labels."""
        for obj in objects:
            x1, y1, x2, y2 = obj.bbox
            cx, cy = obj.center

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            parts = [obj.label]
            if show_track_id:
                parts.append(f"#{obj.track_id}")
            if show_conf:
                parts.append(f"{obj.confidence:.0%}")
            if show_dwell:
                parts.append(f"{obj.dwell_seconds:.1f}s")

            tag = "  ".join(parts)
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), (0, 0, 0), -1)
            cv2.putText(frame, tag, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1, cv2.LINE_AA)
