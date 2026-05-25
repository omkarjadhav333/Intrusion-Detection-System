"""
main.py — Intrusion Detection System
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from core.detector       import Detector
from core.zone_manager   import ZoneManager
from alerts.alert_system import AlertSystem
from utils.event_logger  import EventLogger
from utils.config_loader import load as load_config
from utils.hud           import HUD


def _setup_logging(cfg: dict) -> None:
    log_dir = ROOT / cfg.get("log_dir", "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, cfg.get("level", "INFO").upper(), logging.INFO)
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_dir / "app.log", encoding="utf-8"),
    ]
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Intrusion Detection System")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--source", default=None)
    p.add_argument("--model",  default=None)
    return p.parse_args()


def main() -> None:
    args   = _parse_args()
    config = load_config(args.config)

    _setup_logging(config.get("logging", {}))
    log = logging.getLogger("main")
    log.info("=== Intrusion Detection System starting ===")

    if args.source is not None:
        try:
            config.setdefault("camera", {})["source"] = int(args.source)
        except ValueError:
            config.setdefault("camera", {})["source"] = args.source
    if args.model is not None:
        config.setdefault("model", {})["weights"] = args.model

    cam_cfg   = config.get("camera",        {})
    model_cfg = config.get("model",         {})
    det_cfg   = config.get("detection",     {})
    alert_cfg = config.get("alerts",        {})
    notif_cfg = config.get("notifications", {})
    log_cfg   = config.get("logging",       {})
    disp_cfg  = config.get("display",       {})
    zone_cfgs = config.get("zones",         [{"name": "Zone A"}])

    # ── open camera ────────────────────────────────────────────────────
    source = cam_cfg.get("source", 0)
    cap    = cv2.VideoCapture(source)
    if not cap.isOpened():
        log.critical("Cannot open camera/video: %s", source)
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cam_cfg.get("width",  1280))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.get("height", 720))
    cap.set(cv2.CAP_PROP_FPS,          cam_cfg.get("fps_limit", 30))
    log.info("Camera opened: %s", source)

    # ── components ─────────────────────────────────────────────────────
    detector = Detector(model_cfg)
    detector.set_intruder_classes(det_cfg.get("intruder_classes", ["person"]))

    zone_mgr = ZoneManager(zone_cfgs)
    alerts   = AlertSystem(alert_cfg, notif_cfg)
    hud      = HUD(disp_cfg)

    WIN = "Intrusion Detection System"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 720)
    zone_mgr.set_mouse_callback(WIN)

    # ── tracking state ─────────────────────────────────────────────────
    # track_id → { entry_time, zone, label, confidence }
    active_tracks: dict[int, dict] = {}
    intrusion_count  = 0
    intrusion_active = False
    last_intrusion_t = 0.0
    NO_RESET_SECS    = alert_cfg.get("no_intrusion_reset", 3)
    fps_limit        = cam_cfg.get("fps_limit", 30)

    log.info("Ready. Draw your zone(s), then press ENTER to start detection.")

    with EventLogger(log_cfg) as event_log:
        while True:
            t_start = time.perf_counter()

            ret, frame = cap.read()
            if not ret:
                log.warning("Frame read failed.")
                break

            frame = cv2.resize(frame, (
                cam_cfg.get("width",  1280),
                cam_cfg.get("height", 720),
            ))

            zone_mgr.draw(frame)
            objects: list = []
            now = time.time()

            if zone_mgr.all_ready():
                locked  = zone_mgr.locked_zones()
                objects = detector.detect(frame, locked)

                Detector.draw_objects(
                    frame, objects,
                    show_conf=disp_cfg.get("show_confidence", True),
                    show_track_id=disp_cfg.get("show_track_id", True),
                    show_dwell=disp_cfg.get("show_dwell_time", True),
                )

                current_ids = {o.track_id for o in objects}

                # ── ENTRY: track seen for first time in zone ───────────
                for obj in objects:
                    if obj.track_id not in active_tracks:
                        active_tracks[obj.track_id] = {
                            "entry_time": now,
                            "zone":       obj.zone_name or "unknown",
                            "label":      obj.label,
                            "confidence": obj.confidence,
                        }
                        intrusion_count += 1
                        last_intrusion_t = now
                        intrusion_active = True

                        event_log.log_entry(
                            zone=obj.zone_name or "unknown",
                            track_id=obj.track_id,
                            label=obj.label,
                            confidence=obj.confidence,
                        )

                        summary = (f"Intrusion #{intrusion_count}: "
                                   f"{obj.label} #{obj.track_id} entered zone")
                        alerts.trigger(frame.copy(), summary)

                # ── EXIT: track was active but not seen this frame ─────
                exited = set(active_tracks.keys()) - current_ids
                for tid in exited:
                    info = active_tracks.pop(tid)
                    event_log.log_exit(
                        zone=info["zone"],
                        track_id=tid,
                        label=info["label"],
                        confidence=info["confidence"],
                        entry_timestamp=info["entry_time"],
                    )

                # ── reset when zone is clear ───────────────────────────
                if not objects:
                    if intrusion_active and (now - last_intrusion_t > NO_RESET_SECS):
                        intrusion_active = False
                        log.info("Zone clear.")
                else:
                    last_intrusion_t = now

            # ── HUD ────────────────────────────────────────────────────
            hud.render(
                frame,
                objects=objects,
                intrusion_count=intrusion_count,
                cooldown_remaining=alerts.cooldown_remaining(),
                cooldown_total=float(alert_cfg.get("cooldown_seconds", 5)),
                is_drawing=zone_mgr.is_drawing(),
            )

            cv2.imshow(WIN, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                log.info("Quit.")
                break
            elif key == 13:
                zone_mgr.lock_current()
            elif key == ord("s"):
                alerts._save_snapshot(frame)

            elapsed = time.perf_counter() - t_start
            wait    = max(0.0, (1.0 / fps_limit) - elapsed)
            if wait > 0:
                time.sleep(wait)

        # ── log EXIT for anyone still in zone when quitting ────────────
        for tid, info in active_tracks.items():
            event_log.log_exit(
                zone=info["zone"],
                track_id=tid,
                label=info["label"],
                confidence=info["confidence"],
                entry_timestamp=info["entry_time"],
            )

    cap.release()
    cv2.destroyAllWindows()
    stats = event_log.summary()
    if stats:
        log.info("Session summary: %s", stats)
    log.info("=== System shutdown ===")


if __name__ == "__main__":
    main()
