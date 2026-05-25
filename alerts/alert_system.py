"""
alert_system.py
Handles all alert outputs: audio beep, frame snapshot, optional email
and Telegram notifications.  All I/O runs on daemon threads so the main
detection loop is never blocked.
"""
from __future__ import annotations

import logging
import smtplib
import threading
import time
from datetime import datetime
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class AlertSystem:
    """
    Throttled, multi-channel alert dispatcher.

    Parameters
    ----------
    cfg : dict
        The ``alerts`` section from config.yaml.
    notif_cfg : dict
        The ``notifications`` section from config.yaml.
    """

    def __init__(self, cfg: dict, notif_cfg: dict) -> None:
        self._cooldown    = float(cfg.get("cooldown_seconds", 5))
        self._sound_on    = cfg.get("sound_enabled", True)
        self._sound_file  = Path(__file__).parent.parent / cfg.get("sound_file", "")
        self._snap_on     = cfg.get("snapshot_on_detection", True)
        self._snap_dir    = Path(__file__).parent.parent / cfg.get("snapshot_dir", "events")
        self._snap_dir.mkdir(parents=True, exist_ok=True)

        self._email_cfg   = notif_cfg
        self._last_alert  = 0.0
        self._lock        = threading.Lock()

        # lazy-import pygame only if sound is needed
        self._pygame_ok   = False
        if self._sound_on:
            self._init_audio()

    # ── public API ────────────────────────────────────────────────────
    def trigger(self, frame: np.ndarray, summary: str) -> bool:
        """
        Fire all enabled alert channels if the cooldown has elapsed.
        Returns True if an alert was dispatched.
        """
        now = time.time()
        with self._lock:
            if now - self._last_alert < self._cooldown:
                return False
            self._last_alert = now

        snapshot_path: Path | None = None
        if self._snap_on:
            snapshot_path = self._save_snapshot(frame)

        if self._sound_on and self._pygame_ok:
            threading.Thread(target=self._play_sound, daemon=True).start()

        if self._email_cfg.get("email_enabled"):
            threading.Thread(
                target=self._send_email,
                args=(summary, snapshot_path),
                daemon=True,
            ).start()

        if self._email_cfg.get("telegram_enabled"):
            threading.Thread(
                target=self._send_telegram,
                args=(summary, snapshot_path),
                daemon=True,
            ).start()

        logger.info("Alert triggered: %s", summary)
        return True

    def cooldown_remaining(self) -> float:
        elapsed = time.time() - self._last_alert
        return max(0.0, self._cooldown - elapsed)

    # ── audio ─────────────────────────────────────────────────────────
    def _init_audio(self) -> None:
        try:
            import pygame
            pygame.mixer.init()
            self._pygame_ok = True
            logger.info("Audio initialised via pygame.")
        except Exception as exc:
            logger.warning("Audio unavailable (%s). Alerts will be silent.", exc)

    def _play_sound(self) -> None:
        try:
            import pygame
            if self._sound_file.exists():
                pygame.mixer.music.load(str(self._sound_file))
                pygame.mixer.music.play()
                # wait so the daemon thread doesn't die mid-play
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
            else:
                # fallback: system beep
                import os
                if os.name == "nt":
                    import winsound
                    winsound.Beep(1000, 400)
        except Exception as exc:
            logger.debug("Sound play error: %s", exc)

    # ── snapshot ──────────────────────────────────────────────────────
    def _save_snapshot(self, frame: np.ndarray) -> Path | None:
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        path = self._snap_dir / f"intrusion_{ts}.jpg"
        try:
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            logger.info("Snapshot saved: %s", path.name)
            return path
        except Exception as exc:
            logger.error("Snapshot save failed: %s", exc)
            return None

    # ── email ─────────────────────────────────────────────────────────
    def _send_email(self, summary: str, image_path: Path | None) -> None:
        cfg = self._email_cfg
        try:
            msg = MIMEMultipart()
            msg["Subject"] = "⚠ Intrusion Detected"
            msg["From"]    = cfg["sender"]
            msg["To"]      = cfg["recipient"]
            msg.attach(MIMEText(summary, "plain"))

            if image_path and image_path.exists():
                with open(image_path, "rb") as f:
                    img = MIMEImage(f.read(), name=image_path.name)
                msg.attach(img)

            import os
            password = os.getenv("EMAIL_PASSWORD", "")
            with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"]) as srv:
                srv.starttls()
                srv.login(cfg["sender"], password)
                srv.send_message(msg)
            logger.info("Email alert sent to %s", cfg["recipient"])
        except Exception as exc:
            logger.error("Email send failed: %s", exc)

    # ── telegram ──────────────────────────────────────────────────────
    def _send_telegram(self, summary: str, image_path: Path | None) -> None:
        cfg = self._email_cfg
        import os
        token   = os.getenv("TELEGRAM_TOKEN", cfg.get("telegram_token", ""))
        chat_id = os.getenv("TELEGRAM_CHAT_ID", cfg.get("telegram_chat_id", ""))
        if not token or not chat_id:
            logger.warning("Telegram not configured (missing token/chat_id).")
            return
        try:
            import urllib.request, urllib.parse, json
            # send text
            url  = f"https://api.telegram.org/bot{token}/sendMessage"
            data = urllib.parse.urlencode({"chat_id": chat_id, "text": summary}).encode()
            urllib.request.urlopen(url, data)
            # send photo if available
            if image_path and image_path.exists():
                import urllib.request as req
                from email.mime.multipart import MIMEMultipart as MP
                url2 = f"https://api.telegram.org/bot{token}/sendPhoto"
                with open(image_path, "rb") as f:
                    import requests  # optional dependency
                    requests.post(url2, data={"chat_id": chat_id},
                                  files={"photo": f})
            logger.info("Telegram alert sent.")
        except Exception as exc:
            logger.error("Telegram send failed: %s", exc)
