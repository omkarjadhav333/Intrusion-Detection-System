"""
event_logger.py
Clean ENTRY/EXIT logging — one row per event, with entry_time, exit_time,
and dwell_seconds columns. Same track_id can appear multiple times if the
person leaves and re-enters the zone.
"""
from __future__ import annotations

import csv
import logging
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class EventLogger:

    def __init__(self, cfg: dict) -> None:
        self._log_dir = Path(__file__).parent.parent / cfg.get("log_dir", "logs")
        self._csv_on  = cfg.get("csv_enabled", True)
        self._db_on   = cfg.get("db_enabled", True)
        self._lock    = threading.Lock()
        self._log_dir.mkdir(parents=True, exist_ok=True)

        self._csv_path = self._log_dir / "intrusion_log.csv"
        self._db_path  = self._log_dir / "intrusion_events.db"

        if self._csv_on:
            self._init_csv()
        if self._db_on:
            self._init_db()

    # ── initialisation ─────────────────────────────────────────────────
    def _init_csv(self) -> None:
        write_header = not self._csv_path.exists()
        self._csv_file   = open(self._csv_path, mode="a", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        if write_header:
            self._csv_writer.writerow([
                "event_type", "date", "entry_time", "exit_time",
                "dwell_seconds", "zone", "track_id", "label", "confidence",
            ])
        logger.info("CSV log: %s", self._csv_path)

    def _init_db(self) -> None:
        self._db_conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._db_conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type    TEXT,
                date          TEXT,
                entry_time    TEXT,
                exit_time     TEXT,
                dwell_seconds REAL,
                zone          TEXT,
                track_id      INTEGER,
                label         TEXT,
                confidence    REAL
            )
        """)
        self._db_conn.commit()
        logger.info("SQLite DB: %s", self._db_path)

    # ── public API ─────────────────────────────────────────────────────
    def log_entry(
        self,
        zone: str,
        track_id: int,
        label: str,
        confidence: float,
    ) -> None:
        now        = datetime.now()
        date_str   = now.strftime("%Y-%m-%d")
        entry_time = now.strftime("%H:%M:%S")

        row = ("ENTRY", date_str, entry_time, "—", 0.0,
               zone, track_id, label, round(confidence, 3))

        self._write(row)
        logger.info("ENTRY  track#%d  %s  zone=%s", track_id, label, zone)

    def log_exit(
        self,
        zone: str,
        track_id: int,
        label: str,
        confidence: float,
        entry_timestamp: float,   # time.time() value recorded at entry
    ) -> None:
        now          = datetime.now()
        date_str     = now.strftime("%Y-%m-%d")
        exit_time    = now.strftime("%H:%M:%S")
        entry_dt     = datetime.fromtimestamp(entry_timestamp)
        entry_time   = entry_dt.strftime("%H:%M:%S")
        dwell        = round((now - entry_dt).total_seconds(), 2)

        row = ("EXIT", date_str, entry_time, exit_time, dwell,
               zone, track_id, label, round(confidence, 3))

        self._write(row)
        logger.info("EXIT   track#%d  %s  zone=%s  dwell=%.1fs",
                    track_id, label, zone, dwell)

    # ── internal write ─────────────────────────────────────────────────
    def _write(self, row: tuple) -> None:
        with self._lock:
            if self._csv_on:
                self._csv_writer.writerow(row)
                self._csv_file.flush()
            if self._db_on:
                self._db_conn.execute(
                    "INSERT INTO events VALUES (NULL,?,?,?,?,?,?,?,?,?)", row)
                self._db_conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                if self._csv_on:
                    self._csv_file.close()
                if self._db_on:
                    self._db_conn.close()
            except Exception as exc:
                logger.warning("Logger close error: %s", exc)

    def summary(self) -> dict:
        if not self._db_on:
            return {}
        try:
            cur = self._db_conn.execute("""
                SELECT
                    COUNT(*)                      AS total_visits,
                    COUNT(DISTINCT track_id)      AS unique_people,
                    ROUND(AVG(dwell_seconds), 2)  AS avg_dwell,
                    MAX(dwell_seconds)            AS max_dwell
                FROM events
                WHERE event_type = 'EXIT'
            """)
            row = cur.fetchone()
            return {
                "total_visits":  row[0],
                "unique_people": row[1],
                "avg_dwell_secs": row[2],
                "max_dwell_secs": row[3],
            }
        except Exception:
            return {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
