"""
analytics.py
Generate a quick text + chart report from the SQLite event log.

Usage
-----
  python analytics.py
  python analytics.py --db logs/intrusion_events.db
"""
from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime
from pathlib import Path


def run(db_path: Path) -> None:
    if not db_path.exists():
        print(f"Database not found: {db_path}")
        return

    conn = sqlite3.connect(str(db_path))

    print("\n" + "═" * 52)
    print("  INTRUSION DETECTION — SESSION ANALYTICS")
    print("═" * 52)

    # ── overview ───────────────────────────────────────────────────────
    row = conn.execute("""
        SELECT COUNT(*), COUNT(DISTINCT track_id),
               ROUND(AVG(dwell_secs),2), MAX(dwell_secs)
        FROM events WHERE event_type IN ('ENTRY','INTRUSION')
    """).fetchone()
    print(f"\n  Total events    : {row[0]}")
    print(f"  Unique objects  : {row[1]}")
    print(f"  Avg dwell time  : {row[2]}s")
    print(f"  Max dwell time  : {row[3]}s")

    # ── by class ───────────────────────────────────────────────────────
    print("\n  By object class:")
    for r in conn.execute("""
        SELECT label, COUNT(*) FROM events
        WHERE event_type IN ('ENTRY','INTRUSION')
        GROUP BY label ORDER BY 2 DESC
    """):
        print(f"    {r[0]:<16} {r[1]}")

    # ── by zone ────────────────────────────────────────────────────────
    print("\n  By zone:")
    for r in conn.execute("""
        SELECT zone, COUNT(*) FROM events
        WHERE event_type IN ('ENTRY','INTRUSION')
        GROUP BY zone ORDER BY 2 DESC
    """):
        print(f"    {r[0]:<16} {r[1]}")

    # ── hourly distribution ────────────────────────────────────────────
    print("\n  Hourly distribution:")
    for r in conn.execute("""
        SELECT SUBSTR(timestamp, 12, 2) AS hour, COUNT(*)
        FROM events
        WHERE event_type IN ('ENTRY','INTRUSION')
        GROUP BY hour ORDER BY hour
    """):
        bar = "█" * min(r[1], 40)
        print(f"    {r[0]}:00  {bar} {r[1]}")

    # ── dwell warnings ─────────────────────────────────────────────────
    dwell_warns = conn.execute("""
        SELECT COUNT(*) FROM events WHERE event_type='DWELL_WARN'
    """).fetchone()[0]
    print(f"\n  Dwell warnings  : {dwell_warns}")

    print("\n" + "═" * 52 + "\n")
    conn.close()

    # ── optional: matplotlib chart ────────────────────────────────────
    try:
        import matplotlib.pyplot as plt

        conn2 = sqlite3.connect(str(db_path))
        rows  = conn2.execute("""
            SELECT SUBSTR(timestamp, 12, 2) AS hour, COUNT(*)
            FROM events WHERE event_type IN ('ENTRY','INTRUSION')
            GROUP BY hour ORDER BY hour
        """).fetchall()
        conn2.close()

        if rows:
            hours  = [r[0] + ":00" for r in rows]
            counts = [r[1]          for r in rows]
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(hours, counts, color="#E8593C", edgecolor="none")
            ax.set_title("Intrusion events by hour", fontsize=13)
            ax.set_xlabel("Hour of day")
            ax.set_ylabel("Event count")
            ax.spines[["top", "right"]].set_visible(False)
            plt.tight_layout()
            out = db_path.parent / "analytics_chart.png"
            plt.savefig(out, dpi=150)
            print(f"  Chart saved: {out}")
    except ImportError:
        print("  (Install matplotlib for chart output: pip install matplotlib)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path,
                   default=Path(__file__).parent / "logs" / "intrusion_events.db")
    args = p.parse_args()
    run(args.db)
