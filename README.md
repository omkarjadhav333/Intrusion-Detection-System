# Intrusion Detection System

A professional AI-powered intrusion detection system built on YOLOv8 with
object tracking, multi-zone support, event logging, and multi-channel alerts.

---

## Project structure

```
intrusion_detection/
├── main.py                  ← entry point
├── config.yaml              ← all settings live here
├── requirements.txt
├── analytics.py             ← post-session report
│
├── core/
│   ├── detector.py          ← YOLOv8 + tracking wrapper
│   └── zone_manager.py      ← zone drawing & containment checks
│
├── alerts/
│   └── alert_system.py      ← audio, snapshot, email, Telegram
│
├── utils/
│   ├── config_loader.py     ← YAML loader
│   ├── event_logger.py      ← CSV + SQLite dual logging
│   └── hud.py               ← on-screen overlay renderer
│
├── assets/
│   └── alert.mp3            ← place your alert sound here
│
├── events/                  ← auto-created; snapshots saved here
└── logs/                    ← auto-created; CSV + DB + app.log
```

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Place your alert sound
cp your_alert.mp3 assets/alert.mp3

# 3. Run
python main.py
```

---

## Controls

| Key | Action |
|-----|--------|
| Left-click | Add zone point |
| Right-click | Remove last zone point |
| **ENTER** | Lock zone and start detection |
| **S** | Save a manual snapshot |
| **Q** | Quit |

If you configured multiple zones in `config.yaml`, press **ENTER** after
each zone to cycle to the next one.

---

## Configuration (`config.yaml`)

All settings are in `config.yaml` — no need to touch the code.

Key options:

| Setting | Default | Description |
|---------|---------|-------------|
| `model.weights` | `yolov8n.pt` | Model size: n/s/m/l/x |
| `model.confidence` | `0.50` | Minimum detection confidence |
| `camera.source` | `0` | Webcam index or video path |
| `detection.intruder_classes` | `[person, car, ...]` | What to detect |
| `alerts.cooldown_seconds` | `5` | Gap between audio alerts |
| `alerts.snapshot_on_detection` | `true` | Save JPEG on each alert |
| `notifications.email_enabled` | `false` | Send email alerts |
| `notifications.telegram_enabled` | `false` | Send Telegram alerts |

---

## Email / Telegram setup

Store credentials in a `.env` file (never in `config.yaml`):

```
EMAIL_PASSWORD=your_gmail_app_password
TELEGRAM_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

Load it before running:
```bash
# Linux/macOS
export $(cat .env | xargs) && python main.py

# Windows PowerShell
Get-Content .env | ForEach-Object { $k,$v = $_ -split '='; [System.Environment]::SetEnvironmentVariable($k,$v) }
python main.py
```

---

## Analytics

After a session:
```bash
python analytics.py
# or
python analytics.py --db logs/intrusion_events.db
```

Outputs a text summary and (if matplotlib is installed) saves
`logs/analytics_chart.png`.

---

## Upgrading accuracy

Change `model.weights` in `config.yaml`:

| Model | Speed | Accuracy |
|-------|-------|----------|
| `yolov8n.pt` | Fastest | Lowest |
| `yolov8s.pt` | Fast | Good |
| `yolov8m.pt` | Medium | Better |
| `yolov8l.pt` | Slow | Best (CPU) |

The file downloads automatically on first run.
