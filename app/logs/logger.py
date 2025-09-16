import json
import os
from threading import Lock
from app.config import settings

_lock = Lock()
os.makedirs(os.path.dirname(settings.LOG_FILE), exist_ok=True)
if not os.path.exists(settings.LOG_FILE):
    with open(settings.LOG_FILE, "w", encoding="utf-8") as f:
        json.dump([], f)

def append_log(record: dict):
    with _lock:
        with open(settings.LOG_FILE, "r+", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except Exception:
                data = []
            data.append(record)
            f.seek(0)
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.truncate()

def read_logs():
    with open(settings.LOG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)
