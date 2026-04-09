"""
app.py — Capture Layer Interface
=================================
Lance un serveur Flask local qui expose l'interface web
et appelle capture_layer.py pour traiter les fichiers uploadés.

Usage:
    pip install flask
    python app.py
    → ouvre http://localhost:5000
"""

import os
import sys
import json
import datetime
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory

# Assurer que capture_layer.py est dans le même dossier
sys.path.insert(0, str(Path(__file__).parent))
from capture_layer import process_file, CapturedEvent

app = Flask(__name__, static_folder=".")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

EVENTS_FILE = Path("events.jsonl")


def save_event(event: CapturedEvent):
    with open(EVENTS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "event_id":     event.event_id,
            "source_type":  event.source_type,
            "source_path":  event.source_path,
            "captured_at":  event.captured_at,
            "raw_text":     event.raw_text,
            "language_hint":event.language_hint,
            "confidence":   event.confidence,
            "metadata":     event.metadata,
        }, ensure_ascii=False) + "\n")


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "files" not in request.files:
        return jsonify({"error": "Aucun fichier reçu"}), 400

    files = request.files.getlist("files")
    whisper_key = request.form.get("whisper_key", "").strip() or None

    results = []
    for f in files:
        if not f.filename:
            continue

        save_path = UPLOAD_DIR / f.filename
        f.save(save_path)

        try:
            event = process_file(save_path, whisper_api_key=whisper_key)
            save_event(event)
            results.append({
                "event_id":     event.event_id,
                "source_type":  event.source_type,
                "filename":     f.filename,
                "raw_text":     event.raw_text,
                "language_hint":event.language_hint,
                "confidence":   event.confidence,
                "captured_at":  event.captured_at,
                "metadata":     event.metadata,
                "status":       "ok",
            })
        except Exception as e:
            results.append({
                "filename": f.filename,
                "status":   "error",
                "error":    str(e),
            })

    return jsonify(results)


@app.route("/events")
def get_events():
    if not EVENTS_FILE.exists():
        return jsonify([])
    events = []
    for line in EVENTS_FILE.read_text(encoding="utf-8").strip().splitlines():
        try:
            events.append(json.loads(line))
        except Exception:
            pass
    return jsonify(list(reversed(events)))


if __name__ == "__main__":
    print("\n  Capture Layer — Interface web")
    print("  → http://localhost:5000\n")
    app.run(debug=False, port=5000)
