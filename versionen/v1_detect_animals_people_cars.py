#!/usr/bin/env python3
"""
KI-Objekterkennung für Raspberry Pi 5 + Hailo-8 (AI HAT+, 26 TOPS)
====================================================================
Erkennt speziell: Menschen (person), Autos (car) und Tiere
(cat, dog, horse, sheep, cow, bird, bear, elephant, zebra, giraffe)

Basiert auf dem offiziellen "hailo-rpi5-examples" Framework von Hailo
(GStreamer-Pipeline + HailoRT). Dieses Skript ist eine angepasste
Version der detection.py-Pipeline mit Klassen-Filter für dein
Sky-Eye-Projekt.

Voraussetzungen (einmalig auf dem Pi 5 einrichten):
    sudo apt update
    sudo apt install hailo-all
    git clone https://github.com/hailo-ai/hailo-rpi5-examples.git
    cd hailo-rpi5-examples
    ./install.sh
    source setup_env.sh

Danach dieses Skript in den Ordner "hailo-rpi5-examples" legen
(damit die Pfade zu den mitgelieferten .hef-Modellen passen) und mit
    python3 detect_animals_people_cars.py --input rpi
starten (--input rpi = Kamera direkt am Pi, alternativ --input usb
oder ein Videofile als Pfad).
"""

import argparse
import os
import sys
import time
import numpy as np
import cv2
import hailo
import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib

# Aus dem hailo-rpi5-examples Repo (bringt Pipeline-Bausteine mit)
from hailo_rpi_common import (
    get_default_parser,
    QUEUE,
    get_caps_from_pad,
    get_numpy_from_buffer,
    app_callback_class,
)
from detection_pipeline import GStreamerDetectionApp

# ---------------------------------------------------------------------------
# 1) Klassen, die uns interessieren (COCO-Klassennamen wie im HEF-Modell)
# ---------------------------------------------------------------------------
RELEVANT_CLASSES = {
    "person",
    "car",
    "cat", "dog", "horse", "sheep", "cow",
    "bird", "bear", "elephant", "zebra", "giraffe",
}

# Mindest-Konfidenz, unter der eine Erkennung ignoriert wird
CONFIDENCE_THRESHOLD = 0.45


# ---------------------------------------------------------------------------
# 2) Eigene App-Callback-Klasse: hier sammeln wir Zähler / Statistiken
# ---------------------------------------------------------------------------
class UserAppCallback(app_callback_class):
    def __init__(self):
        super().__init__()
        self.frame_count = 0
        self.detections_log = []

    def log_detection(self, label, confidence, bbox):
        self.detections_log.append(
            {
                "frame": self.frame_count,
                "label": label,
                "confidence": round(confidence, 3),
                "bbox": bbox,
                "timestamp": time.time(),
            }
        )


# ---------------------------------------------------------------------------
# 3) Callback, der pro Frame von der GStreamer-Pipeline aufgerufen wird
# ---------------------------------------------------------------------------
def app_callback(pad, info, user_data):
    buffer = info.get_buffer()
    if buffer is None:
        return Gst.PadProbeReturn.OK

    user_data.frame_count += 1
    format_, width, height = get_caps_from_pad(pad)

    # Alle Hailo-Detections aus dem Buffer holen
    roi = hailo.get_roi_from_buffer(buffer)
    detections = roi.get_objects_typed(hailo.HAILO_DETECTION)

    frame = None
    if user_data.use_frame and format_ is not None:
        frame = get_numpy_from_buffer(buffer, format_, width, height)

    relevant_hits = []

    for det in detections:
        label = det.get_label()
        confidence = det.get_confidence()

        # Nur unsere Zielklassen mit ausreichender Konfidenz behalten
        if label not in RELEVANT_CLASSES or confidence < CONFIDENCE_THRESHOLD:
            continue

        bbox = det.get_bbox()
        x_min = bbox.xmin() * width
        y_min = bbox.ymin() * height
        x_max = bbox.xmax() * width
        y_max = bbox.ymax() * height

        relevant_hits.append((label, confidence, (x_min, y_min, x_max, y_max)))
        user_data.log_detection(label, confidence, (x_min, y_min, x_max, y_max))

        if frame is not None:
            color = _color_for_label(label)
            cv2.rectangle(
                frame,
                (int(x_min), int(y_min)),
                (int(x_max), int(y_max)),
                color,
                2,
            )
            cv2.putText(
                frame,
                f"{label} {confidence:.2f}",
                (int(x_min), max(int(y_min) - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

    if relevant_hits:
        summary = ", ".join(f"{l} ({c:.2f})" for l, c, _ in relevant_hits)
        print(f"[Frame {user_data.frame_count}] Erkannt: {summary}")

    if frame is not None:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        user_data.set_frame(frame)

    return Gst.PadProbeReturn.OK


def _color_for_label(label):
    """Farbcodierung: Menschen rot, Autos blau, Tiere grün."""
    if label == "person":
        return (0, 0, 255)
    if label == "car":
        return (255, 0, 0)
    return (0, 200, 0)


# ---------------------------------------------------------------------------
# 4) Main: Standard-Parser aus dem Hailo-Framework + unsere Callback-Klasse
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = get_default_parser()
    parser.add_argument(
        "--hef-path",
        default=None,
        help="Pfad zur .hef-Modelldatei (Standard: mitgeliefertes YOLOv8s COCO-Modell)",
    )
    args = parser.parse_args()

    user_data = UserAppCallback()
    app = GStreamerDetectionApp(app_callback, user_data)
    app.run()
