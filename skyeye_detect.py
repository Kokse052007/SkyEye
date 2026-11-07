#!/usr/bin/env python3
"""
Sky Eye – Objekterkennung (Menschen, Autos, Tiere)
Raspberry Pi 5 + Hailo-8 AI HAT+ + Camera Module 3 Wide (IMX708)

Modell: YOLOv8s (COCO), läuft auf dem Hailo-8.
Start:  python3 skyeye_detect.py
Optionen: --threshold 0.45  --headless  --log erkennungen.csv
"""

import argparse
import csv
import time
from datetime import datetime

import cv2
from picamera2 import MappedArray, Picamera2, Preview
from picamera2.devices import Hailo

# ---------------------------------------------------------------------------
# Was erkannt werden soll (COCO-Klassen-ID -> Name, Gruppe)
# ---------------------------------------------------------------------------
ZIELKLASSEN = {
    0:  ("Mensch", "mensch"),
    2:  ("Auto", "fahrzeug"),
    3:  ("Motorrad", "fahrzeug"),
    5:  ("Bus", "fahrzeug"),
    7:  ("LKW", "fahrzeug"),
    14: ("Vogel", "tier"),
    15: ("Katze", "tier"),
    16: ("Hund", "tier"),
    17: ("Pferd", "tier"),
    18: ("Schaf", "tier"),
    19: ("Kuh", "tier"),
    21: ("Baer", "tier"),
}

# Farben (RGB, weil Picamera2 im Overlay RGB liefert)
FARBEN = {
    "mensch":   (255, 0, 0),     # Rot    -> höchste Priorität
    "fahrzeug": (0, 120, 255),   # Blau
    "tier":     (0, 200, 0),     # Grün
}

# Wie das System auf jede Gruppe reagiert
REAKTION = {
    "mensch":   "PERSON GEFUNDEN",
    "fahrzeug": "Fahrzeug erkannt",
    "tier":     "Tier erkannt",
}

MODELL = "/usr/share/hailo-models/yolov8s_h8.hef"

# Letzte Erkennungen (werden im Kamera-Callback gezeichnet)
erkennungen = []


def auswerten(hailo_output, breite, hoehe, schwelle):
    """Hailo-NMS-Ausgabe in eine Liste (name, gruppe, score, box) umwandeln."""
    ergebnis = []
    for klassen_id, detektionen in enumerate(hailo_output):
        if klassen_id not in ZIELKLASSEN:
            continue
        name, gruppe = ZIELKLASSEN[klassen_id]
        for det in detektionen:
            y0, x0, y1, x1, score = det
            if score < schwelle:
                continue
            box = (int(x0 * breite), int(y0 * hoehe),
                   int(x1 * breite), int(y1 * hoehe))
            ergebnis.append((name, gruppe, float(score), box))
    return ergebnis


def zeichnen(request):
    """Rahmen, Beschriftung und Warnbanner ins Kamerabild zeichnen."""
    with MappedArray(request, "main") as m:
        bild = m.array
        for name, gruppe, score, (x0, y0, x1, y1) in erkennungen:
            farbe = FARBEN[gruppe]
            dicke = 4 if gruppe == "mensch" else 2
            cv2.rectangle(bild, (x0, y0), (x1, y1), farbe + (255,), dicke)
            text = f"{name} {score:.0%}"
            cv2.putText(bild, text, (x0 + 5, max(y0 - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, farbe + (255,), 2)

        # Banner oben, sobald ein Mensch im Bild ist
        if any(g == "mensch" for _, g, _, _ in erkennungen):
            anzahl = sum(1 for _, g, _, _ in erkennungen if g == "mensch")
            cv2.rectangle(bild, (0, 0), (bild.shape[1], 45), (255, 0, 0, 255), -1)
            cv2.putText(bild, f"{REAKTION['mensch']} ({anzahl})", (15, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255, 255), 2)


def main():
    global erkennungen

    ap = argparse.ArgumentParser(description="Sky Eye Objekterkennung")
    ap.add_argument("--threshold", type=float, default=0.45,
                    help="Mindest-Konfidenz (Standard 0.45)")
    ap.add_argument("--headless", action="store_true",
                    help="Ohne Vorschaufenster (z. B. im Flug)")
    ap.add_argument("--log", default="erkennungen.csv",
                    help="CSV-Datei für Erkennungen")
    args = ap.parse_args()

    with Hailo(MODELL) as hailo:
        modell_h, modell_b, _ = hailo.get_input_shape()
        video_b, video_h = 1280, 960

        with Picamera2() as kamera:
            haupt = {"size": (video_b, video_h), "format": "XRGB8888"}
            klein = {"size": (modell_b, modell_h), "format": "RGB888"}
            konfig = kamera.create_preview_configuration(
                main=haupt, lores=klein, controls={"FrameRate": 30})
            kamera.configure(konfig)

            if not args.headless:
                kamera.start_preview(Preview.QTGL, x=0, y=0,
                                     width=video_b, height=video_h)
            kamera.pre_callback = zeichnen
            kamera.start()

            letzte_meldung = {}
            with open(args.log, "a", newline="") as f:
                log = csv.writer(f)
                print("Sky Eye läuft – Strg+C zum Beenden")

                try:
                    while True:
                        frame = kamera.capture_array("lores")
                        ausgabe = hailo.run(frame)
                        erkennungen = auswerten(ausgabe, video_b, video_h,
                                                args.threshold)

                        # Reaktion: Meldung pro Gruppe höchstens alle 2 s
                        jetzt = time.time()
                        for name, gruppe, score, box in erkennungen:
                            if jetzt - letzte_meldung.get(gruppe, 0) < 2:
                                continue
                            letzte_meldung[gruppe] = jetzt
                            zeit = datetime.now().strftime("%H:%M:%S")
                            print(f"[{zeit}] {REAKTION[gruppe]}: "
                                  f"{name} ({score:.0%})")
                            log.writerow([zeit, gruppe, name,
                                          f"{score:.2f}", *box])
                            f.flush()
                except KeyboardInterrupt:
                    print("\nBeendet.")


if __name__ == "__main__":
    main()
