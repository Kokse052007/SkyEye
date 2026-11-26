#!/usr/bin/env python3
"""
Sky Eye – MacBook-Kamera als Testkamera
Läuft auf dem MAC. Streamt die eingebaute Kamera als MJPEG übers WLAN.

Start:   python3 mac_kamera_stream.py
Stream:  http://<IP-des-Mac>:8080/stream
"""

import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

PORT = 8080
BREITE, HOEHE = 1280, 720

letztes_bild = None
sperre = threading.Lock()


def kamera_lesen():
    global letztes_bild
    kamera = cv2.VideoCapture(0)
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, BREITE)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, HOEHE)
    if not kamera.isOpened():
        raise SystemExit("Kamera nicht verfügbar – Kamerazugriff für Terminal erlauben "
                         "(Systemeinstellungen → Datenschutz & Sicherheit → Kamera).")
    while True:
        ok, bild = kamera.read()
        if not ok:
            time.sleep(0.05)
            continue
        ok, jpg = cv2.imencode(".jpg", bild, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with sperre:
                letztes_bild = jpg.tobytes()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/stream":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with sperre:
                    jpg = letztes_bild
                if jpg is None:
                    time.sleep(0.05)
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode())
                self.wfile.write(jpg + b"\r\n")
                time.sleep(1 / 30)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


def eigene_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    # macOS erlaubt den Kamerazugriff nur aus dem Haupt-Thread,
    # daher läuft hier der Webserver im Hintergrund und die Kamera vorne.
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Kamera-Stream läuft: http://{eigene_ip()}:{PORT}/stream")
    print("Beenden mit Ctrl+C")
    try:
        kamera_lesen()
    except KeyboardInterrupt:
        print("\nBeendet.")
