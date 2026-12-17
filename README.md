# Sky Eye – KI-Erkennung für eine Such- und Rettungsdrohne

Diplomarbeit: Eine Drohne mit Raspberry Pi 5 und Hailo-8 AI HAT+ (26 TOPS) erkennt aus der Luft
**Menschen, Fahrzeuge und Tiere** in Echtzeit, speichert Funde mit GPS-Position und meldet Tierfunde
über den Flight Controller im Video-OSD.

## Versionen

| Version | Datum | Datei | Was ist neu |
|---|---|---|---|
| **v1** | Sep 2026 | `detect_animals_people_cars.py` | Erste Erkennung mit der GStreamer-Pipeline aus den Hailo-Beispielen, Klassenfilter für Menschen, Autos, Tiere |
| **v2** | 07.11.2026 | `skyeye_detect.py` | Eigenes Programm: Picamera2 + Hailo direkt, Overlay, CSV-Protokoll |
| **v3** | 26.11.2026 | `skyeye_test.py` | Testmodus (Pi-Kamera, Webcam, Video, Foto), Web-Oberfläche mit Live-Bild, Foto/Video-Aufnahme, automatische Funde pro Flug (`Flug_Datum`), Einsatzkarte (Leaflet), Dateien-Seite, Temperatur, OSD über MSP, Autostart, Tierart-/Rassen-Klassifizierer, Colab-Trainings |
| **v4** | 04.12.2026 | `skyeye_test.py` | Kombi-Modus: eigenes Luftbild-Modell (Mensch/Fahrzeug) und Standardmodell (Tiere) gleichzeitig auf dem Hailo-8 |
| **v5** | 09.12.2026 | `skyeye_test.py` | Livebild verbindet sich nach Tab-Wechsel/Zurück-Taste automatisch neu, hängende Stream-Verbindungen werden freigegeben |
| **v6** | 09.12.2026 | `skyeye_test.py` | Livebild auf der Einsatzkarte (Safari): Stream wird wirklich getrennt, nur eine Verbindung pro Bild, höchstens 2 Streams pro Gerät |
| **v7** | 09.12.2026 | `skyeye_test.py` | Telemetrie-Leiste im Overlay wackelt nicht mehr: feste Feldbreiten, Bildrate nur 2× pro Sekunde aktualisiert |
| **v8** | 17.12.2026 | `skyeye_test.py` | Einsatzkarte zeigt Rahmen + Liste der aktuellen Erkennungen über dem Mini-Livebild; Letterbox statt Verzerren (bessere Personenerkennung); eigene Personen-Schwelle 0,35; Autofokus-Option `--fokus` |
| **v9** | 17.12.2026 | `skyeye_test.py` | Doppelte Rahmen (groß/klein, Mensch+Tier an derselben Stelle) werden entfernt; Fund- und Fotobilder werden sicher geschrieben, bei voller SD-Karte Warnung statt leerer Dateien |
| **v10** | 17.12.2026 | `skyeye_test.py` | Kombi-Modus: Standardmodell liefert zusätzlich Menschen/Fahrzeuge (normale Perspektive), Luftbild-Modell die Sicht von oben – beides zusammengeführt |

Jede Version ist als **Git-Tag** (`v1` … `v10`) markiert – auf GitHub unter *Tags* bzw. über das Branch-/Tag-Menü
auswählbar. Zusätzlich liegen alle Stände im Ordner [`versionen/`](versionen/).

## Aufbau

| Datei / Ordner | Zweck |
|---|---|
| `skyeye_test.py` | Hauptprogramm (läuft auf dem Pi) |
| `skyeye_einrichten.sh` | Einrichtung am Pi: Pakete, UART, Autostart-Dienst, optional WLAN-Hotspot |
| `hailo_kompilieren.sh` | Wandelt ein trainiertes ONNX-Modell in eine `.hef` für den Hailo-8 um (Hailo-Docker) |
| `mac_kamera_stream.py` | Streamt die Mac-Kamera zum Testen ohne Pi-Kamera |
| `training/` | Colab-Notebooks: Katzenrassen, Hunderassen, Wildtiere, Luftbild-Detektor |
| `static/` | Leaflet (Karte), lokal für den Betrieb ohne Internet |
| `web/` | Quelltext der Karten- und Archivseite (im Hauptprogramm eingebettet) |

Trainierte Modelle (`*.onnx`, `*.hef`) sind wegen ihrer Größe nicht im Repository.

## Start

```bash
python3 skyeye_test.py --quelle pi                                   # Pi-Kamera, Standardmodell
python3 skyeye_test.py --quelle drohne.mp4 --schleife                # Testvideo
python3 skyeye_test.py --quelle pi --modell skyeye_luftbild.hef \
        --klassen skyeye_luftbild_klassen.json                       # Kombi-Modus (v4)
```

Weboberfläche: `http://<IP-des-Pi>:8081`

## Hardware

Raspberry Pi 5 · Hailo-8 AI HAT+ · Raspberry Pi Camera Module 3 · GEPRC Taker F405 · HGLRC A2 Pro Air Unit · HGLRC Draco VRX
