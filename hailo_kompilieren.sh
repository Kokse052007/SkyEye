#!/bin/bash
# =============================================================================
#  Sky Eye – ONNX-Modell für den Hailo-8 kompilieren (.onnx -> .hef)
#
#  Läuft NICHT auf dem Pi und NICHT am Mac, sondern auf einem Linux-PC (x86, z. B. Ubuntu 22.04)
#  im Docker-Container der "Hailo AI Software Suite" (kostenlos nach Anmeldung bei hailo.ai).
#
#  WICHTIG – Version: Für den Hailo-8 braucht ihr eine Suite mit Dataflow Compiler 3.x
#  (die neuen 5.x-Versionen sind nur für Hailo-10). Die HailoRT-Version der Suite sollte zu
#  der auf dem Pi passen – am Pi prüfen mit:   hailortcli --version
#
#  Vorbereitung (in den freigegebenen Ordner des Containers, meist ./shared_with_docker):
#     skyeye_luftbild.onnx            (aus dem Colab-Notebook)
#     kalibrierung.zip                (aus dem Colab-Notebook)
#     hailo_kompilieren.sh            (diese Datei)
#
#  Dann IM Container:
#     cd /local/shared_with_docker
#     bash hailo_kompilieren.sh
#
#  Ergebnis: skyeye_luftbild.hef  -> auf den Pi kopieren
# =============================================================================
set -e
MODELL_ONNX="skyeye_luftbild.onnx"
KLASSEN=2                         # Mensch, Fahrzeug  (muss zur Klassenliste passen)
ZIEL="skyeye_luftbild.hef"
# Ohne NVIDIA-Grafikkarte (z. B. Mac) dauert --performance viele Stunden.
# Schnell (Standard):        bash hailo_kompilieren.sh
# Maximale Geschwindigkeit:  bash hailo_kompilieren.sh performance
EXTRA=""
[ "$1" = "performance" ] && EXTRA="--performance"

command -v hailomz >/dev/null || { echo "FEHLER: hailomz fehlt – läuft das im Hailo-Docker-Container?"; exit 1; }
[ -f "$MODELL_ONNX" ] || { echo "FEHLER: $MODELL_ONNX nicht gefunden"; exit 1; }
[ -f kalibrierung.zip ] || { echo "FEHLER: kalibrierung.zip nicht gefunden"; exit 1; }

echo "== Kalibrierbilder entpacken =="
rm -rf kalibrierung yolov8s.har && mkdir kalibrierung && (cd kalibrierung && unzip -q ../kalibrierung.zip)
echo "   $(ls kalibrierung | wc -l) Bilder"

echo "== Kompilieren für Hailo-8 (dauert ca. 30–90 Minuten) =="
hailomz compile yolov8s \
    --ckpt "$MODELL_ONNX" \
    --hw-arch hailo8 \
    --calib-path kalibrierung/ \
    --classes "$KLASSEN" \
    --start-node-names images \
    --end-node-names /model.22/cv2.0/cv2.0.2/Conv /model.22/cv3.0/cv3.0.2/Conv \
                     /model.22/cv2.1/cv2.1.2/Conv /model.22/cv3.1/cv3.1.2/Conv \
                     /model.22/cv2.2/cv2.2.2/Conv /model.22/cv3.2/cv3.2.2/Conv \
    $EXTRA 2>&1 | tee kompilieren_log.txt
[ "${PIPESTATUS[0]}" = "0" ] || { echo; echo "FEHLER beim Kompilieren – Details in kompilieren_log.txt"; exit 1; }

mv yolov8s.hef "$ZIEL"
echo
echo "Fertig: $ZIEL"
echo "Weiter: auf den Pi kopieren und starten mit"
echo "  python3 skyeye_test.py --quelle pi --modell $ZIEL --klassen skyeye_luftbild_klassen.json"
