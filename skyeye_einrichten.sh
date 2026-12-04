#!/bin/bash
# =============================================================================
#  Sky Eye – Einrichtung auf dem Raspberry Pi 5
#
#  Aufruf (im Ordner, in dem skyeye_test.py liegt):
#     bash skyeye_einrichten.sh              -> Pakete, UART, Autostart
#     bash skyeye_einrichten.sh hotspot      -> zusätzlich eigenes 2,4-GHz-WLAN
#     bash skyeye_einrichten.sh hotspot wlan1   (WLAN-Adapter angeben)
#
#  Danach startet Sky Eye bei jedem Einschalten automatisch.
# =============================================================================
set -e
ORDNER="$(cd "$(dirname "$0")" && pwd)"
BENUTZER="$(whoami)"
PROGRAMM="$ORDNER/skyeye_test.py"

# --- Einstellungen für den Autostart (hier anpassen) -------------------------
QUELLE="pi"                    # pi = Kamera am Flachbandkabel (Global Shutter Cam)
OSD_PORT="/dev/ttyAMA0"        # UART an GPIO14/15 -> Flight Controller
OSD_GRUPPEN="tier"             # was in der DJI-Brille erscheint: tier / mensch / fahrzeug
FUNDE="mensch,tier"            # was als Fund gespeichert wird
EIGENES_MODELL=""              # leer = Standard-YOLO; "skyeye_luftbild" = Luftbild-Modell + Standardmodell für Tiere (Kombi)
# ------------------------------------------------------------------------------

if [ ! -f "$PROGRAMM" ]; then
  echo "FEHLER: skyeye_test.py nicht gefunden in $ORDNER"; exit 1
fi

echo "== 1/4  Pakete installieren =="
sudo apt update
sudo apt install -y python3-serial python3-picamera2 python3-opencv ffmpeg fonts-inter

echo "== 2/4  UART für den Flight Controller einschalten (GPIO14 TX / GPIO15 RX) =="
sudo raspi-config nonint do_serial_cons 1      # keine Konsole auf der seriellen Schnittstelle
sudo raspi-config nonint do_serial_hw 0        # serielle Hardware an
grep -q "^dtparam=uart0=on" /boot/firmware/config.txt || \
  echo "dtparam=uart0=on" | sudo tee -a /boot/firmware/config.txt > /dev/null
sudo usermod -aG dialout "$BENUTZER"

MODELL_ARGS=""
if [ -n "$EIGENES_MODELL" ]; then
  [ -f "$ORDNER/$EIGENES_MODELL.hef" ] && [ -f "$ORDNER/${EIGENES_MODELL}_klassen.json" ] || {
    echo "FEHLER: $EIGENES_MODELL.hef oder ${EIGENES_MODELL}_klassen.json fehlt in $ORDNER"; exit 1; }
  MODELL_ARGS="--modell $ORDNER/$EIGENES_MODELL.hef --klassen $ORDNER/${EIGENES_MODELL}_klassen.json"
fi

echo "== 3/4  Autostart-Dienst anlegen =="
sudo tee /etc/systemd/system/skyeye.service > /dev/null <<EOF
[Unit]
Description=Sky Eye – Objekterkennung
After=network-online.target
Wants=network-online.target

[Service]
User=$BENUTZER
WorkingDirectory=$ORDNER
Environment=PYTHONUNBUFFERED=1
ExecStart=/usr/bin/python3 $PROGRAMM --quelle $QUELLE --osd $OSD_PORT --osd-gruppen $OSD_GRUPPEN --funde $FUNDE $MODELL_ARGS
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable skyeye.service

echo "== 4/4  WLAN-Hotspot =="
if [ "$1" = "hotspot" ]; then
  SCHNITTSTELLE="${2:-wlan1}"
  if ! nmcli device status | grep -q "^$SCHNITTSTELLE "; then
    echo "FEHLER: WLAN-Adapter '$SCHNITTSTELLE' nicht gefunden. Vorhanden:"; nmcli device status; exit 1
  fi
  read -rp  "Name des WLANs (z. B. SkyEye): " SSID
  read -rsp "Passwort (mind. 8 Zeichen): " PASSWORT; echo
  sudo nmcli connection delete SkyEye-AP >/dev/null 2>&1 || true
  sudo nmcli connection add type wifi ifname "$SCHNITTSTELLE" con-name SkyEye-AP autoconnect yes \
       ssid "$SSID" mode ap 802-11-wireless.band bg 802-11-wireless.channel 6 \
       ipv4.method shared ipv4.addresses 10.42.0.1/24 \
       wifi-sec.key-mgmt wpa-psk wifi-sec.psk "$PASSWORT"
  sudo nmcli connection up SkyEye-AP
  echo "Hotspot '$SSID' läuft auf $SCHNITTSTELLE (2,4 GHz, Kanal 6). Pi-Adresse: 10.42.0.1"
else
  echo "übersprungen (für eigenes WLAN: bash skyeye_einrichten.sh hotspot wlan1)"
fi

echo
echo "Fertig. Jetzt neu starten:   sudo reboot"
echo "Danach am Laptop:            http://10.42.0.1:8081   (über den Sky-Eye-Hotspot)"
echo "Status prüfen:               systemctl status skyeye"
echo "Live-Meldungen ansehen:      journalctl -u skyeye -f"
