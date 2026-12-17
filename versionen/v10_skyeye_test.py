#!/usr/bin/env python3
"""
Sky Eye – Testmodus ohne Pi-Kamera
Läuft auf dem RASPBERRY PI. Nimmt Bilder aus einem Netzwerk-Stream (z. B. MacBook-Kamera),
einer USB-Webcam, einer Videodatei oder einem Foto und wertet sie mit dem Hailo-8 aus.

Beispiele:
  python3 skyeye_test.py --quelle http://192.168.0.140:8080/stream   # MacBook-Kamera
  python3 skyeye_test.py --quelle pi                                  # Pi-Kamera (Flachbandkabel)
  python3 skyeye_test.py --quelle 0                                   # USB-Webcam am Pi
  python3 skyeye_test.py --quelle video.mp4                           # Videodatei
  python3 skyeye_test.py --quelle video.mp4 --schleife --demo-flug 48.24,16.20   # Vorführung
  python3 skyeye_test.py --quelle foto.jpg                            # Einzelbild

Das Ergebnis mit den Rahmen siehst du im Browser (z. B. Safari am Mac):
  http://<IP-des-Pi>:8081      – die Adresse wird beim Start angezeigt.
Dort gibt es Knöpfe für Foto und Videoaufnahme (mit Overlay).
Gespeichert wird auf dem Pi in ~/skyeye_aufnahmen; Download direkt über die Liste im Browser.
Beenden mit Ctrl+C im Terminal.
"""

import argparse
import contextlib
import json
import re
import shutil
import socket
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import cv2
import numpy as np
from picamera2.devices import Hailo

MODELL = "/usr/share/hailo-models/yolov8s_h8.hef"
WEB_PORT = 8081
AUFNAHME_ORDNER = Path.home() / "skyeye_aufnahmen"

ausgabe_jpg = None          # letztes Bild mit Overlay (JPEG)
ausgabe_sperre = threading.Lock()

# Videoaufnahme – wird vom Browser gesteuert, in der Hauptschleife beschrieben
aufnahme = {"aktiv": False, "writer": None, "datei": None, "start": 0.0, "meta": {}}
aufnahme_sperre = threading.Lock()
aktuelle_fps = 15.0

SEITE = """<!doctype html><html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sky Eye – Bodenstation</title>
<style>
:root{--bg:#070c16;--panel:#0b1220;--panel2:#111a2c;--linie:#1e293b;--text:#e2e8f0;--text2:#94a3b8;
 --akzent:#22d3ee;--ok:#22c55e;--warn:#f59e0b;--alarm:#ef4444;--blau:#3b82f6}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header{display:flex;align-items:center;gap:14px;padding:12px 22px;background:var(--panel);border-bottom:1px solid var(--linie)}
.logo{width:22px;height:22px;border:2px solid var(--akzent);border-radius:50%;display:grid;place-items:center}
.logo:after{content:"";width:7px;height:7px;border-radius:50%;background:var(--akzent)}
.marke{font-weight:700;font-size:17px;letter-spacing:.04em}
.unter{color:var(--text2);font-size:12px;letter-spacing:.08em;text-transform:uppercase;padding-left:14px;border-left:1px solid var(--linie)}
nav{display:flex;gap:4px;margin-left:18px;background:var(--bg);padding:3px;border-radius:8px}
nav a{color:var(--text2);text-decoration:none;font-weight:600;font-size:13px;padding:6px 14px;border-radius:6px}
nav a.aktiv{background:var(--panel2);color:var(--text)}
.chips{margin-left:auto;display:flex;gap:8px;flex-wrap:wrap}
.chip{font-size:12px;padding:5px 11px;border:1px solid var(--linie);border-radius:999px;color:var(--text2);white-space:nowrap}
.chip b{color:var(--text);font-weight:600}
main{display:grid;grid-template-columns:minmax(0,1fr) 460px;gap:18px;padding:18px 22px;max-width:1800px;margin:auto}
@media(max-width:1100px){main{grid-template-columns:1fr}}
.karte{background:var(--panel);border:1px solid var(--linie);border-radius:10px;overflow:hidden}
.kopf{display:flex;align-items:center;justify-content:space-between;padding:12px 16px;border-bottom:1px solid var(--linie)}
.titel{font-size:12px;font-weight:600;letter-spacing:.1em;text-transform:uppercase;color:var(--text2)}
.live{display:flex;align-items:center;gap:6px;font-size:12px;font-weight:600;color:var(--ok)}
.live:before{content:"";width:7px;height:7px;border-radius:50%;background:var(--ok);animation:p 1.6s infinite}
@keyframes p{50%{opacity:.25}}
.video{background:#000;display:block;width:100%;aspect-ratio:16/9;object-fit:contain}
.steuerung{display:flex;gap:10px;padding:14px 16px;border-top:1px solid var(--linie);align-items:center;flex-wrap:wrap}
.knopf{display:inline-flex;align-items:center;gap:9px;height:40px;padding:0 18px;border-radius:8px;border:1px solid var(--linie);
 background:var(--panel2);color:var(--text);font:600 13px Inter,-apple-system,sans-serif;letter-spacing:.02em;cursor:pointer;transition:.15s}
.knopf:hover{border-color:#334155;background:#16213a}
.knopf:active{transform:translateY(1px)}
.knopf svg{width:17px;height:17px}
.knopf.primaer{background:var(--akzent);border-color:var(--akzent);color:#04121a}
.knopf.primaer:hover{filter:brightness(1.08)}
.knopf.rec .punkt{width:11px;height:11px;border-radius:50%;background:var(--alarm)}
.knopf.rec.an{background:rgba(239,68,68,.12);border-color:var(--alarm);color:#fecaca}
.knopf.rec.an .punkt{border-radius:2px;animation:p 1s infinite}
.timer{font-variant-numeric:tabular-nums;color:var(--alarm);font-weight:600;display:none}
.knopf.rec.an .timer{display:inline}
.hinweis{margin-left:auto;color:var(--text2);font-size:12px}
.reiter{display:flex;gap:4px;background:var(--bg);padding:3px;border-radius:8px}
.reiter button{border:0;background:none;color:var(--text2);font:600 12px Inter,-apple-system,sans-serif;padding:6px 12px;border-radius:6px;cursor:pointer}
.reiter button.aktiv{background:var(--panel2);color:var(--text)}
.reiter .anz{margin-left:6px;color:var(--text2);font-weight:500}
.tabelle{max-height:calc(100vh - 210px);overflow:auto}
table{width:100%;border-collapse:collapse}
th{position:sticky;top:0;background:var(--panel);text-align:left;font-size:11px;font-weight:600;letter-spacing:.08em;
 text-transform:uppercase;color:var(--text2);padding:9px 12px;border-bottom:1px solid var(--linie)}
td{padding:10px 12px;border-bottom:1px solid var(--linie);vertical-align:middle;font-size:13px}
tr:hover td{background:#0f1830}
.zeit b{display:block;font-weight:600}.zeit span{color:var(--text2);font-size:12px}
.koord{font-variant-numeric:tabular-nums;font-size:12px}.koord a{color:var(--akzent);text-decoration:none}
.leer{color:#475569}
.tags{display:flex;gap:4px;flex-wrap:wrap}
.tag{font-size:11px;font-weight:600;padding:2px 7px;border-radius:4px}
.tag.m{background:rgba(239,68,68,.15);color:#fca5a5}.tag.t{background:rgba(34,197,94,.15);color:#86efac}
.tag.f{background:rgba(59,130,246,.15);color:#93c5fd}
.dl{display:inline-grid;place-items:center;width:32px;height:32px;border-radius:7px;border:1px solid var(--linie);color:var(--text)}
.dl:hover{border-color:var(--akzent);color:var(--akzent)}
.dl svg{width:16px;height:16px}
.nichts{padding:28px;text-align:center;color:var(--text2)}
#toast{position:fixed;bottom:22px;left:50%;transform:translateX(-50%) translateY(20px);opacity:0;transition:.25s;
 background:var(--panel2);border:1px solid var(--linie);border-left:3px solid var(--akzent);padding:11px 18px;border-radius:8px;font-size:13px}
#toast.zeigen{opacity:1;transform:translateX(-50%)}
</style></head><body>
<header>
 <div class="logo"></div><div class="marke">SKY EYE</div><div class="unter">Bodenstation · Objekterkennung</div>
 <nav><a class="aktiv" href="/">Live</a><a href="/karte">Einsatzkarte</a><a href="/dateien">Dateien</a></nav>
 <div class="chips">
  <div class="chip">CPU <b id="cpu">–</b></div>
  <div class="chip">Lüfter <b id="luefter">–</b></div>
  <div class="chip">GPS <b id="gps">–</b></div>
 </div>
</header>
<main>
 <section class="karte">
  <div class="kopf"><div class="titel">Live-Übertragung</div><div class="live">LIVE</div></div>
  <img class="video" data-live alt="Live-Bild">
  <div class="steuerung">
   <button class="knopf primaer" onclick="foto()">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/></svg>
    Foto aufnehmen</button>
   <button class="knopf rec" id="rec" onclick="video()"><span class="punkt"></span><span id="rectext">Aufnahme starten</span>
    <span class="timer" id="timer">00:00</span></button>
   <div class="hinweis">Aufnahmen werden mit Overlay auf dem Pi gespeichert</div>
  </div>
 </section>
 <section class="karte">
  <div class="kopf"><div class="titel">Aufnahmen</div>
   <div class="reiter"><button id="r-videos" class="aktiv" onclick="reiter('videos')">Videos<span class="anz" id="n-videos">0</span></button>
   <button id="r-fotos" onclick="reiter('fotos')">Fotos<span class="anz" id="n-fotos">0</span></button></div></div>
  <div class="tabelle"><table><thead><tr><th>Wann</th><th>Koordinaten</th><th>Erkannt</th><th id="sp">Dauer</th><th></th></tr></thead>
  <tbody id="liste"></tbody></table></div>
 </section>
</main>
<div id="toast"></div>
<script>
let daten={videos:[],fotos:[]}, aktiv='videos', recStart=null;
const dlIcon='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 4v11m0 0l-4-4m4 4l4-4M5 20h14"/></svg>';
function toast(t){const e=document.getElementById('toast');e.textContent=t;e.classList.add('zeigen');clearTimeout(e._t);e._t=setTimeout(()=>e.classList.remove('zeigen'),2600);}
async function post(u){return (await fetch(u,{method:'POST'})).json();}
async function foto(){const d=await post('/foto');toast(d.meldung);laden();}
async function video(){const d=await post('/video');toast(d.meldung);laden();}
function koord(e){if(e.lat==null)return '<span class="leer">kein GPS</span>';
 const f=(v,p,n)=>Math.abs(v).toFixed(5)+'° '+(v>=0?p:n);
 return `<a href="https://www.openstreetmap.org/?mlat=${e.lat}&mlon=${e.lon}#map=17/${e.lat}/${e.lon}" target="_blank">${f(e.lat,'N','S')}<br>${f(e.lon,'E','W')}</a>`;}
function tags(k){if(!k)return '<span class="leer">–</span>';const t=[];
 if(k.mensch)t.push(`<span class="tag m">${k.mensch} Person${k.mensch>1?'en':''}</span>`);
 if(k.tier)t.push(`<span class="tag t">${k.tier} Tier${k.tier>1?'e':''}</span>`);
 if(k.fahrzeug)t.push(`<span class="tag f">${k.fahrzeug} Fahrz.</span>`);
 return t.length?'<div class="tags">'+t.join('')+'</div>':'<span class="leer">nichts</span>';}
function zeichnen(){const l=daten[aktiv];document.getElementById('sp').textContent=aktiv=='videos'?'Dauer':'Größe';
 document.getElementById('liste').innerHTML=l.length?l.map(e=>`<tr><td class="zeit"><b>${e.uhrzeit}</b><span>${e.datum}</span></td>
 <td class="koord">${koord(e)}</td><td>${tags(e.erkannt)}</td><td>${aktiv=='videos'?(e.dauer||'–')+'<br><span class="leer">'+e.groesse+'</span>':e.groesse}</td>
 <td><a class="dl" href="/dateien/${encodeURIComponent(e.name)}" download title="${e.name}">${dlIcon}</a></td></tr>`).join('')
 :`<tr><td colspan="5" class="nichts">Noch keine ${aktiv=='videos'?'Videos':'Fotos'}</td></tr>`;}
function reiter(r){aktiv=r;for(const x of['videos','fotos'])document.getElementById('r-'+x).classList.toggle('aktiv',x==r);zeichnen();}
async function laden(){daten=await (await fetch('/liste')).json();
 document.getElementById('n-videos').textContent=daten.videos.length;document.getElementById('n-fotos').textContent=daten.fotos.length;
 const b=document.getElementById('rec');b.classList.toggle('an',daten.aufnahme);
 document.getElementById('rectext').textContent=daten.aufnahme?'Aufnahme stoppen':'Aufnahme starten';
 recStart=daten.aufnahme?Date.now()-daten.aufnahme_sekunden*1000:null;zeichnen();}
setInterval(()=>{if(recStart){const s=Math.floor((Date.now()-recStart)/1000);
 document.getElementById('timer').textContent=String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0');}},500);
async function status(){try{const d=await (await fetch('/temperatur')).json();
 const c=document.getElementById('cpu');if(d.cpu!=null){c.textContent=d.cpu.toFixed(1)+' °C';
 c.style.color=d.cpu>=80?'var(--alarm)':d.cpu>=70?'var(--warn)':'var(--text)';}
 if(d.luefter!=null)document.getElementById('luefter').textContent=d.luefter+' %';
 document.getElementById('gps').textContent=d.gps?'aktiv':'nicht verbunden';}catch(e){}}
laden();status();setInterval(status,2000);setInterval(laden,10000);
</script>
<script>
/* Live-Stream: genau eine Verbindung pro Bild; beim Verlassen wirklich trennen (Safari), beim Zurückkommen neu */
(function(){
 const LEER='data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==';
 let verbunden=false;
 function bilder(){return document.querySelectorAll('img[data-live]');}
 function verbinden(){if(verbunden||document.hidden)return;verbunden=true;
  bilder().forEach(b=>{b.src='/stream?t='+Date.now();});}
 function trennen(){verbunden=false;bilder().forEach(b=>{b.src=LEER;});}
 document.addEventListener('visibilitychange',()=>{document.hidden?trennen():verbinden();});
 window.addEventListener('pagehide',trennen);
 window.addEventListener('pageshow',verbinden);
 bilder().forEach(b=>b.addEventListener('error',()=>{if(!verbunden)return;
  setTimeout(()=>{if(verbunden&&!document.hidden)b.src='/stream?t='+Date.now();},2000);}));
 verbinden();
})();
</script></body></html>""".encode("utf-8")

KARTE = """<!doctype html><html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sky Eye – Einsatzkarte</title>
<link rel="stylesheet" href="/static/leaflet.css">
<script src="/static/leaflet.js"></script>
<style>
:root{--bg:#070c16;--panel:#0b1220;--panel2:#111a2c;--linie:#1e293b;--text:#e2e8f0;--text2:#94a3b8;
 --akzent:#22d3ee;--ok:#22c55e;--warn:#f59e0b;--alarm:#ef4444;--blau:#3b82f6}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;display:flex;flex-direction:column}
header{display:flex;align-items:center;gap:14px;padding:12px 22px;background:var(--panel);border-bottom:1px solid var(--linie)}
.logo{width:22px;height:22px;border:2px solid var(--akzent);border-radius:50%;display:grid;place-items:center}
.logo:after{content:"";width:7px;height:7px;border-radius:50%;background:var(--akzent)}
.marke{font-weight:700;font-size:17px;letter-spacing:.04em}
.unter{color:var(--text2);font-size:12px;letter-spacing:.08em;text-transform:uppercase;padding-left:14px;border-left:1px solid var(--linie)}
nav{display:flex;gap:4px;margin-left:18px;background:var(--bg);padding:3px;border-radius:8px}
nav a{color:var(--text2);text-decoration:none;font-weight:600;font-size:13px;padding:6px 14px;border-radius:6px}
nav a.aktiv{background:var(--panel2);color:var(--text)}
.chips{margin-left:auto;display:flex;gap:8px;flex-wrap:wrap}
.chip{font-size:12px;padding:5px 11px;border:1px solid var(--linie);border-radius:999px;color:var(--text2);white-space:nowrap}
.chip b{color:var(--text);font-weight:600}
.chip.demo{border-color:var(--warn);color:var(--warn)}
.chip.alarm{border-color:var(--alarm);background:rgba(239,68,68,.12)}
.chip.alarm b{color:#fecaca}
main{flex:1;display:grid;grid-template-columns:minmax(0,1fr) 420px;min-height:0}
@media(max-width:1000px){main{grid-template-columns:1fr;grid-template-rows:60vh auto}}
#karte{height:100%;min-height:420px;background:#0f172a}
aside{background:var(--panel);border-left:1px solid var(--linie);display:flex;flex-direction:column;min-height:0}
.abschnitt{padding:14px 16px;border-bottom:1px solid var(--linie)}
.titel{font-size:12px;font-weight:600;letter-spacing:.1em;text-transform:uppercase;color:var(--text2);display:flex;justify-content:space-between;align-items:center}
.live{display:flex;align-items:center;gap:6px;font-size:11px;font-weight:600;color:var(--ok);letter-spacing:.05em}
.live:before{content:"";width:7px;height:7px;border-radius:50%;background:var(--ok);animation:p 1.6s infinite}
@keyframes p{50%{opacity:.25}}
.mini{width:100%;aspect-ratio:16/9;object-fit:cover;border-radius:6px;background:#000;display:block}
.miniwrap{position:relative;margin-top:10px}.miniwrap canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.jetzt{margin-top:8px;display:flex;flex-wrap:wrap;gap:6px;min-height:22px;font-size:12px}
.jetzt span{padding:3px 8px;border-radius:999px;background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.12)}
.jetzt i{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px;vertical-align:middle}
.jetzt .leer{background:none;border:none;opacity:.5;padding-left:0}
.kennzahlen{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:10px}
.zahl{background:var(--panel2);border:1px solid var(--linie);border-radius:8px;padding:9px 10px}
.zahl span{display:block;font-size:10px;letter-spacing:.08em;color:var(--text2);text-transform:uppercase}
.zahl b{font-size:20px;font-weight:700}
.filter{display:flex;gap:4px;background:var(--bg);padding:3px;border-radius:8px}
.filter button{border:0;background:none;color:var(--text2);font:600 12px Inter,-apple-system,sans-serif;padding:5px 10px;border-radius:6px;cursor:pointer}
.filter button.aktiv{background:var(--panel2);color:var(--text)}
.liste{flex:1;overflow:auto}
.fund{display:flex;gap:12px;padding:11px 16px;border-bottom:1px solid var(--linie);cursor:pointer;transition:background .15s}
.fund:hover,.fund.gewaehlt{background:#0f1830}
.fund img{width:104px;height:58px;object-fit:cover;border-radius:5px;flex:none;background:#000}
.fund .info{min-width:0;flex:1}
.fund .kopf{display:flex;align-items:center;gap:7px}
.marke-k{font-size:10px;font-weight:700;letter-spacing:.06em;padding:2px 6px;border-radius:3px;color:#fff}
.m{background:var(--alarm)}.t{background:var(--ok)}.f{background:var(--blau)}
.fund .name{font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.fund .meta{color:var(--text2);font-size:12px;margin-top:3px;font-variant-numeric:tabular-nums}
.fund .proz{margin-left:auto;font-weight:600;font-variant-numeric:tabular-nums}
.nichts{padding:30px 16px;text-align:center;color:var(--text2)}
.kartenknoepfe{position:absolute;top:12px;left:56px;z-index:500;display:flex;gap:8px}
.kk{height:34px;padding:0 13px;border-radius:7px;border:1px solid var(--linie);background:rgba(11,18,32,.92);color:var(--text);
 font:600 12px Inter,-apple-system,sans-serif;cursor:pointer}
.kk.an{border-color:var(--akzent);color:var(--akzent)}
.kartenwrap{position:relative;min-height:0}
/* Leaflet im dunklen Stil */
.leaflet-container{font-family:inherit;background:#0f172a}
.leaflet-popup-content-wrapper,.leaflet-popup-tip{background:var(--panel);color:var(--text);border:1px solid var(--linie)}
.leaflet-popup-content{margin:10px}
.leaflet-popup-content img{width:280px;border-radius:5px;display:block;margin-bottom:8px}
.pop-t{font-weight:700;font-size:14px}.pop-m{color:var(--text2);font-size:12px;font-variant-numeric:tabular-nums}
.leaflet-control-layers{background:var(--panel);color:var(--text);border:1px solid var(--linie)!important}
.leaflet-bar a{background:var(--panel);color:var(--text);border-color:var(--linie)}
.leaflet-control-attribution{background:rgba(11,18,32,.8)!important;color:var(--text2)}
.leaflet-control-attribution a{color:var(--text2)}
.drohne{width:20px;height:20px;border-radius:50%;background:var(--akzent);border:3px solid #fff;box-shadow:0 0 0 0 rgba(34,211,238,.7);animation:ring 1.8s infinite}
@keyframes ring{70%{box-shadow:0 0 0 18px rgba(34,211,238,0)}100%{box-shadow:0 0 0 0 rgba(34,211,238,0)}}
.fundpunkt{border-radius:50%;border:2px solid #fff;box-shadow:0 1px 4px rgba(0,0,0,.6)}
.fundpunkt.neu{animation:neu 1s 4}
@keyframes neu{50%{transform:scale(1.8)}}
.keinkarte{position:absolute;inset:0;display:none;place-items:center;color:var(--text2);text-align:center;padding:30px;z-index:400}
.flugwahl{display:flex;align-items:center;gap:8px;margin-left:14px}
.flugwahl select{appearance:none;-webkit-appearance:none;background:var(--panel2) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='6'%3E%3Cpath d='M1 1l4 4 4-4' stroke='%2394a3b8' fill='none' stroke-width='1.5'/%3E%3C/svg%3E") no-repeat right 11px center;
 color:var(--text);border:1px solid var(--linie);border-radius:7px;height:32px;padding:0 30px 0 11px;font:600 12px Inter,-apple-system,sans-serif;cursor:pointer}
.flugwahl .kk{height:32px}
.chip.archiv{border-color:#64748b;color:#cbd5e1}
.ikon{display:inline-grid;place-items:center;width:30px;height:30px;border-radius:7px;border:1px solid var(--linie);background:var(--panel2);color:var(--text2);cursor:pointer}
.ikon:hover{border-color:var(--alarm);color:var(--alarm)}
.ikon svg{width:15px;height:15px}
.titel-r{display:flex;gap:8px;align-items:center}
.fund{position:relative}
.fund .weg{position:absolute;right:12px;bottom:10px;opacity:0;transition:.15s;width:26px;height:26px}
.fund:hover .weg{opacity:1}
.fund:hover .proz{visibility:visible}
.schleier{position:fixed;inset:0;background:rgba(2,6,15,.72);backdrop-filter:blur(3px);display:none;place-items:center;z-index:2000}
.schleier.offen{display:grid}
#frage{z-index:2100}
.dialog{background:var(--panel);border:1px solid var(--linie);border-radius:12px;width:min(440px,92vw);padding:22px;box-shadow:0 20px 60px rgba(0,0,0,.5)}
.dialog.breit{width:min(860px,94vw);padding:0}
.dialog h3{margin:0 0 8px;font-size:16px}
.dialog p{margin:0 0 20px;color:var(--text2)}
.dialog .knoepfe{display:flex;justify-content:flex-end;gap:10px}
.btn{height:36px;padding:0 16px;border-radius:8px;border:1px solid var(--linie);background:var(--panel2);color:var(--text);font:600 13px Inter,-apple-system,sans-serif;cursor:pointer}
.btn:hover{border-color:#334155}
.btn.gefahr{background:var(--alarm);border-color:var(--alarm);color:#fff}
.btn.gefahr:hover{filter:brightness(1.08)}
.btn.klein{height:30px;padding:0 11px;font-size:12px}
.btn.klein.gefahr{background:rgba(239,68,68,.12);color:#fca5a5;border-color:rgba(239,68,68,.45)}
.btn:disabled{opacity:.35;cursor:not-allowed}
.vkopf{display:flex;justify-content:space-between;align-items:center;padding:16px 20px;border-bottom:1px solid var(--linie)}
.vkopf h3{margin:0}
.vtab{max-height:60vh;overflow:auto}
.vtab table{width:100%;border-collapse:collapse}
.vtab th{position:sticky;top:0;background:var(--panel);text-align:left;font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--text2);padding:9px 14px;border-bottom:1px solid var(--linie);font-weight:600}
.vtab td{padding:11px 14px;border-bottom:1px solid var(--linie);font-size:13px;font-variant-numeric:tabular-nums}
.vtab tr.gewaehlt td{background:#0f1830}
.vtab .name b{display:block}.vtab .name span{color:var(--text2);font-size:12px}
.badge{font-size:10px;font-weight:700;letter-spacing:.06em;padding:2px 6px;border-radius:3px;background:rgba(34,197,94,.15);color:#86efac;margin-left:6px}
.aktionen{display:flex;gap:6px;justify-content:flex-end}
.vfuss{padding:12px 20px;color:var(--text2);font-size:12px}
#toast{position:fixed;bottom:22px;left:50%;transform:translateX(-50%) translateY(20px);opacity:0;transition:.25s;z-index:1000;
 background:var(--panel2);border:1px solid var(--linie);border-left:3px solid var(--alarm);padding:11px 18px;border-radius:8px;font-size:13px}
#toast.zeigen{opacity:1;transform:translateX(-50%)}
</style></head><body>
<header>
 <div class="logo"></div><div class="marke">SKY EYE</div><div class="unter">Bodenstation · Einsatzkarte</div>
 <nav><a href="/">Live</a><a class="aktiv" href="/karte">Einsatzkarte</a><a href="/dateien">Dateien</a></nav>
 <div class="flugwahl"><select id="flugwahl" onchange="flugWechseln(this.value)"></select>
  <button class="kk" onclick="verwaltungOeffnen()">Flüge verwalten</button></div>
 <div class="chips">
  <div class="chip demo" id="demo" style="display:none">SIMULIERTER FLUG</div>
  <div class="chip archiv" id="archiv" style="display:none">ARCHIV · nur Ansicht</div>
  <div class="chip" id="chip-pers">Personen <b id="c-pers">0</b></div>
  <div class="chip">GPS <b id="c-gps">–</b></div>
  <div class="chip">CPU <b id="c-cpu">–</b></div>
 </div>
</header>
<main>
 <div class="kartenwrap">
  <div id="karte"></div>
  <div class="kartenknoepfe">
   <button class="kk an" id="folgen" onclick="folgenUmschalten()">Drohne folgen</button>
   <button class="kk" onclick="alleZeigen()">Alle Funde zeigen</button>
  </div>
  <div class="keinkarte" id="keinkarte">Kartenbibliothek konnte nicht geladen werden.<br>Der anzeigende Rechner braucht beim ersten Laden Internet<br>(oder Leaflet im Ordner „static“ auf dem Pi).</div>
 </div>
 <aside>
  <div class="abschnitt">
   <div class="titel">Live-Bild <span class="live">LIVE</span></div>
   <div class="miniwrap"><img class="mini" data-live alt="Live"><canvas id="minirahmen"></canvas></div>
   <div class="jetzt" id="jetzt"><span class="leer">Gerade nichts erkannt</span></div>
   <div class="kennzahlen">
    <div class="zahl"><span>Funde</span><b id="k-funde">0</b></div>
    <div class="zahl"><span>Personen</span><b id="k-pers" style="color:var(--alarm)">0</b></div>
    <div class="zahl"><span>Tiere</span><b id="k-tiere" style="color:var(--ok)">0</b></div>
   </div>
  </div>
  <div class="abschnitt"><div class="titel">Funde
   <div class="titel-r"><button class="ikon" title="Alle Funde dieses Flugs löschen" onclick="alleFundeLoeschen()">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6"/></svg></button>
   <div class="filter"><button class="aktiv" data-f="alle" onclick="filtern(this)">Alle</button>
   <button data-f="mensch" onclick="filtern(this)">Personen</button><button data-f="tier" onclick="filtern(this)">Tiere</button></div></div></div></div>
  <div class="liste" id="liste"></div>
 </aside>
</main>
<div id="toast"></div>
<div class="schleier" id="frage"><div class="dialog"><h3 id="frage-t"></h3><p id="frage-x"></p>
 <div class="knoepfe"><button class="btn" id="frage-nein">Abbrechen</button><button class="btn gefahr" id="frage-ja">Löschen</button></div></div></div>
<div class="schleier" id="verwaltung" onclick="if(event.target==this)verwaltungSchliessen()"><div class="dialog breit">
 <div class="vkopf"><h3>Flüge verwalten</h3><button class="btn klein" onclick="verwaltungSchliessen()">Schließen</button></div>
 <div class="vtab"><table><thead><tr><th>Flug</th><th>Funde</th><th>Personen</th><th>Fotos</th><th>Videos</th><th>Größe</th><th></th></tr></thead>
 <tbody id="vliste"></tbody></table></div>
 <div class="vfuss">Gespeichert auf dem Pi unter ~/skyeye_aufnahmen/Flug_… · Gelöschte Flüge können nicht wiederhergestellt werden.</div>
</div></div>
<script>
const FARBE={mensch:'#ef4444',tier:'#22c55e',fahrzeug:'#3b82f6'};
const KURZ={mensch:['PERSON','m'],tier:['TIER','t'],fahrzeug:['FAHRZEUG','f']};
let karte=null, drohne=null, linie=null, marker={}, bekannt=null, folgen=true, filter='alle', funde=[], gewaehlt=null;
let flug='', aktuellerFlug='', fluege=[], ersteAnsicht=true;
const bildUrl=f=>`/funde/${encodeURIComponent(f.flug)}/${encodeURIComponent(f.bild)}`;
const muell='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6"/></svg>';

function bestaetigen(titel,text,knopf='Löschen'){return new Promise(ok=>{
 const s=document.getElementById('frage');document.getElementById('frage-t').textContent=titel;
 document.getElementById('frage-x').textContent=text;document.getElementById('frage-ja').textContent=knopf;s.classList.add('offen');
 const fertig=w=>{s.classList.remove('offen');ok(w);};
 document.getElementById('frage-ja').onclick=()=>fertig(true);document.getElementById('frage-nein').onclick=()=>fertig(false);});}
async function post(u){const r=await fetch(u,{method:'POST',cache:'no-store'});
 const d=await r.json().catch(()=>({}));if(!r.ok)d.fehler=d.fehler||'Löschen fehlgeschlagen ('+r.status+')';return d;}
const flugText=f=>`${f.datum} · ${f.uhrzeit}`;

async function fluegeLaden(){
 try{fluege=(await (await fetch('/fluege',{cache:'no-store'})).json()).fluege;}catch(e){return;}
 const a=fluege.find(f=>f.aktuell);aktuellerFlug=a?a.name:'';
 const sel=document.getElementById('flugwahl');
 sel.innerHTML=fluege.map(f=>`<option value="${f.aktuell?'':f.name}">${f.aktuell?'● Aktueller Flug · '+f.uhrzeit:'Flug '+flugText(f)} (${f.funde})</option>`).join('');
 sel.value=flug;verwaltungZeichnen();}
function verwaltungZeichnen(){
 document.getElementById('vliste').innerHTML=fluege.length?fluege.map(f=>`<tr class="${(f.aktuell?'':f.name)==flug?'gewaehlt':''}">
  <td class="name"><b>${f.datum} · ${f.uhrzeit}${f.aktuell?'<span class="badge">LÄUFT</span>':''}</b><span>${f.name}</span></td>
  <td>${f.funde}</td><td>${f.personen}</td><td>${f.fotos}</td><td>${f.videos}</td><td>${f.groesse}</td>
  <td><div class="aktionen"><button class="btn klein" onclick="flugWechseln('${f.aktuell?'':f.name}');verwaltungSchliessen()">Anzeigen</button>
  <button class="btn klein gefahr" ${f.aktuell?'disabled title="Der laufende Flug kann nicht gelöscht werden"':''} onclick="flugLoeschen('${f.name}')">Löschen</button></div></td></tr>`).join('')
  :'<tr><td colspan="7" class="nichts">Keine Flüge gespeichert</td></tr>';}
function verwaltungOeffnen(){fluegeLaden();document.getElementById('verwaltung').classList.add('offen');}
function verwaltungSchliessen(){document.getElementById('verwaltung').classList.remove('offen');}
async function flugLoeschen(name){const f=fluege.find(x=>x.name==name);
 if(!await bestaetigen('Flug löschen?',`Der Flug vom ${flugText(f)} wird mit allen ${f.funde} Funden, ${f.fotos} Fotos und ${f.videos} Videos (${f.groesse}) endgültig vom Pi gelöscht.`,'Flug löschen'))return;
 const d=await post(`/flug/${encodeURIComponent(name)}/loeschen`);toast(d.meldung||d.fehler);
 if(flug==name)flugWechseln('');else fluegeLaden();}
function karteLeeren(){for(const m of Object.values(marker))if(karte)karte.removeLayer(m);marker={};
 if(drohne&&karte){karte.removeLayer(drohne);drohne=null;}if(linie)linie.setLatLngs([]);bekannt=null;gewaehlt=null;}
async function flugWechseln(name){flug=name;karteLeeren();ersteAnsicht=true;
 folgen=!name;document.getElementById('folgen').classList.toggle('an',folgen);await aktualisieren();fluegeLaden();}
async function alleFundeLoeschen(){if(!funde.length){toast('Keine Funde zum Löschen');return;}
 if(!await bestaetigen('Alle Funde löschen?',`${funde.length} Funde dieses Flugs werden mit ihren Snapshots endgültig gelöscht. Die Flugspur bleibt erhalten.`,'Funde löschen'))return;
 const d=await post('/funde/loeschen'+(flug?'?flug='+encodeURIComponent(flug):''));toast(d.meldung||d.fehler);
 for(const m of Object.values(marker))if(karte)karte.removeLayer(m);marker={};funde=[];liste();await aktualisieren();fluegeLaden();}
async function fundLoeschen(ev,bild){ev.stopPropagation();const f=funde.find(x=>x.bild==bild);
 if(!await bestaetigen('Fund löschen?',`${f.name} (${pct(f.score)}) vom ${f.datum} ${f.uhrzeit} wird gelöscht.`))return;
 const d=await post(`/fund/${encodeURIComponent(f.flug)}/${encodeURIComponent(bild)}/loeschen`);
 if(d.fehler){toast(d.fehler);return;}
 funde=funde.filter(x=>x.bild!=bild);if(marker[bild]&&karte){karte.removeLayer(marker[bild]);delete marker[bild];}liste();
 toast('Fund gelöscht');await aktualisieren();fluegeLaden();}
const pct=v=>Math.round(v*100)+' %';
const koord=(a,b)=>a==null?'ohne GPS':`${Math.abs(a).toFixed(5)}° ${a>=0?'N':'S'}, ${Math.abs(b).toFixed(5)}° ${b>=0?'E':'W'}`;

function toast(t){if(!t)return;const e=document.getElementById('toast');e.textContent=t;e.classList.add('zeigen');clearTimeout(e._t);e._t=setTimeout(()=>e.classList.remove('zeigen'),4000);}

function karteStarten(){
 if(typeof L==='undefined'){document.getElementById('keinkarte').style.display='grid';return;}
 karte=L.map('karte',{zoomControl:true}).setView([47.6,14.1],7);
 const osm=L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'© OpenStreetMap-Mitwirkende'});
 const sat=L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom:19,attribution:'Bilder © Esri, Maxar, Earthstar Geographics'});
 sat.addTo(karte);
 L.control.layers({'Satellit':sat,'Karte':osm},null,{position:'topright'}).addTo(karte);
 L.control.scale({imperial:false}).addTo(karte);
 linie=L.polyline([],{color:'#22d3ee',weight:3,opacity:.85,dashArray:'6 6'}).addTo(karte);
 karte.on('dragstart',()=>{folgen=false;document.getElementById('folgen').classList.remove('an');});
}
function folgenUmschalten(){folgen=!folgen;document.getElementById('folgen').classList.toggle('an',folgen);if(folgen&&drohne)karte.panTo(drohne.getLatLng());}
function alleZeigen(){if(!karte)return;const p=funde.filter(f=>f.lat!=null).map(f=>[f.lat,f.lon]);
 if(drohne)p.push(drohne.getLatLng());if(p.length){folgen=false;document.getElementById('folgen').classList.remove('an');karte.fitBounds(p,{padding:[60,60],maxZoom:18});}}
function filtern(b){filter=b.dataset.f;document.querySelectorAll('.filter button').forEach(x=>x.classList.toggle('aktiv',x==b));liste();markerZeigen();}

function popup(f){return `<img src="${bildUrl(f)}"><div class="pop-t">${f.name} · ${pct(f.score)}</div>
 <div class="pop-m">${f.datum} ${f.uhrzeit}<br>${koord(f.lat,f.lon)}${f.anzahl>1?'<br>'+f.anzahl+' gleichzeitig im Bild':''}</div>`;}
function markerZeigen(){if(!karte)return;for(const [k,m] of Object.entries(marker)){
 const f=funde.find(x=>x.bild==k);const sicht=f&&(filter=='alle'||f.gruppe==filter);
 if(sicht&&!karte.hasLayer(m))m.addTo(karte);if(!sicht&&karte.hasLayer(m))karte.removeLayer(m);}}
function waehlen(bild){const f=funde.find(x=>x.bild==bild);gewaehlt=bild;liste();
 if(f&&karte&&f.lat!=null){folgen=false;document.getElementById('folgen').classList.remove('an');
  karte.flyTo([f.lat,f.lon],Math.max(karte.getZoom(),18),{duration:.8});marker[bild].openPopup();}}
function liste(){const l=funde.filter(f=>filter=='alle'||f.gruppe==filter);
 document.getElementById('liste').innerHTML=l.length?l.map(f=>`<div class="fund${f.bild==gewaehlt?' gewaehlt':''}" onclick="waehlen('${f.bild}')">
  <img src="${bildUrl(f)}" loading="lazy"><div class="info"><div class="kopf">
  <span class="marke-k ${KURZ[f.gruppe][1]}">${KURZ[f.gruppe][0]}</span><span class="name">${f.name}</span><span class="proz">${pct(f.score)}</span></div>
  <div class="meta">${f.uhrzeit} · ${f.datum}</div><div class="meta">${koord(f.lat,f.lon)}</div></div>
  <button class="ikon weg" title="Fund löschen" onclick="fundLoeschen(event,'${f.bild}')">${muell}</button></div>`).join('')
  :'<div class="nichts">Noch keine Funde.<br>Funde werden automatisch angelegt, sobald eine Person oder ein Tier erkannt wird.</div>';}

async function aktualisieren(){
 let d;try{d=await (await fetch('/lage'+(flug?'?flug='+encodeURIComponent(flug):''),{cache:'no-store'})).json();}catch(e){return;}
 const archiv=!d.aktuell;document.getElementById('archiv').style.display=archiv?'':'none';
 document.getElementById('folgen').style.display=archiv?'none':'';
 // Kopf + Kennzahlen
 document.getElementById('demo').style.display=d.demo?'':'none';
 document.getElementById('c-gps').textContent=archiv?'–':d.position?(d.demo?'simuliert':'aktiv'):'nicht verbunden';
 if(d.cpu!=null){const c=document.getElementById('c-cpu');c.textContent=d.cpu.toFixed(1)+' °C';
  c.style.color=d.cpu>=80?'var(--alarm)':d.cpu>=70?'var(--warn)':'';}
 const np=d.funde.filter(f=>f.gruppe=='mensch').length;
 document.getElementById('c-pers').textContent=np;document.getElementById('chip-pers').classList.toggle('alarm',np>0);
 document.getElementById('k-funde').textContent=d.funde.length;document.getElementById('k-pers').textContent=np;
 document.getElementById('k-tiere').textContent=d.funde.filter(f=>f.gruppe=='tier').length;
 // neue Funde melden
 const neu=bekannt&&!archiv?d.funde.filter(f=>!bekannt.has(f.bild)):[];
 if(neu.length){const f=neu[0];toast(`Neuer Fund: ${f.name} (${pct(f.score)}) · ${koord(f.lat,f.lon)}`);}
 bekannt=new Set(d.funde.map(f=>f.bild));funde=d.funde;liste();
 if(!karte)return;
 // Drohne + Spur
 if(d.position){const p=[d.position[0],d.position[1]];
  if(!drohne){drohne=L.marker(p,{icon:L.divIcon({className:'',html:'<div class="drohne"></div>',iconSize:[20,20],iconAnchor:[10,10]}),zIndexOffset:1000})
   .bindTooltip('Drohne').addTo(karte);karte.setView(p,17);} else drohne.setLatLng(p);
  if(folgen)karte.panTo(p,{animate:true});}
 linie.setLatLngs(d.spur);
 if(archiv&&drohne){karte.removeLayer(drohne);drohne=null;}
 const vorhanden=new Set(d.funde.map(f=>f.bild));
 for(const b of Object.keys(marker))if(!vorhanden.has(b)){karte.removeLayer(marker[b]);delete marker[b];}
 // Fund-Marker
 for(const f of d.funde){if(f.lat==null||marker[f.bild])continue;
  const gr=f.gruppe=='mensch'?18:14, ist_neu=neu.includes(f);
  marker[f.bild]=L.marker([f.lat,f.lon],{icon:L.divIcon({className:'',iconSize:[gr,gr],iconAnchor:[gr/2,gr/2],
   html:`<div class="fundpunkt${ist_neu?' neu':''}" style="width:${gr}px;height:${gr}px;background:${FARBE[f.gruppe]}"></div>`})})
   .bindPopup(popup(f),{maxWidth:300}).on('click',()=>{gewaehlt=f.bild;liste();});}
 markerZeigen();
 if(ersteAnsicht&&(archiv||!d.position)){ersteAnsicht=false;const p=d.funde.filter(f=>f.lat!=null).map(f=>[f.lat,f.lon]).concat(d.spur);
  if(p.length)karte.fitBounds(p,{padding:[60,60],maxZoom:18});}
 else if(d.position)ersteAnsicht=false;
}
karteStarten();fluegeLaden();aktualisieren();setInterval(aktualisieren,2000);setInterval(fluegeLaden,15000);
/* Erkennungen live über das kleine Bild zeichnen (im Mini-Bild wären die Rahmen des Overlays zu klein) */
const GFARBE={mensch:'#ff4d4f',tier:'#2ecc71',fahrzeug:'#3d8bfd'};
async function jetztErkannt(){if(document.hidden)return;
 let d;try{d=await (await fetch('/erkennungen',{cache:'no-store'})).json();}catch(e){return;}
 const c=document.getElementById('minirahmen'),r=c.getBoundingClientRect(),dpr=window.devicePixelRatio||1;
 c.width=r.width*dpr;c.height=r.height*dpr;const g=c.getContext('2d');g.scale(dpr,dpr);g.clearRect(0,0,r.width,r.height);
 g.lineWidth=2;g.font='600 11px Inter,system-ui,sans-serif';
 for(const e of d.liste){const f=GFARBE[e.gruppe]||'#fff',[x0,y0,x1,y1]=e.box;
  const X=x0*r.width,Y=y0*r.height,W=(x1-x0)*r.width,H=(y1-y0)*r.height;
  g.strokeStyle=f;g.strokeRect(X,Y,W,H);const t=e.name+' '+Math.round(e.score*100)+'%',tw=g.measureText(t).width+8;
  g.fillStyle=f;g.fillRect(X,Math.max(0,Y-15),tw,15);g.fillStyle='#fff';g.fillText(t,X+4,Math.max(11,Y-4));}
 const j=document.getElementById('jetzt');
 j.innerHTML=d.liste.length?d.liste.map(e=>`<span><i style="background:${GFARBE[e.gruppe]||'#fff'}"></i>${e.name} ${Math.round(e.score*100)}%</span>`).join(''):'<span class="leer">Gerade nichts erkannt</span>';}
setInterval(jetztErkannt,500);
document.addEventListener('keydown',e=>{if(e.key=='Escape'){verwaltungSchliessen();document.getElementById('frage-nein').click();}});
</script>
<script>
/* Live-Stream: genau eine Verbindung pro Bild; beim Verlassen wirklich trennen (Safari), beim Zurückkommen neu */
(function(){
 const LEER='data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==';
 let verbunden=false;
 function bilder(){return document.querySelectorAll('img[data-live]');}
 function verbinden(){if(verbunden||document.hidden)return;verbunden=true;
  bilder().forEach(b=>{b.src='/stream?t='+Date.now();});}
 function trennen(){verbunden=false;bilder().forEach(b=>{b.src=LEER;});}
 document.addEventListener('visibilitychange',()=>{document.hidden?trennen():verbinden();});
 window.addEventListener('pagehide',trennen);
 window.addEventListener('pageshow',verbinden);
 bilder().forEach(b=>b.addEventListener('error',()=>{if(!verbunden)return;
  setTimeout(()=>{if(verbunden&&!document.hidden)b.src='/stream?t='+Date.now();},2000);}));
 verbinden();
})();
</script></body></html>
""".encode("utf-8")

ARCHIV = """<!doctype html><html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sky Eye – Dateien</title>
<style>
:root{--bg:#070c16;--panel:#0b1220;--panel2:#111a2c;--linie:#1e293b;--text:#e2e8f0;--text2:#94a3b8;
 --akzent:#22d3ee;--ok:#22c55e;--warn:#f59e0b;--alarm:#ef4444;--blau:#3b82f6}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header{display:flex;align-items:center;gap:14px;padding:12px 22px;background:var(--panel);border-bottom:1px solid var(--linie);position:sticky;top:0;z-index:50}
.logo{width:22px;height:22px;border:2px solid var(--akzent);border-radius:50%;display:grid;place-items:center}
.logo:after{content:"";width:7px;height:7px;border-radius:50%;background:var(--akzent)}
.marke{font-weight:700;font-size:17px;letter-spacing:.04em}
.unter{color:var(--text2);font-size:12px;letter-spacing:.08em;text-transform:uppercase;padding-left:14px;border-left:1px solid var(--linie)}
nav{display:flex;gap:4px;margin-left:18px;background:var(--bg);padding:3px;border-radius:8px}
nav a{color:var(--text2);text-decoration:none;font-weight:600;font-size:13px;padding:6px 14px;border-radius:6px}
nav a.aktiv{background:var(--panel2);color:var(--text)}
.chips{margin-left:auto;display:flex;gap:8px}
.chip{font-size:12px;padding:5px 11px;border:1px solid var(--linie);border-radius:999px;color:var(--text2);white-space:nowrap}
.chip b{color:var(--text);font-weight:600}
main{max-width:1600px;margin:auto;padding:20px 22px 40px}
.leiste{display:flex;align-items:center;gap:12px;margin-bottom:18px;flex-wrap:wrap}
.pfad{display:flex;align-items:center;gap:6px;font-size:15px;font-weight:600;min-width:0;flex-wrap:wrap}
.pfad a{color:var(--text2);text-decoration:none;cursor:pointer;padding:4px 8px;border-radius:6px}
.pfad a:hover{background:var(--panel2);color:var(--text)}
.pfad a.hier{color:var(--text);cursor:default;background:none}
.pfad .sep{color:#475569}
.rechts{margin-left:auto;display:flex;gap:8px;align-items:center}
.filter{display:flex;gap:4px;background:var(--panel);border:1px solid var(--linie);padding:3px;border-radius:8px}
.filter button{border:0;background:none;color:var(--text2);font:600 12px Inter,-apple-system,sans-serif;padding:6px 12px;border-radius:6px;cursor:pointer}
.filter button.aktiv{background:var(--panel2);color:var(--text)}
.btn{height:34px;padding:0 14px;border-radius:8px;border:1px solid var(--linie);background:var(--panel2);color:var(--text);font:600 13px Inter,-apple-system,sans-serif;cursor:pointer;display:inline-flex;align-items:center;gap:7px;text-decoration:none}
.btn:hover{border-color:#334155}
.btn svg{width:15px;height:15px}
.btn.gefahr{background:var(--alarm);border-color:var(--alarm);color:#fff}
.abschnitt{font-size:12px;font-weight:600;letter-spacing:.1em;text-transform:uppercase;color:var(--text2);margin:22px 0 12px;display:flex;gap:10px;align-items:center}
.abschnitt span{font-weight:500;letter-spacing:0;text-transform:none;color:#64748b}
.raster{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:16px}
.karte{background:var(--panel);border:1px solid var(--linie);border-radius:10px;overflow:hidden;cursor:pointer;transition:.15s;position:relative}
.karte:hover{border-color:#334155;transform:translateY(-2px);box-shadow:0 8px 24px rgba(0,0,0,.35)}
.bildfeld{aspect-ratio:16/10;background:#050a14;position:relative;overflow:hidden}
.bildfeld img{width:100%;height:100%;object-fit:cover;display:block}
.mosaik{display:grid;grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr;gap:2px;height:100%}
.mosaik img{width:100%;height:100%;object-fit:cover}
.ordnersymbol{position:absolute;inset:0;display:grid;place-items:center;color:#334155}
.ordnersymbol svg{width:64px;height:64px}
.ordnerlasche{position:absolute;left:10px;top:10px;display:flex;align-items:center;gap:6px;background:rgba(11,18,32,.88);border:1px solid var(--linie);
 border-radius:6px;padding:4px 8px;font-size:11px;font-weight:600;color:var(--text)}
.ordnerlasche svg{width:13px;height:13px;color:var(--akzent)}
.laeuft{position:absolute;right:10px;top:10px;font-size:10px;font-weight:700;letter-spacing:.06em;padding:3px 7px;border-radius:4px;background:var(--ok);color:#04150a}
.play{position:absolute;inset:0;display:grid;place-items:center}
.play div{width:44px;height:44px;border-radius:50%;background:rgba(11,18,32,.75);border:1px solid rgba(255,255,255,.25);display:grid;place-items:center}
.play svg{width:18px;height:18px;margin-left:3px;color:#fff}
.typ{position:absolute;left:10px;bottom:10px;font-size:10px;font-weight:700;letter-spacing:.06em;padding:3px 7px;border-radius:4px;color:#fff}
.typ.bild{background:rgba(59,130,246,.9)}.typ.video{background:rgba(239,68,68,.9)}.typ.fund{background:rgba(34,197,94,.9)}
.info{padding:11px 13px}
.info b{display:block;font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.info span{display:block;color:var(--text2);font-size:12px;margin-top:2px;font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.aktionen{position:absolute;right:8px;bottom:62px;display:flex;gap:6px;opacity:0;transition:.15s}
.karte:hover .aktionen{opacity:1}
.ik{width:30px;height:30px;border-radius:7px;border:1px solid var(--linie);background:rgba(11,18,32,.92);color:var(--text);display:grid;place-items:center;cursor:pointer}
.ik:hover{border-color:var(--akzent);color:var(--akzent)}
.ik.weg:hover{border-color:var(--alarm);color:var(--alarm)}
.ik svg{width:15px;height:15px}
.leer{padding:60px 20px;text-align:center;color:var(--text2);border:1px dashed var(--linie);border-radius:10px}
/* Betrachter */
.schleier{position:fixed;inset:0;background:rgba(2,6,15,.86);backdrop-filter:blur(4px);display:none;z-index:2000}
.schleier.offen{display:flex;flex-direction:column}
.bkopf{display:flex;align-items:center;gap:12px;padding:14px 22px;border-bottom:1px solid var(--linie);background:var(--panel)}
.bkopf .titel b{display:block}.bkopf .titel span{color:var(--text2);font-size:12px}
.bkopf .rechts{display:flex;gap:8px}
.bmitte{flex:1;display:flex;align-items:center;justify-content:center;position:relative;min-height:0;padding:20px 70px}
.bmitte img,.bmitte video{max-width:100%;max-height:100%;border-radius:6px;box-shadow:0 20px 60px rgba(0,0,0,.6);background:#000}
.pfeil{position:absolute;top:50%;transform:translateY(-50%);width:44px;height:44px;border-radius:50%;border:1px solid var(--linie);background:rgba(11,18,32,.9);color:var(--text);cursor:pointer;display:grid;place-items:center}
.pfeil:hover{border-color:var(--akzent);color:var(--akzent)}
.pfeil svg{width:18px;height:18px}
.pfeil.l{left:16px}.pfeil.r{right:16px}
.hinweis{position:absolute;bottom:14px;left:50%;transform:translateX(-50%);color:var(--text2);font-size:12px;background:rgba(11,18,32,.9);padding:6px 12px;border-radius:6px;display:none}
#frage{z-index:2100;align-items:center;justify-content:center}
.dialog{background:var(--panel);border:1px solid var(--linie);border-radius:12px;width:min(440px,92vw);padding:22px;box-shadow:0 20px 60px rgba(0,0,0,.5)}
.dialog h3{margin:0 0 8px;font-size:16px}.dialog p{margin:0 0 20px;color:var(--text2)}
.dialog .knoepfe{display:flex;justify-content:flex-end;gap:10px}
#toast{position:fixed;bottom:22px;left:50%;transform:translateX(-50%) translateY(20px);opacity:0;transition:.25s;z-index:3000;
 background:var(--panel2);border:1px solid var(--linie);border-left:3px solid var(--akzent);padding:11px 18px;border-radius:8px;font-size:13px}
#toast.zeigen{opacity:1;transform:translateX(-50%)}
</style></head><body>
<header>
 <div class="logo"></div><div class="marke">SKY EYE</div><div class="unter">Bodenstation · Dateien</div>
 <nav><a href="/">Live</a><a href="/karte">Einsatzkarte</a><a class="aktiv" href="/dateien">Dateien</a></nav>
 <div class="chips"><div class="chip">Belegt <b id="belegt">–</b></div><div class="chip">Frei auf dem Pi <b id="frei">–</b></div></div>
</header>
<main>
 <div class="leiste">
  <div class="pfad" id="pfad"></div>
  <div class="rechts">
   <div class="filter" id="filter"><button class="aktiv" data-f="alle">Alle</button><button data-f="bild">Fotos</button><button data-f="video">Videos</button></div>
   <button class="btn" onclick="laden()" title="Aktualisieren"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7"/></svg>Aktualisieren</button>
  </div>
 </div>
 <div id="inhalt"></div>
</main>
<div class="schleier" id="betrachter">
 <div class="bkopf"><div class="titel"><b id="b-name"></b><span id="b-meta"></span></div>
  <div class="rechts"><a class="btn" id="b-dl">
   <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 4v11m0 0l-4-4m4 4l4-4M5 20h14"/></svg>Herunterladen</a>
   <button class="btn" onclick="aktuellLoeschen()"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/></svg>Löschen</button>
   <button class="btn" onclick="schliessen()">Schließen</button></div></div>
 <div class="bmitte" id="b-mitte">
  <button class="pfeil l" onclick="blaettern(-1)"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M15 5l-7 7 7 7"/></svg></button>
  <div id="b-medien" style="display:contents"></div>
  <button class="pfeil r" onclick="blaettern(1)"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M9 5l7 7-7 7"/></svg></button>
  <div class="hinweis" id="b-hinweis">Dieses Video kann der Browser nicht abspielen – bitte herunterladen und z. B. mit VLC öffnen.</div>
 </div>
</div>
<div class="schleier" id="frage"><div class="dialog"><h3 id="frage-t"></h3><p id="frage-x"></p>
 <div class="knoepfe"><button class="btn" id="frage-nein">Abbrechen</button><button class="btn gefahr" id="frage-ja">Löschen</button></div></div></div>
<div id="toast"></div>
<script>
const I={
 ordner:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>',
 dl:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 4v11m0 0l-4-4m4 4l4-4M5 20h14"/></svg>',
 weg:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6"/></svg>',
 play:'<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7 4l13 8-13 8z"/></svg>'};
let pfad='', daten=null, filter='alle', liste=[], index=-1;
const enc=p=>p.split('/').map(encodeURIComponent).join('/');
const esc=t=>String(t).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function toast(t){if(!t)return;const e=document.getElementById('toast');e.textContent=t;e.classList.add('zeigen');clearTimeout(e._t);e._t=setTimeout(()=>e.classList.remove('zeigen'),2800);}
function bestaetigen(t,x){return new Promise(ok=>{const s=document.getElementById('frage');
 document.getElementById('frage-t').textContent=t;document.getElementById('frage-x').textContent=x;s.classList.add('offen');
 const f=w=>{s.classList.remove('offen');ok(w);};document.getElementById('frage-ja').onclick=()=>f(true);document.getElementById('frage-nein').onclick=()=>f(false);});}

function oeffnenPfad(p){pfad=p;history.replaceState(null,'','/dateien'+(p?'?pfad='+encodeURIComponent(p):''));laden();}
async function laden(){
 const r=await fetch('/api/ordner'+(pfad?'?pfad='+encodeURIComponent(pfad):''),{cache:'no-store'});
 if(!r.ok){pfad='';return laden();}
 daten=await r.json();document.getElementById('belegt').textContent=daten.speicher;document.getElementById('frei').textContent=daten.frei;
 zeichnen();}
function anzeigename(o){return o.titel||o.name;}
function pfadleiste(){const teile=pfad?pfad.split('/'):[];let html=`<a onclick="oeffnenPfad('')" class="${teile.length?'':'hier'}">Aufnahmen</a>`;
 teile.forEach((t,i)=>{const p=teile.slice(0,i+1).join('/');const n=/^Flug_/.test(t)?t.replace('Flug_','Flug '):t=='funde'?'Funde':t;
  html+=`<span class="sep">/</span><a class="${i==teile.length-1?'hier':''}" onclick="oeffnenPfad('${esc(p)}')">${esc(n)}</a>`;});
 document.getElementById('pfad').innerHTML=html;}
function ordnerKarte(o){
 const v=o.vorschau;let bild;
 if(v.length>=4)bild=`<div class="mosaik">${v.map(p=>`<img src="/vorschau/${enc(p)}" loading="lazy">`).join('')}</div>`;
 else if(v.length)bild=`<img src="/vorschau/${enc(v[0])}" loading="lazy">`;
 else bild=`<div class="ordnersymbol">${I.ordner}</div>`;
 return `<div class="karte" onclick="oeffnenPfad('${esc(o.pfad)}')"><div class="bildfeld">${bild}
  <div class="ordnerlasche">${I.ordner}${o.name=='funde'?'Funde':'Ordner'}</div>${o.aktuell?'<div class="laeuft">LÄUFT</div>':''}</div>
  ${o.aktuell?'':`<div class="aktionen"><div class="ik weg" title="Ordner löschen" onclick="loeschen(event,'${esc(o.pfad)}',true)">${I.weg}</div></div>`}
  <div class="info"><b>${esc(anzeigename(o))}</b><span>${o.anzahl} Dateien · ${o.groesse}</span><span>${esc(o.name)}</span></div></div>`;}
function dateiKarte(d,i){
 const fund=/^fund_/.test(d.name), typ=d.typ=='video'?['video','VIDEO']:fund?['fund','FUND']:['bild','FOTO'];
 return `<div class="karte" onclick="zeigen(${i})"><div class="bildfeld"><img src="/vorschau/${enc(d.pfad)}" loading="lazy">
  ${d.typ=='video'?`<div class="play"><div>${I.play}</div></div>`:''}<div class="typ ${typ[0]}">${typ[1]}</div></div>
  <div class="aktionen"><a class="ik" title="Herunterladen" href="/datei/${enc(d.pfad)}?download=1" onclick="event.stopPropagation()">${I.dl}</a>
  <div class="ik weg" title="Löschen" onclick="loeschen(event,'${esc(d.pfad)}',false)">${I.weg}</div></div>
  <div class="info"><b>${esc(d.name)}</b><span>${d.datum} · ${d.groesse}</span></div></div>`;}
function zeichnen(){
 pfadleiste();
 liste=daten.dateien.filter(d=>filter=='alle'||d.typ==filter);
 let html='';
 if(daten.ordner.length)html+=`<div class="abschnitt">${pfad?'Ordner':'Flüge'} <span>${daten.ordner.length}</span></div><div class="raster">${daten.ordner.map(ordnerKarte).join('')}</div>`;
 if(liste.length)html+=`<div class="abschnitt">${pfad?'Dateien':'Ältere Aufnahmen (ohne Flug)'} <span>${liste.length}</span></div><div class="raster">${liste.map(dateiKarte).join('')}</div>`;
 if(!html)html='<div class="leer">Dieser Ordner ist leer.</div>';
 document.getElementById('inhalt').innerHTML=html;}
function zeigen(i){index=i;const d=liste[i];if(!d)return;
 document.getElementById('b-name').textContent=d.name;document.getElementById('b-meta').textContent=`${d.datum} · ${d.groesse}`;
 document.getElementById('b-dl').href=`/datei/${enc(d.pfad)}?download=1`;
 const m=document.getElementById('b-medien'), h=document.getElementById('b-hinweis');h.style.display='none';
 if(d.typ=='video'){m.innerHTML=`<video src="/datei/${enc(d.pfad)}" controls autoplay playsinline></video>`;
  m.querySelector('video').onerror=()=>h.style.display='block';}
 else m.innerHTML=`<img src="/datei/${enc(d.pfad)}">`;
 document.getElementById('betrachter').classList.add('offen');}
function schliessen(){document.getElementById('betrachter').classList.remove('offen');document.getElementById('b-medien').innerHTML='';}
function blaettern(r){if(!liste.length)return;zeigen((index+r+liste.length)%liste.length);}
async function loeschen(ev,p,istOrdner){if(ev)ev.stopPropagation();
 const name=p.split('/').pop();
 if(!await bestaetigen(istOrdner?'Ordner löschen?':'Datei löschen?',istOrdner?`Der Ordner „${name}“ wird mit allen Fotos, Videos und Funden endgültig vom Pi gelöscht.`:`„${name}“ wird endgültig vom Pi gelöscht.`))return false;
 const r=await fetch('/api/loeschen?pfad='+encodeURIComponent(p),{method:'POST',cache:'no-store'});
 const d=await r.json().catch(()=>({fehler:'Löschen fehlgeschlagen ('+r.status+')'}));toast(d.meldung||d.fehler);await laden();return !d.fehler;}
async function aktuellLoeschen(){const d=liste[index];if(!d)return;
 if(await loeschen(null,d.pfad,false)){if(!liste.length)schliessen();else zeigen(Math.min(index,liste.length-1));}}
document.getElementById('filter').onclick=e=>{const b=e.target.closest('button');if(!b)return;filter=b.dataset.f;
 document.querySelectorAll('#filter button').forEach(x=>x.classList.toggle('aktiv',x==b));zeichnen();};
document.addEventListener('keydown',e=>{if(!document.getElementById('betrachter').classList.contains('offen'))return;
 if(e.key=='Escape')schliessen();if(e.key=='ArrowLeft')blaettern(-1);if(e.key=='ArrowRight')blaettern(1);});
pfad=new URLSearchParams(location.search).get('pfad')||'';laden();
</script></body></html>
""".encode("utf-8")

STATIC_ORDNER = Path(__file__).with_name("static")
LEAFLET_CDN = "https://unpkg.com/leaflet@1.9.4/dist/"



# ---------------------------------------------------------------------------
# GPS – vorerst feste Testposition (--position), später vom Flight Controller
# ---------------------------------------------------------------------------
test_position = None          # (lat, lon) aus --position
demo_flug = None              # {"start": (lat, lon), "t0": Startzeit} aus --demo-flug

# Suchmuster für den Demo-Flug ("Rasenmäher"-Muster, wie bei echten Suchflügen)
DEMO_GESCHWINDIGKEIT = 6.0    # m/s
DEMO_BAHNLAENGE = 180.0       # m
DEMO_BAHNABSTAND = 30.0       # m
DEMO_BAHNEN = 6


def demo_position():
    """Simulierte Drohnenposition entlang eines Suchmusters (nur für Vorführungen).
    Bahnen hin und her, danach Rückflug zum Startpunkt, dann von vorne."""
    lat0, lon0 = demo_flug["start"]
    # Eckpunkte des Musters in Metern (x = Ost, y = Nord)
    punkte = [(0.0, 0.0)]
    for i in range(DEMO_BAHNEN):
        x_ende = DEMO_BAHNLAENGE if i % 2 == 0 else 0.0
        y = i * DEMO_BAHNABSTAND
        punkte.append((x_ende, y))
        if i < DEMO_BAHNEN - 1:
            punkte.append((x_ende, y + DEMO_BAHNABSTAND))
    punkte.append((0.0, 0.0))                                        # Rückflug
    laengen = [float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(punkte, punkte[1:])]
    weg = ((time.time() - demo_flug["t0"]) * DEMO_GESCHWINDIGKEIT) % sum(laengen)
    for (a, b), l in zip(zip(punkte, punkte[1:]), laengen):
        if weg <= l:
            t = weg / l if l else 0.0
            x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            break
        weg -= l
    lat = lat0 + y / 111_320
    lon = lon0 + x / (111_320 * np.cos(np.radians(lat0)))
    return (round(float(lat), 7), round(float(lon), 7))


def gps_position():
    """Gibt (Breite, Länge) zurück oder None. Hier später MAVLink/MSP einbinden."""
    if demo_flug is not None:
        return demo_position()
    return test_position


# Flugspur für die Karte
spur = []
spur_sperre = threading.Lock()
_spur_zeit = 0.0


def spur_ergaenzen():
    global _spur_zeit
    if time.time() - _spur_zeit < 1.0:
        return
    _spur_zeit = time.time()
    pos = gps_position()
    if pos is None:
        return
    with spur_sperre:
        if not spur or spur[-1] != pos:
            spur.append(pos)
            if len(spur) > 5000:
                del spur[:1000]
        if len(spur) % 10 == 0 and FLUG_ORDNER != AUFNAHME_ORDNER:   # alle ~10 s sichern
            try:
                (FLUG_ORDNER / "spur.json").write_text(json.dumps(spur))
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Funde: automatisch gespeichert, wenn etwas erkannt wird
# ---------------------------------------------------------------------------
# Jeder Programmstart = ein Flug mit eigenem Ordner (wird in main() gesetzt)
FLUG_ORDNER = AUFNAHME_ORDNER
FUND_ORDNER = AUFNAHME_ORDNER / "funde"
FLUG_MUSTER = re.compile(r"^Flug_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")


def flug_starten():
    """Legt den Ordner für diesen Flug an: ~/skyeye_aufnahmen/Flug_JJJJ-MM-TT_HH-MM-SS"""
    global FLUG_ORDNER, FUND_ORDNER
    FLUG_ORDNER = AUFNAHME_ORDNER / f"Flug_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    FUND_ORDNER = FLUG_ORDNER / "funde"
    FUND_ORDNER.mkdir(parents=True, exist_ok=True)
    (FLUG_ORDNER / "flug.json").write_text(json.dumps({
        "start": datetime.now().isoformat(timespec="seconds"), "demo": demo_flug is not None,
    }))
    print(f"Neuer Flug: {FLUG_ORDNER}")


def flug_ordner(name):
    """Prüft einen Flugnamen aus dem Browser und gibt den Ordner zurück (oder None)."""
    if not name:
        return FLUG_ORDNER
    if not FLUG_MUSTER.match(name):
        return None
    ordner = AUFNAHME_ORDNER / name
    return ordner if ordner.is_dir() else None
fund_gruppen = {"mensch", "tier"}

# Objektverfolgung: ein Foto nur dann, wenn ein NEUES Objekt auftaucht
BESTAETIGT_NACH = 5           # Objekt muss in so vielen Bildern erkannt sein (filtert Fehlalarme)
VERLOREN_NACH = 8.0           # Sekunden ohne Erkennung -> Objekt gilt als verschwunden
FUND_MIN_SICHERHEIT = 0.60    # ein Fund wird erst angelegt, wenn das Objekt einmal so sicher erkannt wurde


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    schnitt = max(0, x1 - x0) * max(0, y1 - y0)
    flaeche = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - schnitt
    return schnitt / flaeche if flaeche > 0 else 0.0


def _nah(a, b):
    """Mittelpunkte nah beieinander? (hilft bei schnellen Bewegungen)"""
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    groesse = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    return np.hypot(ax - bx, ay - by) < 0.6 * groesse


class Verfolger:
    """Ordnet Erkennungen von Bild zu Bild einander zu und vergibt Objektnummern."""

    def __init__(self):
        self.objekte = []
        self.naechste_id = 1

    def aktualisieren(self, erkennungen, jetzt):
        """Gibt die Objekte zurück, die in diesem Bild NEU bestätigt wurden."""
        frei = list(self.objekte)
        neu_bestaetigt = []
        for name, gruppe, score, box in sorted(erkennungen, key=lambda e: -e[2]):
            kandidaten = [o for o in frei if o["gruppe"] == gruppe]
            bestes, bester_wert = None, 0.0
            for o in kandidaten:
                wert = _iou(o["box"], box)
                if wert < 0.2 and _nah(o["box"], box):
                    wert = 0.2
                if wert > bester_wert:
                    bestes, bester_wert = o, wert
            if bestes is None:
                # doppelte Erkennung desselben Objekts im selben Bild? -> ignorieren
                if any(o["gruppe"] == gruppe and o["zuletzt"] == jetzt and
                       (_iou(o["box"], box) > 0.3 or _nah(o["box"], box)) for o in self.objekte):
                    continue
            if bestes is not None and bester_wert >= 0.2:
                frei.remove(bestes)
                o = bestes
                o["box"], o["zuletzt"] = box, jetzt
                o["treffer"] += 1
                if score > o["score"]:
                    o["name"], o["score"] = name, score
            else:
                o = {"id": self.naechste_id, "gruppe": gruppe, "name": name, "score": score,
                     "box": box, "zuletzt": jetzt, "treffer": 1, "gemeldet": False}
                self.naechste_id += 1
                self.objekte.append(o)
            if not o["gemeldet"] and o["treffer"] >= BESTAETIGT_NACH and o["score"] >= FUND_MIN_SICHERHEIT:
                o["gemeldet"] = True
                neu_bestaetigt.append(o)
        self.objekte = [o for o in self.objekte if jetzt - o["zuletzt"] <= VERLOREN_NACH]
        return neu_bestaetigt


verfolger = Verfolger()


# ---------------------------------------------------------------------------
# OSD-Meldung in der DJI-Brille: über den Flight Controller (MSP, "Craft Name")
# ---------------------------------------------------------------------------
MSP_NAME, MSP_SET_NAME = 10, 11
UMLAUTE = str.maketrans({"Ä": "AE", "Ö": "OE", "Ü": "UE", "ä": "AE", "ö": "OE", "ü": "UE", "ß": "SS"})


def _msp_paket(befehl, nutzdaten=b""):
    """MSP-v1-Paket: $M< Länge Befehl Daten Prüfsumme"""
    pruef = len(nutzdaten) ^ befehl
    for b in nutzdaten:
        pruef ^= b
    return b"$M<" + bytes([len(nutzdaten), befehl]) + nutzdaten + bytes([pruef])


class OsdMelder:
    """Schreibt kurze Texte in den Craft Name des FC; nach `dauer` Sekunden kommt der alte Name zurück."""

    def __init__(self, port, baud=115200, dauer=5.0):
        import serial                                            # sudo apt install -y python3-serial
        self.ser = serial.Serial(port, baud, timeout=0.3)
        self.dauer = dauer
        self.sperre = threading.Lock()
        self.zurueck_um = 0.0
        self.original = self._name_lesen() or "SKY EYE"
        print(f"OSD verbunden ({port}) – Craft Name bisher: '{self.original}'")
        threading.Thread(target=self._zuruecksetzen, daemon=True).start()

    def _name_lesen(self):
        with self.sperre:
            self.ser.reset_input_buffer()
            self.ser.write(_msp_paket(MSP_NAME))
            kopf = self.ser.read(5)                              # $M> Länge Befehl
            if len(kopf) < 5 or kopf[:3] != b"$M>" or kopf[4] != MSP_NAME:
                print("Warnung: FC antwortet nicht auf MSP – ist MSP auf diesem UART aktiviert?")
                return None
            daten = self.ser.read(kopf[3] + 1)[:-1]
            return daten.decode("ascii", "ignore").strip()

    def _setzen(self, text):
        text = text.translate(UMLAUTE).upper().encode("ascii", "ignore")[:16]
        with self.sperre:
            self.ser.write(_msp_paket(MSP_SET_NAME, text))
            self.ser.read(6)                                     # Bestätigung des FC abholen

    def melden(self, text):
        try:
            self._setzen(text)
            self.zurueck_um = time.time() + self.dauer
        except Exception as fehler:                              # OSD darf die Erkennung nie stoppen
            print(f"OSD-Fehler: {fehler}")

    def _zuruecksetzen(self):
        while True:
            time.sleep(0.5)
            if self.zurueck_um and time.time() >= self.zurueck_um:
                self.zurueck_um = 0.0
                try:
                    self._setzen(self.original)
                except Exception as fehler:
                    print(f"OSD-Fehler: {fehler}")


osd = None
osd_gruppen = {"tier"}


MIN_FREI_MB = 300                  # darunter werden keine Fotos/Funde mehr gespeichert
_platz = {"zeit": 0.0, "mb": 1e9}


def freier_speicher_mb():
    """Freier Platz auf der SD-Karte (höchstens alle 5 s gemessen)."""
    if time.time() - _platz["zeit"] > 5:
        try:
            _platz["mb"] = shutil.disk_usage(AUFNAHME_ORDNER).free / 1e6
        except OSError:
            pass
        _platz["zeit"] = time.time()
    return _platz["mb"]


def sicher_schreiben(datei, daten):
    """Erst in eine Zwischendatei schreiben, dann umbenennen: es entstehen nie leere/halbe Bilder.
    Gibt False zurück, wenn kein Platz ist oder das Schreiben scheitert."""
    if freier_speicher_mb() < MIN_FREI_MB:
        print(f"WARNUNG: SD-Karte fast voll ({freier_speicher_mb():.0f} MB frei) – {datei.name} nicht gespeichert")
        return False
    tmp = datei.with_name(datei.name + ".tmp")
    try:
        tmp.write_bytes(daten)
        tmp.replace(datei)
        return True
    except OSError as fehler:
        print(f"WARNUNG: {datei.name} konnte nicht gespeichert werden: {fehler}")
        tmp.unlink(missing_ok=True)
        return False


def fund_pruefen(erkennungen, jpg):
    """Legt für jedes NEUE Objekt (Mensch/Tier) genau einen Fund mit Snapshot und Position an."""
    relevant = [e for e in erkennungen if e[1] in fund_gruppen]
    for o in verfolger.aktualisieren(relevant, time.time()):
        pos = gps_position()
        FUND_ORDNER.mkdir(parents=True, exist_ok=True)
        datei = FUND_ORDNER / f"fund_{zeitstempel()}_{o['gruppe']}_{o['id']}.jpg"
        if not sicher_schreiben(datei, jpg):
            continue
        datei.with_suffix(".json").write_text(json.dumps({
            "objekt": o["id"], "gruppe": o["gruppe"], "name": o["name"], "score": round(o["score"], 3),
            "anzahl": sum(1 for e in relevant if e[1] == o["gruppe"]),
            "zeit": datetime.now().isoformat(timespec="seconds"),
            "lat": pos[0] if pos else None, "lon": pos[1] if pos else None,
        }, ensure_ascii=False))
        ort = f"{pos[0]:.5f}, {pos[1]:.5f}" if pos else "ohne GPS"
        print(f"[{time.strftime('%H:%M:%S')}] NEUER FUND #{o['id']}: {o['name']} ({o['score']:.0%}) bei {ort}")
        if osd is not None and o["gruppe"] in osd_gruppen:
            name = o["name"].split(" (")[0].replace(" · ", " ")  # "Hund (Labrador 88%) · braun" -> "Hund"
            osd.melden(f"{name} {o['score']:.0%}")


def funde_lesen(ordner=None):
    ordner = ordner or FLUG_ORDNER
    funde = []
    for p in sorted((ordner / "funde").glob("fund_*.json"), reverse=True)[:500]:
        try:
            f = json.loads(p.read_text())
        except ValueError:
            continue
        f["bild"] = p.with_suffix(".jpg").name
        f["flug"] = ordner.name
        z = datetime.fromisoformat(f["zeit"])
        f["datum"], f["uhrzeit"] = z.strftime("%d.%m.%Y"), z.strftime("%H:%M:%S")
        funde.append(f)
    return funde


letzte_zaehlung = {"mensch": 0, "tier": 0, "fahrzeug": 0}
live_erkennungen = {"liste": []}
SCHWELLE_MENSCH = None             # eigene (niedrigere) Schwelle für Personen, siehe --threshold-mensch     # aktuelle Erkennungen für die Einsatzkarte (Rahmen über dem Mini-Livebild)


def zaehlen(erkennungen):
    z = {"mensch": 0, "tier": 0, "fahrzeug": 0}
    for _, g, _, _ in erkennungen:
        z[g] += 1
    return z


def metadaten_schreiben(datei, **daten):
    pos = gps_position()
    daten.update(zeit=datetime.now().isoformat(timespec="seconds"),
                 lat=pos[0] if pos else None, lon=pos[1] if pos else None)
    datei.with_suffix(".json").write_text(json.dumps(daten, ensure_ascii=False))


def zeitstempel():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def foto_speichern():
    with ausgabe_sperre:
        jpg = ausgabe_jpg
    if jpg is None:
        return "Noch kein Bild vorhanden."
    datei = FLUG_ORDNER / f"foto_{zeitstempel()}.jpg"
    nr = 2
    while datei.exists():                                  # zwei Fotos in derselben Sekunde
        datei = FLUG_ORDNER / f"foto_{zeitstempel()}_{nr}.jpg"
        nr += 1
    if not sicher_schreiben(datei, jpg):
        return "Foto NICHT gespeichert – SD-Karte voll oder Schreibfehler."
    metadaten_schreiben(datei, typ="foto", erkannt=dict(letzte_zaehlung))
    print(f"Foto gespeichert: {datei}")
    return f"Foto gespeichert: {datei.name}"


def video_umschalten():
    with aufnahme_sperre:
        if aufnahme["aktiv"]:
            aufnahme["aktiv"] = False
            if aufnahme["writer"] is not None:
                aufnahme["writer"].release()
            dauer = time.time() - aufnahme["start"]
            name = aufnahme["datei"].name
            meta = aufnahme["meta"]
            meta.update(dauer=round(dauer))
            aufnahme["datei"].with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False))
            if not aufnahme.get("h264", True):
                threading.Thread(target=video_umwandeln, args=(aufnahme["datei"],), daemon=True).start()
            aufnahme.update(writer=None, datei=None)
            print(f"Video gespeichert: {name} ({dauer:.0f} s)")
            return False, f"Video gespeichert: {name} ({dauer:.0f} s)"
        pos = gps_position()
        aufnahme.update(aktiv=True, writer=None, start=time.time(),
                        datei=FLUG_ORDNER / f"video_{zeitstempel()}.mp4",
                        meta={"typ": "video", "zeit": datetime.now().isoformat(timespec="seconds"),
                              "lat": pos[0] if pos else None, "lon": pos[1] if pos else None,
                              "erkannt": {"mensch": 0, "tier": 0, "fahrzeug": 0}})
        print(f"Aufnahme gestartet: {aufnahme['datei'].name}")
        return True, "Aufnahme gestartet"


def video_umwandeln(datei):
    """Wandelt ein mp4v-Video nach H.264 um, damit Safari & iPhone es direkt abspielen."""
    if not shutil.which("ffmpeg"):
        print("Hinweis: ffmpeg fehlt – Video bleibt mp4v (sudo apt install -y ffmpeg)")
        return
    temp = datei.with_name(datei.stem + "_h264.mp4")
    try:
        import subprocess
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(datei), "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(temp)], check=True, timeout=600)
        temp.replace(datei)
        print(f"Video für Browser umgewandelt: {datei.name}")
    except Exception as fehler:
        temp.unlink(missing_ok=True)
        print(f"Umwandlung fehlgeschlagen ({fehler}) – Video bleibt mp4v")


def video_bild_schreiben(bild, zaehlung=None):
    """Wird in der Hauptschleife für jedes Bild aufgerufen."""
    with aufnahme_sperre:
        if not aufnahme["aktiv"]:
            return
        if zaehlung:                       # höchste gleichzeitige Anzahl merken
            e = aufnahme["meta"]["erkannt"]
            for k, v in zaehlung.items():
                e[k] = max(e[k], v)
        if aufnahme["writer"] is None:
            h, w = bild.shape[:2]
            fps = min(max(aktuelle_fps, 5.0), 30.0)
            # H.264 (avc1) läuft direkt in Safari; falls der Pi das nicht kann: mp4v
            writer = cv2.VideoWriter(str(aufnahme["datei"]), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
            aufnahme["h264"] = writer.isOpened()
            if not writer.isOpened():
                writer = cv2.VideoWriter(str(aufnahme["datei"]), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            aufnahme["writer"] = writer
        aufnahme["writer"].write(bild)


def groesse(n):
    if n >= 1e9:
        return f"{n / 1e9:.1f} GB"
    return f"{n / 1e6:.1f} MB" if n > 1e6 else f"{n / 1e3:.0f} kB"


# ---------------------------------------------------------------------------
# Dateien-Explorer (Seite "Dateien"): alles unter ~/skyeye_aufnahmen
# ---------------------------------------------------------------------------
_vorschau_cache = {}
DATEI_TYPEN = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
               ".mp4": "video/mp4", ".json": "application/json"}


def sicherer_pfad(relativ):
    """Wandelt einen Pfad aus dem Browser in einen Pfad unter AUFNAHME_ORDNER um (oder None)."""
    wurzel = AUFNAHME_ORDNER.resolve()
    try:
        ziel = (wurzel / (relativ or "").strip("/")).resolve()
    except (OSError, ValueError):
        return None
    if ziel != wurzel and wurzel not in ziel.parents:
        return None
    return ziel if ziel.exists() else None


def _rel(p):
    return str(p.resolve().relative_to(AUFNAHME_ORDNER.resolve()))


def ordner_info(o):
    dateien = [p for p in o.rglob("*") if p.is_file() and p.suffix != ".json"]
    bilder = sorted((p for p in dateien if p.suffix in (".jpg", ".mp4")),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    info = {"name": o.name, "pfad": _rel(o), "ordner": True, "anzahl": len(dateien),
            "groesse": groesse(sum(p.stat().st_size for p in dateien)),
            "datum": datetime.fromtimestamp(o.stat().st_mtime).strftime("%d.%m.%Y %H:%M"),
            "vorschau": [_rel(p) for p in bilder[:4]],
            "aktuell": o.resolve() == FLUG_ORDNER.resolve()}
    if FLUG_MUSTER.match(o.name):
        start = datetime.strptime(o.name[5:], "%Y-%m-%d_%H-%M-%S")
        info["titel"] = start.strftime("Flug · %d.%m.%Y · %H:%M")
    elif o.name == "funde":
        info["titel"] = "Funde"
    return info


def datei_info(p):
    st = p.stat()
    return {"name": p.name, "pfad": _rel(p), "ordner": False,
            "typ": "video" if p.suffix == ".mp4" else "bild" if p.suffix in (".jpg", ".jpeg", ".png") else "datei",
            "groesse": groesse(st.st_size), "bytes": st.st_size,
            "datum": datetime.fromtimestamp(st.st_mtime).strftime("%d.%m.%Y %H:%M:%S")}


def vorschau_bild(p):
    """Kleines JPEG (360 px breit) für Kacheln; bei Videos das Bild nach ~1 s."""
    schluessel = (str(p), p.stat().st_mtime)
    if schluessel in _vorschau_cache:
        return _vorschau_cache[schluessel]
    bild = None
    if p.suffix == ".mp4":
        cap = cv2.VideoCapture(str(p))
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000)
        ok, bild = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, bild = cap.read()
        cap.release()
    else:
        bild = cv2.imread(str(p))
    if bild is None:
        return None
    h, w = bild.shape[:2]
    bild = cv2.resize(bild, (360, max(1, round(h * 360 / w))), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", bild, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        return None
    if len(_vorschau_cache) > 800:
        _vorschau_cache.clear()
    _vorschau_cache[schluessel] = jpg.tobytes()
    return _vorschau_cache[schluessel]


STREAMS_PRO_GERAET = 2          # z. B. Live-Seite und Einsatzkarte nebeneinander
stream_kunden = {}              # IP -> offene Live-Streams (älteste zuerst)
stream_sperre = threading.Lock()


class WebHandler(BaseHTTPRequestHandler):
    def _datei_senden(self, pfad, herunterladen=False):
        """Sendet eine Datei; unterstützt Range-Anfragen (Safari braucht das für Videos)."""
        groesse_b = pfad.stat().st_size
        start, ende = 0, groesse_b - 1
        bereich = self.headers.get("Range", "")
        teilweise = bereich.startswith("bytes=")
        if teilweise:
            a, _, b = bereich[6:].split(",")[0].partition("-")
            try:
                if a:
                    start = int(a)
                    ende = min(int(b), groesse_b - 1) if b else groesse_b - 1
                else:
                    start = max(0, groesse_b - int(b))
            except ValueError:
                teilweise = False
                start, ende = 0, groesse_b - 1
            if start > ende or start >= groesse_b:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{groesse_b}")
                self.end_headers()
                return
        self.send_response(206 if teilweise else 200)
        self.send_header("Content-Type", DATEI_TYPEN.get(pfad.suffix, "application/octet-stream"))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(ende - start + 1))
        if teilweise:
            self.send_header("Content-Range", f"bytes {start}-{ende}/{groesse_b}")
        if herunterladen:
            self.send_header("Content-Disposition", f'attachment; filename="{pfad.name}"')
        self.end_headers()
        try:
            with open(pfad, "rb") as f:
                f.seek(start)
                rest = ende - start + 1
                while rest > 0:
                    stueck = f.read(min(262144, rest))
                    if not stueck:
                        break
                    self.wfile.write(stueck)
                    rest -= len(stueck)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, daten):
        body = json.dumps(daten).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _url(self):
        teile = urlsplit(self.path)
        self.path = unquote(teile.path)
        self.parameter = {k: v[0] for k, v in parse_qs(teile.query).items()}

    def do_POST(self):
        self._url()
        if self.path == "/funde/loeschen":                       # alle Funde eines Flugs
            ordner = flug_ordner(self.parameter.get("flug"))
            if ordner is None:
                self.send_error(404)
                return
            anzahl = 0
            for p in (ordner / "funde").glob("fund_*"):
                anzahl += p.suffix == ".jpg"
                p.unlink()
            print(f"{anzahl} Funde gelöscht ({ordner.name})")
            self._json({"meldung": f"{anzahl} Funde gelöscht"})
            return
        if self.path.startswith("/fund/") and self.path.endswith("/loeschen"):   # ein Fund
            teile = self.path.split("/")                          # /fund/<flug>/<bild>/loeschen
            ordner = flug_ordner(teile[2]) if len(teile) == 5 else None
            name = Path(teile[3]).name if ordner else ""
            if ordner is None or not (name.startswith("fund_") and name.endswith(".jpg")):
                self.send_error(404)
                return
            for endung in (".jpg", ".json"):
                (ordner / "funde" / name).with_suffix(endung).unlink(missing_ok=True)
            self._json({"meldung": "Fund gelöscht"})
            return
        if self.path.startswith("/flug/") and self.path.endswith("/loeschen"):   # ganzer Flug
            name = self.path.split("/")[2]
            ordner = flug_ordner(name)
            if ordner is None or ordner == AUFNAHME_ORDNER:
                self.send_error(404)
                return
            if ordner == FLUG_ORDNER:
                self._json({"fehler": "Der laufende Flug kann nicht gelöscht werden."})
                return
            shutil.rmtree(ordner)
            print(f"Flug gelöscht: {name}")
            self._json({"meldung": f"{name} gelöscht"})
            return
        if self.path == "/api/loeschen":                          # Datei oder Ordner im Explorer
            ziel = sicherer_pfad(self.parameter.get("pfad"))
            if ziel is None or ziel == AUFNAHME_ORDNER.resolve():
                self.send_error(404)
                return
            laufend = FLUG_ORDNER.resolve()
            if ziel == laufend or (ziel.is_dir() and ziel in laufend.parents):
                self._json({"fehler": "Der laufende Flug kann nicht gelöscht werden."})
                return
            if ziel == FUND_ORDNER.resolve():                       # laufender Flug: nur leeren
                for p in ziel.iterdir():
                    p.unlink()
                self._json({"meldung": "Funde des laufenden Flugs gelöscht"})
                return
            if ziel.is_dir():
                shutil.rmtree(ziel)
            else:
                ziel.unlink()
                if ziel.suffix in (".jpg", ".mp4"):
                    ziel.with_suffix(".json").unlink(missing_ok=True)   # Metadaten mitlöschen
            print(f"Gelöscht: {ziel}")
            self._json({"meldung": f"{ziel.name} gelöscht"})
            return
        if self.path == "/foto":
            self._json({"meldung": foto_speichern()})
        elif self.path == "/video":
            aktiv, meldung = video_umschalten()
            self._json({"aktiv": aktiv, "meldung": meldung})
        else:
            self.send_error(404)

    def do_GET(self):
        self._url()
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(SEITE)
        elif self.path == "/dateien":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(ARCHIV)
        elif self.path == "/api/ordner":
            ordner = sicherer_pfad(self.parameter.get("pfad"))
            if ordner is None or not ordner.is_dir():
                self.send_error(404)
                return
            eintraege = [p for p in ordner.iterdir() if not p.name.startswith(".")]
            unterordner = sorted((p for p in eintraege if p.is_dir()), key=lambda p: p.name, reverse=True)
            dateien = sorted((p for p in eintraege if p.is_file() and p.suffix in (".jpg", ".jpeg", ".png", ".mp4")
                              and not p.stem.endswith("_h264")),
                             key=lambda p: p.stat().st_mtime, reverse=True)
            self._json({"pfad": "" if ordner == AUFNAHME_ORDNER.resolve() else _rel(ordner),
                        "ordner": [ordner_info(o) for o in unterordner],
                        "dateien": [datei_info(p) for p in dateien],
                        "speicher": groesse(sum(p.stat().st_size for p in AUFNAHME_ORDNER.rglob("*") if p.is_file())),
                        "frei": groesse(shutil.disk_usage(AUFNAHME_ORDNER).free)})
        elif self.path.startswith("/vorschau/"):
            ziel = sicherer_pfad(self.path[len("/vorschau/"):])
            daten = vorschau_bild(ziel) if ziel and ziel.is_file() else None
            if daten is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(daten)))
            self.send_header("Cache-Control", "max-age=600")
            self.end_headers()
            self.wfile.write(daten)
        elif self.path.startswith("/datei/"):
            ziel = sicherer_pfad(self.path[len("/datei/"):])
            if ziel is None or not ziel.is_file() or ziel.suffix not in DATEI_TYPEN:
                self.send_error(404)
                return
            self._datei_senden(ziel, herunterladen="download" in self.parameter)
        elif self.path == "/karte":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(KARTE)
        elif self.path == "/lage":
            cpu, _ = temperatur_lesen()
            ordner = flug_ordner(self.parameter.get("flug"))
            if ordner is None:
                self.send_error(404)
                return
            if ordner == FLUG_ORDNER:                               # laufender Flug: live
                with spur_sperre:
                    punkte = list(spur)
                position = gps_position()
            else:                                                   # Archiv: gespeicherte Spur
                try:
                    punkte = json.loads((ordner / "spur.json").read_text())
                except (OSError, ValueError):
                    punkte = []
                position = None
            schritt = max(1, len(punkte) // 1500)                 # höchstens ~1500 Punkte senden
            punkte = punkte[::schritt] + ([punkte[-1]] if punkte and len(punkte) % schritt else [])
            self._json({"flug": ordner.name, "aktuell": ordner == FLUG_ORDNER,
                        "position": position, "demo": demo_flug is not None and ordner == FLUG_ORDNER,
                        "spur": punkte, "funde": funde_lesen(ordner), "cpu": cpu})
        elif self.path == "/fluege":
            fluege = []
            for o in sorted(AUFNAHME_ORDNER.glob("Flug_*"), reverse=True):
                if not (o.is_dir() and FLUG_MUSTER.match(o.name)):
                    continue
                dateien = [p for p in o.rglob("*") if p.is_file()]
                start = datetime.strptime(o.name[5:], "%Y-%m-%d_%H-%M-%S")
                fluege.append({
                    "name": o.name, "aktuell": o == FLUG_ORDNER,
                    "datum": start.strftime("%d.%m.%Y"), "uhrzeit": start.strftime("%H:%M"),
                    "funde": sum(1 for p in dateien if p.parent.name == "funde" and p.suffix == ".jpg"),
                    "personen": sum(1 for p in dateien if p.parent.name == "funde" and p.name.endswith(".jpg")
                                    and "_mensch_" in p.name),
                    "fotos": sum(1 for p in dateien if p.parent == o and p.name.startswith("foto_")
                                 and p.suffix == ".jpg"),
                    "videos": sum(1 for p in dateien if p.suffix == ".mp4"),
                    "groesse": groesse(sum(p.stat().st_size for p in dateien)),
                })
            self._json({"fluege": fluege})
        elif self.path.startswith("/funde/"):
            teile = self.path.split("/")                          # /funde/<flug>/<bild>
            ordner = flug_ordner(teile[2]) if len(teile) == 4 else None
            datei = ordner / "funde" / Path(teile[3]).name if ordner else None
            if datei is None or not datei.is_file() or datei.suffix != ".jpg":
                self.send_error(404)
                return
            daten = datei.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(daten)))
            self.send_header("Cache-Control", "max-age=3600")
            self.end_headers()
            self.wfile.write(daten)
        elif self.path.startswith("/static/"):
            # Leaflet: lokal aus ./static, sonst vom CDN (braucht dann Internet am anzeigenden Gerät)
            name = Path(unquote(self.path[len("/static/"):])).name
            lokal = STATIC_ORDNER / name
            if lokal.is_file():
                daten = lokal.read_bytes()
                art = {".js": "application/javascript", ".css": "text/css",
                       ".png": "image/png"}.get(lokal.suffix, "application/octet-stream")
                self.send_response(200)
                self.send_header("Content-Type", art)
                self.send_header("Content-Length", str(len(daten)))
                self.end_headers()
                self.wfile.write(daten)
            elif name in ("leaflet.js", "leaflet.css"):
                self.send_response(302)
                self.send_header("Location", LEAFLET_CDN + name)
                self.end_headers()
            else:
                self.send_error(404)
        elif self.path == "/erkennungen":
            self._json(live_erkennungen)
        elif self.path == "/temperatur":
            cpu, luefter = temperatur_lesen()
            self._json({"cpu": cpu, "luefter": luefter, "gps": gps_position() is not None})
        elif self.path == "/liste":
            with aufnahme_sperre:
                laeuft, offen, start = aufnahme["aktiv"], aufnahme["datei"], aufnahme["start"]
            videos, fotos = [], []
            for p in sorted(FLUG_ORDNER.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True):
                if p.suffix not in (".jpg", ".mp4") or p == offen or p.stem.endswith("_h264"):
                    continue
                meta = {}
                if p.with_suffix(".json").exists():
                    try:
                        meta = json.loads(p.with_suffix(".json").read_text())
                    except ValueError:
                        pass
                zeit = datetime.fromisoformat(meta["zeit"]) if "zeit" in meta \
                    else datetime.fromtimestamp(p.stat().st_mtime)
                eintrag = {"name": p.name, "groesse": groesse(p.stat().st_size),
                           "datum": zeit.strftime("%d.%m.%Y"), "uhrzeit": zeit.strftime("%H:%M:%S"),
                           "lat": meta.get("lat"), "lon": meta.get("lon"), "erkannt": meta.get("erkannt")}
                if p.suffix == ".mp4":
                    d = meta.get("dauer")
                    eintrag["dauer"] = f"{d // 60:02d}:{d % 60:02d}" if d is not None else None
                    videos.append(eintrag)
                else:
                    fotos.append(eintrag)
            self._json({"aufnahme": laeuft, "aufnahme_sekunden": time.time() - start if laeuft else 0,
                        "videos": videos[:200], "fotos": fotos[:200]})
        elif self.path.startswith("/dateien/"):
            name = Path(unquote(self.path[len("/dateien/"):])).name   # kein Pfad-Ausbruch
            datei = FLUG_ORDNER / name
            if not datei.is_file() or datei.suffix not in (".jpg", ".mp4"):
                self.send_error(404)
                return
            daten = datei.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg" if name.endswith(".jpg") else "video/mp4")
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.send_header("Content-Length", str(len(daten)))
            self.end_headers()
            self.wfile.write(daten)
        elif self.path.split("?")[0] == "/stream":
            self.connection.settimeout(5)                 # tote Verbindungen nach 5 s freigeben
            ende = threading.Event()
            ip = self.client_address[0]
            with stream_sperre:
                liste = stream_kunden.setdefault(ip, [])
                liste.append(ende)
                while len(liste) > STREAMS_PRO_GERAET:    # alte, vergessene Streams dieses Geräts beenden
                    liste.pop(0).set()
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while not ende.is_set():
                    with ausgabe_sperre:
                        jpg = ausgabe_jpg
                    if jpg is not None:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode())
                        self.wfile.write(jpg + b"\r\n")
                    time.sleep(1 / 25)
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                pass
            finally:
                with stream_sperre:
                    if ende in stream_kunden.get(ip, []):
                        stream_kunden[ip].remove(ende)
        else:
            self.send_error(404)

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
STANDARD_MODELL = MODELL                  # YOLOv8s (COCO) – kennt auch Tiere
STANDARD_KLASSEN = dict(ZIELKLASSEN)
tier_hailo = None                         # zweites Modell nur für Tiere (Kombi-Modus)
KOMBI_UEBERLAPPUNG = 0.30                 # ab dieser IoU gilt ein "Fahrzeug" als dasselbe Objekt wie ein Tier
FARBEN = {"mensch": (0, 0, 255), "fahrzeug": (255, 120, 0), "tier": (0, 200, 0)}  # BGR
REAKTION = {"mensch": "PERSON GEFUNDEN", "fahrzeug": "Fahrzeug erkannt", "tier": "Tier erkannt"}


# ---------------------------------------------------------------------------
# Optional: Katzenrassen bestimmen (Modell aus dem Colab-Notebook)
# Liegen katzen_rassen.onnx und katzen_rassen.json neben diesem Programm,
# wird bei jeder erkannten Katze zusätzlich die Rasse angezeigt.
# ---------------------------------------------------------------------------
RASSEN_MODELL = Path(__file__).with_name("katzen_rassen.onnx")
RASSEN_NAMEN = Path(__file__).with_name("katzen_rassen.json")
RASSEN_SCHWELLE = 0.50
rassen_netz = None
rassen_namen = []

# Optional: Wildtier-Modell (wildtiere.onnx / wildtiere.json aus dem Colab-Notebook)
# Wird bei jedem erkannten Säugetier gefragt und ersetzt die YOLO-Tierart
# (z. B. YOLO "Pferd" -> "Reh").
WILD_MODELL = Path(__file__).with_name("wildtiere.onnx")
WILD_NAMEN = Path(__file__).with_name("wildtiere.json")
WILD_SCHWELLE = 0.50
wild_netz = None
wild_namen = []

# Optional: Hunderassen (hunde_rassen.onnx / hunde_rassen.json aus SkyEye_Hunderassen_Training.ipynb)
HUNDE_MODELL = Path(__file__).with_name("hunde_rassen.onnx")
HUNDE_NAMEN = Path(__file__).with_name("hunde_rassen.json")
hunde_netz = None
hunde_namen = []
farben_an = True              # --keine-farben schaltet die Farberkennung ab


def rassen_modell_laden():
    global rassen_netz, rassen_namen, wild_netz, wild_namen
    if RASSEN_MODELL.exists() and RASSEN_NAMEN.exists():
        rassen_netz = cv2.dnn.readNetFromONNX(str(RASSEN_MODELL))
        rassen_namen = json.loads(RASSEN_NAMEN.read_text())
        print(f"Katzenrassen-Modell geladen ({len(rassen_namen)} Rassen)")
    global hunde_netz, hunde_namen
    if HUNDE_MODELL.exists() and HUNDE_NAMEN.exists():
        hunde_netz = cv2.dnn.readNetFromONNX(str(HUNDE_MODELL))
        hunde_namen = json.loads(HUNDE_NAMEN.read_text())
        print(f"Hunderassen-Modell geladen ({len(hunde_namen)} Rassen)")
    if WILD_MODELL.exists() and WILD_NAMEN.exists():
        wild_netz = cv2.dnn.readNetFromONNX(str(WILD_MODELL))
        wild_namen = json.loads(WILD_NAMEN.read_text())
        print(f"Wildtier-Modell geladen ({', '.join(wild_namen)})")


def klassifizieren(netz, namen, bild, box):
    """Schneidet den Rahmen (mit 10 % Rand) aus und gibt (Klasse, Sicherheit) zurück."""
    x0, y0, x1, y1 = box
    h, w = bild.shape[:2]
    rand_x, rand_y = int((x1 - x0) * 0.1), int((y1 - y0) * 0.1)      # etwas Rand mitnehmen
    x0, y0 = max(0, x0 - rand_x), max(0, y0 - rand_y)
    x1, y1 = min(w, x1 + rand_x), min(h, y1 + rand_y)
    ausschnitt = bild[y0:y1, x0:x1]
    if ausschnitt.size == 0:
        return None, 0.0
    ah, aw = ausschnitt.shape[:2]
    s = 224 / min(ah, aw)                                             # wie im Training:
    ausschnitt = cv2.resize(ausschnitt, (max(224, round(aw * s)), max(224, round(ah * s))))
    oy, ox = (ausschnitt.shape[0] - 224) // 2, (ausschnitt.shape[1] - 224) // 2
    ausschnitt = ausschnitt[oy:oy + 224, ox:ox + 224]                 # Mitte 224x224
    netz.setInput(cv2.dnn.blobFromImage(ausschnitt, 1 / 255.0, (224, 224), swapRB=True))
    p = netz.forward()[0]
    i = int(p.argmax())
    return namen[i].replace("_", " "), float(p[i])


def farbe_bestimmen(bild, box, gruppe):
    """Hauptfarbe im Rahmen, ohne KI: bei Menschen der Oberkörper, sonst die Mitte des Objekts."""
    x0, y0, x1, y1 = box
    b, h = x1 - x0, y1 - y0
    if b < 12 or h < 12:
        return None
    if gruppe == "mensch":                                   # Oberteil: 20–55 % der Höhe
        ausschnitt = bild[y0 + int(h * 0.20):y0 + int(h * 0.55), x0 + int(b * 0.25):x1 - int(b * 0.25)]
    else:                                                    # Mitte des Objekts
        ausschnitt = bild[y0 + int(h * 0.25):y1 - int(h * 0.25), x0 + int(b * 0.25):x1 - int(b * 0.25)]
    if ausschnitt.size == 0:
        return None
    hsv = cv2.cvtColor(cv2.resize(ausschnitt, (32, 32)), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    farbig = hsv[(hsv[:, 1] > 70) & (hsv[:, 2] > 50)]
    if len(farbig) < 0.35 * len(hsv):                        # kaum Farbe -> schwarz / grau / weiß
        hell = np.median(hsv[:, 2])
        return "schwarz" if hell < 70 else "grau" if hell < 175 else "weiß"
    ton = np.bincount(farbig[:, 0] // 5, minlength=36).argmax() * 5 + 2   # häufigster Farbton (0–179)
    hell = np.median(farbig[:, 2])
    if ton < 8 or ton >= 170:
        return "braun" if hell < 110 else "rot"
    if ton < 22:
        return "braun" if hell < 150 else "orange"
    if ton < 35:
        return "gelb"
    if ton < 85:
        return "grün"
    if ton < 100:
        return "türkis"
    if ton < 130:
        return "blau"
    if ton < 150:
        return "lila"
    return "pink"


def rassen_ergaenzen(bild, erkennungen):
    """Merkmale ergänzen: Tierart (Wildtier-Modell), Katzen-/Hunderasse, Hauptfarbe."""
    neu = []
    for name, gruppe, score, box in erkennungen:
        if gruppe == "tier" and name != "Vogel" and wild_netz is not None:
            art, sicher = klassifizieren(wild_netz, wild_namen, bild, box)
            if art and sicher >= WILD_SCHWELLE:
                name = art
        if name == "Katze" and rassen_netz is not None:
            rasse, sicher = klassifizieren(rassen_netz, rassen_namen, bild, box)
            if rasse and sicher >= RASSEN_SCHWELLE:
                name = f"Katze ({rasse} {sicher:.0%})"
        if name == "Hund" and hunde_netz is not None:
            rasse, sicher = klassifizieren(hunde_netz, hunde_namen, bild, box)
            if rasse and sicher >= RASSEN_SCHWELLE:
                name = f"Hund ({rasse} {sicher:.0%})"
        if farben_an:
            farbe = farbe_bestimmen(bild, box, gruppe)
            if farbe:
                name = f"{name} · {farbe}"
        neu.append((name, gruppe, score, box))
    return neu


def fokus_einstellen(kamera, fokus):
    """Autofokus der Camera Module 3 einstellen (Kameras ohne Autofokus ignorieren das)."""
    try:
        from libcamera import controls
        if "AfMode" not in kamera.camera_controls:
            return
        if fokus == "auto":
            kamera.set_controls({"AfMode": controls.AfModeEnum.Continuous})
            print("Fokus: Dauer-Autofokus")
        else:
            meter = float("inf") if fokus in ("unendlich", "inf") else float(fokus)
            dioptrien = 0.0 if meter == float("inf") else 1.0 / max(meter, 0.1)
            kamera.set_controls({"AfMode": controls.AfModeEnum.Manual, "LensPosition": dioptrien})
            print(f"Fokus: fest auf {'unendlich' if dioptrien == 0 else f'{meter:g} m'}")
    except Exception as fehler:
        print(f"Fokus konnte nicht gesetzt werden: {fehler}")


def letterbox(rgb, mb, mh):
    """Bild ohne Verzerrung auf die Modellgröße bringen (wie beim YOLO-Training): skalieren + grauer Rand.
    Vorher wurde 16:9 auf 1:1 gestaucht – Menschen wurden dadurch schmal und schlechter erkannt."""
    h, w = rgb.shape[:2]
    s = min(mb / w, mh / h)
    nw, nh = round(w * s), round(h * s)
    px, py = (mb - nw) // 2, (mh - nh) // 2
    aus = np.full((mh, mb, 3), 114, np.uint8)
    aus[py:py + nh, px:px + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return aus, (s, px, py, mb, mh)


def auswerten(ausgabe, breite, hoehe, schwelle, klassen=None, nur_gruppe=None, lb=None):
    klassen = ZIELKLASSEN if klassen is None else klassen
    ergebnis = []
    for klassen_id, detektionen in enumerate(ausgabe):
        if klassen_id not in klassen:
            continue
        name, gruppe = klassen[klassen_id]
        if nur_gruppe and gruppe != nur_gruppe:
            continue
        grenze = SCHWELLE_MENSCH if (gruppe == "mensch" and SCHWELLE_MENSCH is not None) else schwelle
        for y0, x0, y1, x1, score in detektionen:
            if score >= grenze:
                if lb:                                         # Letterbox-Koordinaten -> Originalbild
                    s, px, py, mb, mh = lb
                    x0, x1 = (x0 * mb - px) / s / breite, (x1 * mb - px) / s / breite
                    y0, y1 = (y0 * mh - py) / s / hoehe, (y1 * mh - py) / s / hoehe
                x0, x1 = min(max(x0, 0.0), 1.0), min(max(x1, 0.0), 1.0)
                y0, y1 = min(max(y0, 0.0), 1.0), min(max(y1, 0.0), 1.0)
                if x1 - x0 < 0.002 or y1 - y0 < 0.002:
                    continue
                ergebnis.append((name, gruppe, float(score),
                                 (int(x0 * breite), int(y0 * hoehe), int(x1 * breite), int(y1 * hoehe))))
    return ergebnis


def _starten(modell, eingabe):
    """Inferenz starten; mit run_async laufen zwei Modelle parallel auf dem Hailo."""
    eingabe = np.ascontiguousarray(eingabe)
    if hasattr(modell, "run_async"):
        return modell.run_async(eingabe)
    return modell.run(eingabe)                     # ältere picamera2-Version: direkt rechnen


def _ergebnis(auftrag):
    return auftrag.result() if hasattr(auftrag, "result") else auftrag


def doppelte_entfernen(erkennungen):
    """Doppelte Rahmen für dasselbe Objekt entfernen (z. B. großer + kleiner Rahmen um dieselbe Person,
    oder dieselbe Stelle gleichzeitig als "Mensch" und "Hund"). Der sicherere Rahmen bleibt."""
    def anteil_im_anderen(a, b):                     # wie viel von a liegt in b
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        flaeche = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        return ix * iy / flaeche
    behalten = []
    for e in sorted(erkennungen, key=lambda e: e[2], reverse=True):
        doppelt = False
        for k in behalten:
            if e[1] == k[1]:
                if _iou(e[3], k[3]) > 0.45 or anteil_im_anderen(e[3], k[3]) > 0.75 or anteil_im_anderen(k[3], e[3]) > 0.75:
                    doppelt = True
            elif _iou(e[3], k[3]) > 0.6:
                doppelt = True
            if doppelt:
                break
        if not doppelt:
            behalten.append(e)
    return behalten


def kombinieren(haupt, tiere):
    """Kombi-Modus: Menschen/Fahrzeuge aus dem Luftbild-Modell, Tiere aus dem Standardmodell.
    Ein "Fahrzeug", das an derselben Stelle wie ein Tier liegt, ist in Wahrheit das Tier
    (das Luftbild-Modell kennt keine Tiere und ordnet sie dem ähnlichsten Begriff zu)."""
    nur_tiere = [t for t in tiere if t[1] == "tier"]
    behalten = [e for e in haupt
                if not (e[1] == "fahrzeug" and any(_iou(e[3], t[3]) >= KOMBI_UEBERLAPPUNG for t in nur_tiere))]
    return doppelte_entfernen(behalten + tiere)


_fps_ruhig = {"zeit": 0.0, "wert": 0.0}


def fps_anzeige():
    """Bildrate für die Anzeige: nur zweimal pro Sekunde aktualisiert, damit die Zahl nicht flackert."""
    jetzt = time.time()
    if jetzt - _fps_ruhig["zeit"] >= 0.5:
        _fps_ruhig.update(zeit=jetzt, wert=aktuelle_fps)
    return _fps_ruhig["wert"]


# ---------------------------------------------------------------------------
# Temperatur und Lüfter (Werte werden höchstens 1x pro Sekunde gelesen)
# ---------------------------------------------------------------------------
_temp_cache = {"zeit": 0.0, "cpu": None, "luefter": None}


def temperatur_lesen():
    if time.time() - _temp_cache["zeit"] < 1.0:
        return _temp_cache["cpu"], _temp_cache["luefter"]
    cpu = luefter = None
    try:
        cpu = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        pass
    for pwm in Path("/sys/devices/platform/cooling_fan/hwmon").glob("hwmon*/pwm1"):
        try:
            luefter = int(pwm.read_text()) * 100 // 255
        except (OSError, ValueError):
            pass
    _temp_cache.update(zeit=time.time(), cpu=cpu, luefter=luefter)
    return cpu, luefter


# ---------------------------------------------------------------------------
# Overlay-Design  (Stil: professionelles Drohnen-/Kamera-HUD)
# ---------------------------------------------------------------------------
from PIL import Image, ImageDraw, ImageFont

# Farbsystem (RGB)
FARBE = {
    "panel":    (11, 18, 32),      # dunkles Navy für alle Flächen
    "linie":    (255, 255, 255),   # dünne Trennlinien (mit Transparenz)
    "text":     (236, 240, 245),
    "text2":    (148, 163, 184),   # gedämpfter Text / Beschriftungen
    "akzent":   (34, 211, 238),    # Markenfarbe (Cyan)
    "ok":       (34, 197, 94),
    "warn":     (245, 158, 11),
    "alarm":    (239, 68, 68),
}
DESIGN = {"mensch": (239, 68, 68), "tier": (34, 197, 94), "fahrzeug": (59, 130, 246)}
GRUPPE_TEXT = {"mensch": "PERSON", "tier": "TIER", "fahrzeug": "FAHRZEUG"}
GRUPPEN_REIHENFOLGE = {"mensch": 0, "tier": 1, "fahrzeug": 2}
NAMEN_SCHOEN = {"Gaemse": "Gämse", "Baer": "Bär"}
TABELLE_MAX_ZEILEN = 8
MODELL_NAME = "YOLOv8s · Hailo-8"
anzeige_schwelle = 0.45          # wird in main() gesetzt


def _schrift(groesse, schnitt="SemiBold"):
    """Inter (sudo apt install fonts-inter), sonst DejaVu als Ersatz."""
    kandidaten = [f"/usr/share/fonts/opentype/inter/Inter-{schnitt}.otf",
                  f"/usr/share/fonts/truetype/inter/Inter-{schnitt}.ttf"]
    kandidaten += (["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
                   if schnitt in ("SemiBold", "Bold", "Medium") else
                   ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"])
    for pfad in kandidaten:
        if Path(pfad).exists():
            return ImageFont.truetype(pfad, groesse)
    return ImageFont.load_default(groesse)


S = {
    "marke":   _schrift(17, "Bold"),
    "unter":   _schrift(11, "Medium"),
    "chip":    _schrift(12, "SemiBold"),
    "label":   _schrift(12, "Bold"),
    "wert":    _schrift(15, "SemiBold"),
    "klein":   _schrift(10, "Medium"),
    "zeile":   _schrift(13, "Medium"),
    "zahl":    _schrift(13, "SemiBold"),
    "uhr":     _schrift(14, "Medium"),
}


def _bgr(rgb):
    return rgb[2], rgb[1], rgb[0]


def _flaeche(bild, x0, y0, x1, y1, rgb, alpha):
    """Halbtransparente Fläche mit OpenCV."""
    h, w = bild.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
    if x1 <= x0 or y1 <= y0:
        return
    roi = bild[y0:y1, x0:x1]
    f = np.empty_like(roi)
    f[:] = _bgr(rgb)
    cv2.addWeighted(f, alpha, roi, 1 - alpha, 0, dst=roi)


def _pil_bereich(bild, x0, y0, x1, y1, malen):
    """Bildausschnitt nach PIL kopieren, bemalen und zurückschreiben (schnell)."""
    h, w = bild.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
    roi = bild[y0:y1, x0:x1]
    if roi.size == 0:
        return
    pil = Image.fromarray(roi[:, :, ::-1])
    malen(ImageDraw.Draw(pil))
    roi[:] = np.asarray(pil)[:, :, ::-1]


def _rahmen(bild, x0, y0, x1, y1, rgb, stark):
    """Dünner Rahmen + kräftige Ecken."""
    c = _bgr(rgb)
    cv2.rectangle(bild, (x0, y0), (x1, y1), c, 1, cv2.LINE_AA)
    l = max(8, min(int(min(x1 - x0, y1 - y0) * 0.18), 28))
    d = 3 if stark else 2
    for cx, cy, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(bild, (cx, cy), (cx + dx * l, cy), c, d, cv2.LINE_AA)
        cv2.line(bild, (cx, cy), (cx, cy + dy * l), c, d, cv2.LINE_AA)


def _fadenkreuz(bild):
    h, w = bild.shape[:2]
    cx, cy, c = w // 2, (h + 44 - 48) // 2, (230, 230, 230)
    for (a, b) in (((cx - 18, cy), (cx - 6, cy)), ((cx + 6, cy), (cx + 18, cy)),
                   ((cx, cy - 18), (cx, cy - 6)), ((cx, cy + 6), (cx, cy + 18))):
        cv2.line(bild, a, b, c, 1, cv2.LINE_AA)


def zeichnen(bild, erkennungen, fps):
    h, w = bild.shape[:2]
    oben_h, unten_h = 44, 48
    menschen = sum(1 for _, g, _, _ in erkennungen if g == "mensch")
    tiere = sum(1 for _, g, _, _ in erkennungen if g == "tier")
    fahrzeuge = sum(1 for _, g, _, _ in erkennungen if g == "fahrzeug")
    alarm = menschen > 0
    with aufnahme_sperre:
        rec = aufnahme["aktiv"]
        rec_start = aufnahme["start"]
    cpu, luefter = temperatur_lesen()

    # --- Detektionen -------------------------------------------------------
    _fadenkreuz(bild)
    labels = []
    for name, gruppe, score, (x0, y0, x1, y1) in erkennungen:
        rgb = DESIGN[gruppe]
        _rahmen(bild, x0, y0, x1, y1, rgb, gruppe == "mensch")
        for alt, neu in NAMEN_SCHOEN.items():
            name = name.replace(alt, neu)
        labels.append((name, gruppe, score, x0, y0, x1, y1))

    # --- Flächen (OpenCV, transparent) -------------------------------------
    _flaeche(bild, 0, 0, w, oben_h, FARBE["panel"], 0.78)
    _flaeche(bild, 0, h - unten_h, w, h, FARBE["panel"], 0.78)
    if alarm:
        _flaeche(bild, 0, oben_h, w, oben_h + 3, FARBE["alarm"], 0.95)       # Alarm-Linie
        cv2.rectangle(bild, (0, 0), (w - 1, h - 1), _bgr(FARBE["alarm"]), 2)  # Bildrand rot
    zeilen = sorted(((n, g, sc) for n, g, sc, *_ in labels),
                    key=lambda z: (GRUPPEN_REIHENFOLGE[z[1]], -z[2]))
    sichtbar = zeilen[:TABELLE_MAX_ZEILEN]
    tb, kopf, zh = 268, 52, 24
    th = kopf + max(1, len(sichtbar)) * zh + (zh if len(zeilen) > len(sichtbar) else 0) + 10
    tx, ty = w - tb - 14, oben_h + 14
    _flaeche(bild, tx, ty, tx + tb, ty + th, FARBE["panel"], 0.72)
    _flaeche(bild, tx, ty, tx + 3, ty + th, FARBE["akzent"], 0.9)              # Akzentkante

    # --- Labels an den Rahmen ---------------------------------------------
    for name, gruppe, score, x0, y0, x1, y1 in labels:
        rgb = DESIGN[gruppe]
        t1, t2 = name.upper(), f"{score:.0%}"
        b1 = int(S["label"].getlength(t1)) + 14
        b2 = int(S["label"].getlength(t2)) + 12
        lh = 20
        ly = y0 - lh if y0 - lh >= oben_h + 4 else y0 + 2
        lx = min(max(0, x0), w - b1 - b2)

        def tag(d, t1=t1, t2=t2, b1=b1, b2=b2, rgb=rgb):
            d.rectangle((0, 0, b1 - 1, lh - 1), fill=rgb)
            d.rectangle((b1, 0, b1 + b2 - 1, lh - 1), fill=FARBE["panel"])
            d.text((7, lh // 2), t1, font=S["label"], fill=(255, 255, 255), anchor="lm")
            d.text((b1 + 6, lh // 2), t2, font=S["label"], fill=rgb, anchor="lm")
        _pil_bereich(bild, lx, ly, lx + b1 + b2, ly + lh, tag)

    # --- Kopfleiste ---------------------------------------------------------
    def kopfleiste(d):
        # Logo: Ring mit Punkt
        d.ellipse((16, 12, 36, 32), outline=FARBE["akzent"], width=2)
        d.ellipse((23, 19, 29, 25), fill=FARBE["akzent"])
        d.text((46, 22), "SKY EYE", font=S["marke"], fill=FARBE["text"], anchor="lm")
        x = 46 + S["marke"].getlength("SKY EYE") + 12
        d.line((x, 13, x, 31), fill=(70, 80, 100), width=1)
        d.text((x + 12, 22), "SUCHE & RETTUNG  ·  OBJEKTERKENNUNG", font=S["unter"],
               fill=FARBE["text2"], anchor="lm")
        # Status-Chip in der Mitte
        if alarm:
            txt, farbe = f"PERSON ERKANNT  ·  {menschen}", FARBE["alarm"]
        else:
            txt, farbe = "SYSTEM AKTIV  ·  SUCHE LÄUFT", FARBE["ok"]
        cb = int(S["chip"].getlength(txt)) + 40
        cx0 = w // 2 - cb // 2
        if alarm:
            d.rounded_rectangle((cx0, 9, cx0 + cb, 35), radius=13, fill=farbe)
            d.ellipse((cx0 + 12, 18, cx0 + 20, 26), fill=(255, 255, 255))
            d.text((cx0 + 28, 22), txt, font=S["chip"], fill=(255, 255, 255), anchor="lm")
        else:
            d.rounded_rectangle((cx0, 9, cx0 + cb, 35), radius=13, outline=farbe, width=1)
            d.ellipse((cx0 + 12, 18, cx0 + 20, 26), fill=farbe)
            d.text((cx0 + 28, 22), txt, font=S["chip"], fill=farbe, anchor="lm")
        # Rechts: Aufnahme + Uhr
        uhr = datetime.now().strftime("%d.%m.%Y   %H:%M:%S")
        uw = S["uhr"].getlength(uhr)
        d.text((w - 16 - uw, 22), uhr, font=S["uhr"], fill=FARBE["text"], anchor="lm")
        if rec:
            dauer = int(time.time() - rec_start)
            rt = f"REC  {dauer // 60:02d}:{dauer % 60:02d}"
            rw = S["chip"].getlength(rt) + 30
            rx = w - 16 - uw - 22 - rw
            d.rounded_rectangle((rx, 10, rx + rw, 34), radius=4, outline=FARBE["alarm"], width=1)
            if int(time.time() * 2) % 2 == 0:
                d.ellipse((rx + 9, 18, rx + 17, 26), fill=FARBE["alarm"])
            d.text((rx + 23, 22), rt, font=S["chip"], fill=FARBE["alarm"], anchor="lm")
    _pil_bereich(bild, 0, 0, w, oben_h, kopfleiste)

    # --- Fußleiste (Telemetrie) -------------------------------------------
    def fussleiste(d):
        # Jedes Feld hat eine FESTE Breite (nach dem längsten möglichen Wert), damit nichts wackelt,
        # wenn sich Bildrate, Temperatur oder Lüfter ändern.
        felder = []
        if cpu is not None:
            f = FARBE["alarm"] if cpu >= 80 else FARBE["warn"] if cpu >= 70 else FARBE["text"]
            felder.append(("CPU-TEMPERATUR", f"{cpu:.1f} °C", f, "88.8 °C"))
        if luefter is not None:
            felder.append(("LÜFTER", f"{luefter} %", FARBE["text"], "100 %"))
        felder += [("BILDRATE", f"{fps_anzeige():.0f} FPS", FARBE["text"], "888 FPS"),
                   ("MODELL", MODELL_NAME, FARBE["text"], MODELL_NAME),
                   ("SCHWELLE", f"{anzeige_schwelle:.0%}", FARBE["text"], "100%")]
        x = 18
        for titel, wert, farbe, muster in felder:
            d.text((x, 9), titel, font=S["klein"], fill=FARBE["text2"])
            d.text((x, 23), wert, font=S["wert"], fill=farbe)
            x += max(S["wert"].getlength(muster), S["wert"].getlength(wert), S["klein"].getlength(titel)) + 30
            d.line((x - 15, 12, x - 15, 38), fill=(55, 65, 85), width=1)
        # Rechts: Zähler je Gruppe
        x = w - 18
        for gruppe, anzahl in (("fahrzeug", fahrzeuge), ("tier", tiere), ("mensch", menschen)):
            titel = {"mensch": "PERSONEN", "tier": "TIERE", "fahrzeug": "FAHRZEUGE"}[gruppe]
            breite = max(S["klein"].getlength(titel), 40)
            x -= breite
            farbe = DESIGN[gruppe] if anzahl else FARBE["text2"]
            d.text((x, 9), titel, font=S["klein"], fill=FARBE["text2"])
            d.ellipse((x, 28, x + 8, 36), fill=farbe)
            d.text((x + 14, 23), str(anzahl), font=S["wert"], fill=FARBE["text"] if anzahl else FARBE["text2"])
            x -= 26
    _pil_bereich(bild, 0, h - unten_h, w, h, fussleiste)

    # --- Detektionsliste ----------------------------------------------------
    def liste(d):
        d.text((16, 12), "DETEKTIONEN", font=S["chip"], fill=FARBE["text"])
        badge = str(len(zeilen))
        bw = S["chip"].getlength(badge) + 14
        d.rounded_rectangle((tb - 14 - bw, 10, tb - 14, 28), radius=9,
                            fill=FARBE["alarm"] if alarm else (40, 52, 75))
        d.text((tb - 14 - bw / 2, 19), badge, font=S["chip"], fill=(255, 255, 255), anchor="mm")
        d.text((16, 36), "KLASSE", font=S["klein"], fill=FARBE["text2"])
        d.text((tb - 14, 36), "KONFIDENZ", font=S["klein"], fill=FARBE["text2"], anchor="ra")
        d.line((14, kopf - 2, tb - 14, kopf - 2), fill=(55, 65, 85), width=1)
        if not sichtbar:
            d.text((16, kopf + 5), "Keine Objekte im Bild", font=S["zeile"], fill=FARBE["text2"])
            return
        bx0, bx1 = 140, tb - 58
        for i, (name, gruppe, score) in enumerate(sichtbar):
            y = kopf + i * zh + 4
            rgb = DESIGN[gruppe]
            d.rectangle((16, y + 5, 22, y + 11), fill=rgb)
            txt = name
            while S["zeile"].getlength(txt) > bx0 - 42 and len(txt) > 4:
                txt = txt[:-2] + "…"
            d.text((30, y + 8), txt, font=S["zeile"], fill=FARBE["text"], anchor="lm")
            d.rectangle((bx0, y + 7, bx1, y + 9), fill=(45, 55, 75))
            d.rectangle((bx0, y + 7, bx0 + int((bx1 - bx0) * score), y + 9), fill=rgb)
            d.text((tb - 14, y + 8), f"{score:.0%}", font=S["zahl"], fill=FARBE["text"], anchor="rm")
        if len(zeilen) > len(sichtbar):
            d.text((30, kopf + len(sichtbar) * zh + 12), f"+ {len(zeilen) - len(sichtbar)} weitere",
                   font=S["zeile"], fill=FARBE["text2"], anchor="lm")
    _pil_bereich(bild, tx + 3, ty, tx + tb, ty + th, liste)


def main():
    global ausgabe_jpg, aktuelle_fps, anzeige_schwelle, live_erkennungen, SCHWELLE_MENSCH
    ap = argparse.ArgumentParser(description="Sky Eye Testmodus")
    ap.add_argument("--quelle", required=True,
                    help="pi (Pi-Kamera), Stream-URL, Webcam-Nummer (0), Videodatei oder Foto")
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--threshold-mensch", type=float, default=0.35,
                    help="Eigene Schwelle für Personen (Standard 0.35) – Personen sollen nicht übersehen werden")
    ap.add_argument("--fokus", default="auto",
                    help="Camera Module 3: auto (Dauer-Autofokus, Standard), unendlich (für den Flug) oder Abstand in Metern")
    ap.add_argument("--position", help="Test-Koordinaten ohne GPS, z. B. 48.2082,16.3738")
    ap.add_argument("--demo-flug", metavar="LAT,LON",
                    help="Simulierter Suchflug ab diesem Startpunkt (für Vorführungen ohne GPS)")
    ap.add_argument("--schleife", action="store_true",
                    help="Videodatei endlos wiederholen (für Vorführungen)")
    ap.add_argument("--modell", help="Eigenes nachtrainiertes Modell (.hef), z. B. skyeye_luftbild.hef")
    ap.add_argument("--klassen", help="Klassenliste zum eigenen Modell (.json), z. B. skyeye_luftbild_klassen.json")
    ap.add_argument("--ohne-tiermodell", action="store_true",
                    help="Bei --modell NICHT zusätzlich das Standardmodell für Tiere laden")
    ap.add_argument("--keine-farben", action="store_true", help="Farberkennung ausschalten")
    ap.add_argument("--osd", metavar="PORT",
                    help="Funde in der DJI-Brille melden, über den FC (z. B. /dev/ttyAMA0)")
    ap.add_argument("--osd-gruppen", default="tier",
                    help="Welche Funde ins OSD sollen (tier, mensch, fahrzeug; Standard: tier)")
    ap.add_argument("--osd-dauer", type=float, default=5.0, help="Sekunden, die eine Meldung sichtbar bleibt")
    ap.add_argument("--funde", default="mensch,tier",
                    help="Welche Gruppen automatisch als Fund gespeichert werden (mensch,tier,fahrzeug)")
    args = ap.parse_args()
    SCHWELLE_MENSCH = args.threshold_mensch
    anzeige_schwelle = args.threshold
    global test_position
    if args.position:
        lat, lon = (float(v) for v in args.position.split(","))
        test_position = (lat, lon)
    global demo_flug, fund_gruppen
    if args.demo_flug:
        lat, lon = (float(v) for v in args.demo_flug.split(","))
        demo_flug = {"start": (lat, lon), "t0": time.time()}
        print(f"DEMO-FLUG aktiv – simulierte Position ab {lat:.5f}, {lon:.5f}")
    fund_gruppen = {g.strip() for g in args.funde.split(",") if g.strip()}
    global MODELL, MODELL_NAME, ZIELKLASSEN, farben_an
    farben_an = not args.keine_farben
    if args.modell:
        if not args.klassen:
            raise SystemExit("Zu --modell gehört auch --klassen (die .json mit den Klassennamen).")
        MODELL = args.modell
        MODELL_NAME = Path(args.modell).stem + " · Hailo-8"
        klassen = json.loads(Path(args.klassen).read_text())      # [["Mensch","mensch"], ["Fahrzeug","fahrzeug"], ...]
        ZIELKLASSEN = {i: (n, g) for i, (n, g) in enumerate(klassen)}
        print(f"Eigenes Modell: {MODELL} mit {len(ZIELKLASSEN)} Klassen: {', '.join(n for n, _ in klassen)}")
    kombi = (bool(args.modell) and not args.ohne_tiermodell
             and "tier" not in {g for _, g in ZIELKLASSEN.values()} and Path(STANDARD_MODELL).is_file())
    global osd, osd_gruppen
    osd_gruppen = {g.strip() for g in args.osd_gruppen.split(",") if g.strip()}
    fund_gruppen |= osd_gruppen                                  # OSD-Gruppen müssen auch Funde sein
    if args.osd:
        try:
            osd = OsdMelder(args.osd, dauer=args.osd_dauer)
        except Exception as fehler:
            print(f"OSD nicht verfügbar ({fehler}) – Erkennung läuft ohne Brillen-Meldung weiter")

    quelle = int(args.quelle) if args.quelle.isdigit() else args.quelle
    ist_foto = isinstance(quelle, str) and quelle.lower().endswith((".jpg", ".jpeg", ".png"))

    with contextlib.ExitStack() as stapel:
        hailo = stapel.enter_context(Hailo(MODELL))
        mh, mb, _ = hailo.get_input_shape()
        global tier_hailo
        if kombi:
            try:
                tier_hailo = stapel.enter_context(Hailo(STANDARD_MODELL))
                th, tb, _ = tier_hailo.get_input_shape()
                MODELL_NAME = Path(MODELL).stem + " + YOLOv8s · Hailo-8"
                print("Kombi-Modus: Menschen/Fahrzeuge aus dem eigenen Modell, Tiere aus dem Standardmodell")
            except Exception as fehler:
                tier_hailo = None
                print(f"Tiermodell konnte nicht zusätzlich geladen werden ({fehler}) – nur {Path(MODELL).stem}")

        pi_kamera = None
        if quelle == "pi":
            from picamera2 import Picamera2
            pi_kamera = Picamera2()
            # "RGB888" liefert bei Picamera2 die Byte-Reihenfolge BGR -> passt direkt zu OpenCV
            pi_kamera.configure(pi_kamera.create_video_configuration(
                main={"size": (1280, 720), "format": "RGB888"}))
            pi_kamera.start()
            fokus_einstellen(pi_kamera, args.fokus)
            print(f"Pi-Kamera gestartet: {pi_kamera.camera_properties.get('Model', '?')}")
        elif ist_foto:
            bilder = [cv2.imread(quelle)]
            if bilder[0] is None:
                raise SystemExit(f"Foto nicht lesbar: {quelle}")
        else:
            if isinstance(quelle, str) and not quelle.startswith(("http://", "https://", "rtsp://")):
                if not Path(quelle).is_file():
                    raise SystemExit(f"Datei nicht gefunden: {quelle}\n"
                                     f"Vorhandene Videos hier: {', '.join(p.name for p in Path('.').glob('*.mp4')) or 'keine'}")
                cap = cv2.VideoCapture(quelle, cv2.CAP_FFMPEG)        # Videodateien direkt mit FFmpeg
                if not cap.isOpened():
                    cap = cv2.VideoCapture(quelle)
            else:
                cap = cv2.VideoCapture(quelle)
            if not cap.isOpened():
                raise SystemExit(f"Quelle nicht erreichbar: {quelle}")
        ist_videodatei = isinstance(quelle, str) and not ist_foto and Path(quelle).is_file()
        video_fps = cap.get(cv2.CAP_PROP_FPS) if ist_videodatei else 0
        if ist_videodatei:
            print(f"Videodatei: {Path(quelle).name} ({video_fps:.0f} FPS"
                  f"{', Endlosschleife' if args.schleife else ''})")
        naechstes_bild = time.time()

        AUFNAHME_ORDNER.mkdir(exist_ok=True)
        flug_starten()
        rassen_modell_laden()
        server = ThreadingHTTPServer(("0.0.0.0", WEB_PORT), WebHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        letzte_meldung, t_alt, fps = {}, time.time(), 0.0
        print(f"Testmodus läuft – Ergebnis im Browser: http://{eigene_ip()}:{WEB_PORT}")
        print("Beenden mit Ctrl+C")

        while True:
            if pi_kamera is not None:
                bild = pi_kamera.capture_array("main")
            elif ist_foto:
                bild = bilder[0].copy()
            else:
                ok, bild = cap.read()
                if not ok and ist_videodatei and args.schleife:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)            # Video von vorne
                    ok, bild = cap.read()
                if not ok:
                    print("Keine Bilder mehr von der Quelle.")
                    break
                if ist_videodatei and video_fps > 0:              # in Echtzeit abspielen
                    naechstes_bild = max(naechstes_bild + 1 / video_fps, time.time() - 0.5)
                    time.sleep(max(0.0, naechstes_bild - time.time()))

            if bild.shape[1] > 1280:                               # große Videos verkleinern (schneller)
                bild = cv2.resize(bild, (1280, round(bild.shape[0] * 1280 / bild.shape[1])))
            h, w = bild.shape[:2]
            rgb = cv2.cvtColor(bild, cv2.COLOR_BGR2RGB)
            eingabe, lb = letterbox(rgb, mb, mh)
            auftrag = _starten(hailo, eingabe)
            tier_auftrag = None
            if tier_hailo is not None:                             # beide Modelle rechnen gleichzeitig
                t_eingabe, t_lb = letterbox(rgb, tb, th)
                tier_auftrag = _starten(tier_hailo, t_eingabe)
            erkennungen = auswerten(_ergebnis(auftrag), w, h, args.threshold, lb=lb)
            if tier_auftrag is not None:
                # Standardmodell liefert Tiere UND zusätzlich Menschen/Fahrzeuge aus normaler Perspektive
                # (das Luftbild-Modell kennt nur die Sicht von oben) – doppelte Rahmen werden danach entfernt
                tiere = auswerten(_ergebnis(tier_auftrag), w, h, args.threshold,
                                  klassen=STANDARD_KLASSEN, lb=t_lb)
                erkennungen = kombinieren(erkennungen, tiere)
            erkennungen = doppelte_entfernen(erkennungen)
            erkennungen = rassen_ergaenzen(bild, erkennungen)

            jetzt = time.time()
            fps = 0.9 * fps + 0.1 * (1 / max(jetzt - t_alt, 1e-3))
            t_alt = jetzt
            aktuelle_fps = fps
            for name, gruppe, score, _ in erkennungen:
                if jetzt - letzte_meldung.get(gruppe, 0) >= 2:
                    letzte_meldung[gruppe] = jetzt
                    print(f"[{time.strftime('%H:%M:%S')}] {REAKTION[gruppe]}: {name} ({score:.0%})")

            letzte_zaehlung.update(zaehlen(erkennungen))
            live_erkennungen = {"zeit": jetzt, "liste": [
                {"name": n, "gruppe": g, "score": round(sc, 3),
                 "box": [round(b[0] / w, 4), round(b[1] / h, 4), round(b[2] / w, 4), round(b[3] / h, 4)]}
                for n, g, sc, b in erkennungen]}
            zeichnen(bild, erkennungen, fps)
            video_bild_schreiben(bild, letzte_zaehlung)
            ok, jpg = cv2.imencode(".jpg", bild, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with ausgabe_sperre:
                    ausgabe_jpg = jpg.tobytes()
                fund_pruefen(erkennungen, jpg.tobytes())
            spur_ergaenzen()
            if ist_foto:
                cv2.imwrite("ergebnis.jpg", bild)
                print("Ergebnis gespeichert: ergebnis.jpg")
                break


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBeendet.")
    finally:
        with aufnahme_sperre:
            if aufnahme["writer"] is not None:
                aufnahme["writer"].release()
                print(f"Video gespeichert: {aufnahme['datei'].name}")
