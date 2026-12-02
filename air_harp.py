#!/usr/bin/env python3
"""
Arpa de aire: cuerdas de luz entre tus dedos.

  * Pellizca (pulgar + índice) con las dos manos: sujetas los extremos de una cuerda.
  * Sepáralas para estirarla. Más larga = más grave (Do pentatónica, 2 octavas, sonido de guitarra).
  * Suelta la pinza: la cuerda se queda flotando.
  * Cruza una cuerda con el dedo índice para que suene. Cada cruce es una nota.
  * Junta pulgar e índice (aro naranja) para mover la mano sin tocar nada, como si levantaras el dedo.

Teclas: C borrar · Z deshacer · E cambiar de escala · G cuerdas de la escala en vertical · M guía de melodía
        R grabar vídeo · S captura · F pantalla completa (Esc la quita) · H ayuda · D datos de la pinza · Q salir
"""

from __future__ import annotations

import argparse
import colorsys
import glob
import itertools
import json
import math
import os
import queue
import shutil
import ssl
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.request
import wave
from collections import deque
from dataclasses import dataclass, field

os.environ.setdefault("GLOG_minloglevel", "2")       # menos ruido de MediaPipe en la terminal
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import mediapipe as mp  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402
from mediapipe.tasks.python.core.base_options import BaseOptions  # noqa: E402

try:
    import sounddevice as sd
except Exception as exc:  # p. ej. falta PortAudio
    sd = None
    SD_IMPORT_ERROR = exc


HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = os.path.join(HERE, "models", "hand_landmarker.task")
CAPTURES_DIR = os.path.join(HERE, "capturas")
RECORDINGS_DIR = os.path.join(HERE, "grabaciones")
MELODIES_DIR = os.path.join(HERE, "melodias")
WINDOW = "Arpa de aire"

# ---------------------------------------------------------------- música
SAMPLE_RATE = 44100
BASE_FREQ = 130.81  # Do3: el registro central de una guitarra
# Escalas: (nombre de la nota, semitonos sobre Do3), de la más grave a la más aguda.
SCALES = {
    # Do mayor pentatónica, 2 octavas: suena bien toques lo que toques
    "pentatonica": [("Do3", 0), ("Re3", 2), ("Mi3", 4), ("Sol3", 7), ("La3", 9), ("Do4", 12),
                    ("Re4", 14), ("Mi4", 16), ("Sol4", 19), ("La4", 21), ("Do5", 24)],
    # Do mayor completa, 2 octavas: para tocar melodías
    "mayor": [("Do3", 0), ("Re3", 2), ("Mi3", 4), ("Fa3", 5), ("Sol3", 7), ("La3", 9), ("Si3", 11), ("Do4", 12),
              ("Re4", 14), ("Mi4", 16), ("Fa4", 17), ("Sol4", 19), ("La4", 21), ("Si4", 23), ("Do5", 24)],
    # Do mayor una octava más arriba (hasta Mi5): el registro de una ocarina
    "aguda": [("Do4", 12), ("Re4", 14), ("Mi4", 16), ("Fa4", 17), ("Sol4", 19), ("La4", 21), ("Si4", 23),
              ("Do5", 24), ("Re5", 26), ("Mi5", 28)],
    # Las cinco notas de la ocarina de Zelda: Ocarina of Time
    "ocarina": [("Re4", 14), ("Fa4", 17), ("La4", 21), ("Si4", 23), ("Re5", 26)],
}
SCALE_LABELS = {"pentatonica": "pentatónica", "mayor": "mayor", "aguda": "mayor aguda", "ocarina": "ocarina"}
SCALE = list(SCALES["pentatonica"])  # la escala activa. Índice 0 = la nota más grave.


def set_scale(name: str):
    SCALE[:] = SCALES[name]


def load_melodies(folder: str = MELODIES_DIR) -> list[dict]:
    """Lee las melodías del modo guía: primero las tuyas (melodias/mias/*.txt) y luego melodias/*.txt.

    Cada archivo es texto: una primera línea «# Título», una línea «escala: mayor» (o pentatonica,
    aguda u ocarina) y las notas en orden, separadas por espacios, con los nombres de esa escala.
    """
    found = []
    paths = sorted(glob.glob(os.path.join(folder, "mias", "*.txt"))) + sorted(glob.glob(os.path.join(folder, "*.txt")))
    for path in paths:
        title, scale, names = None, "mayor", []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("#"):
                    title = title or line.lstrip("# ").strip()
                elif line.lower().startswith("escala:"):
                    scale = line.split(":", 1)[1].strip().lower()
                else:
                    names += line.split()
        known = [n for n, _ in SCALES.get(scale, [])]
        bad = sorted({n for n in names if n not in known})
        if not names or bad or not known:
            why = f"la escala «{scale}» no existe" if not known else f"notas que no están en la escala {scale}: {' '.join(bad)}" if bad else "no tiene notas"
            print(f"Aviso: no uso la melodía {os.path.basename(path)} ({why}).")
            continue
        found.append({"title": title or os.path.splitext(os.path.basename(path))[0], "scale": scale,
                      "notes": [known.index(n) for n in names]})
    return found


MAX_VOICES = 16
MASTER_GAIN = 0.55       # volumen general. Con margen: varias notas a la vez no saturan
AUDIO_LATENCY = 0.03     # s de colchón de audio. Más bajo responde antes, pero puede chasquear
RELEASE = int(0.03 * SAMPLE_RATE)  # muestras que tarda en apagarse una nota cuando se corta

# ---------------------------------------------------------------- gestos
# Las distancias van en fracciones del ancho de la imagen, así no dependen de la resolución.
MIN_LEN = 0.10           # cuerdas más cortas se descartan
MAX_LEN = 0.80           # a partir de esta longitud suena la nota más grave
# Pinza (pulgar e índice juntos). Umbrales sacados de una sesión real de 3 minutos: con la pinza hecha,
# la separación medida en la imagen queda casi siempre por debajo de 0,2 tamaños de mano; la medida en
# 3D de MediaPipe, en cambio, baila entre 0,1 y 0,7, así que solo sirve para descartar casos claros.
PINCH_ON = 0.22          # separación en la imagen por debajo de la cual es una pinza
PINCH_OFF = 0.38         # ... y por encima de la cual deja de serlo. Entre las dos, se queda como estaba
PINCH_SURE = 0.10        # tan juntos en la imagen que la mano se silencia al momento, sin esperar a confirmarlo
PINCH_3D_OPEN = 0.85     # si en 3D están así de separados no es una pinza, aunque en la imagen se vean juntos
                         # (pasa cuando el índice apunta hacia la cámara)
PLUCK_FINGERS = (1,)     # qué dedos tocan las cuerdas: 0 pulgar, 1 índice, 2 corazón, 3 anular, 4 meñique
DRAW_HOLD = 0.25         # la cuerda aparece al momento, pero solo se queda si las dos pinzas aguantan estos
                         # segundos. Una pinza doble de un instante (un accidente) no deja cuerda
HOLD_OPEN = 0.45         # una cuerda sujeta solo se suelta cuando los dedos se separan con claridad (más que esto)...
HOLD_RELEASE = 0.12      # ... durante estos segundos seguidos. Una mala lectura suelta no la suelta
HOLD_MISSING = 30        # frames que se espera a una mano que sujeta una cuerda si la cámara la pierde
DRAW_MARGIN = 0.04       # ... y lejos del borde de la imagen, donde las manos se leen mal al entrar
PINCH_MUTES = True       # con el pulgar pegado al índice la mano no toca: es la forma de «levantar el dedo»
CROSS_MARGIN = 0.004     # la yema tiene que pasar esta distancia al otro lado de la cuerda para que cuente
                         # el cruce (evita que una yema parada justo encima la haga sonar sin parar)
SPEED_WINDOW = 0.15      # el volumen sale de la velocidad máxima del dedo en estos últimos segundos
STRUM_SPREAD = 0.06      # varias cuerdas cruzadas de golpe suenan en orden, repartidas en estos segundos como mucho
NEW_STRING_GRACE = 0.15  # s en los que una cuerda recién creada no se puede tocar
MAX_STRINGS = 48
# Manos fantasma. En una sesión real, casi la mitad de las «manos» detectadas duraban menos de 8 frames:
# duplicados de la mano de verdad (la misma mano detectada dos veces, casi encima) y manos a medio entrar.
HAND_CONFIRM = 3         # frames seguidos que tiene que verse una mano nueva antes de contar (dibujarse, tocar, pellizcar)
DUPLICATE_DIST = 1.0     # dos detecciones con las muñecas más cerca que esto (en tamaños de mano) son la misma mano
# ¿Es una mano de verdad? Lo decide su forma. MediaPipe reconstruye cada mano en 3D, y a veces toma por mano
# algo que no lo es (un hombro desnudo, un póster). Medido en dos sesiones reales, una mano de verdad cumple
# casi siempre al menos cuatro de estas cinco condiciones, y un hombro casi nunca más de dos:
HAND_SCORE_MIN = 0.93    # 1) el modelo está seguro de ella
HAND_FINGERS_MIN = 0.75  # 2) en 3D los dedos miden al menos esto respecto a la palma (anatomía: no cambia con el gesto)
HAND_DEPTH_MIN = 0.6     # 3) en 3D tiene fondo: no es plana (rango de profundidad / palma)
HAND_FIT_MAX = 0.13      # 4) la forma en la imagen coincide con la reconstrucción 3D (desajuste / palma)
HAND_PALM_CM = (8.3, 10.3)  # 5) la palma reconstruida mide lo que mide una palma
HAND_POINTS_MIN = 4      # cuántas de las cinco tiene que cumplir un frame para contar como «forma de mano»
HAND_VOTES = 20          # se mira la forma de los últimos frames
HAND_VOTES_ON = 0.5      # empieza a contar cuando la mitad de los últimos 10 tienen forma de mano...
HAND_POINTS_OFF = 1.6    # ... y solo deja de contar si la media de puntos de los últimos 20 cae por debajo de esto:
                         # una mano de verdad en mala postura ronda los 3-4 puntos; un hombro, 0-2
MIN_HAND_SIZE = 0.035    # manos más pequeñas que esto (muñeca-nudillo, en anchos de imagen) se ignoran
MAX_HAND_MISSING = 8     # frames que aguantamos una mano perdida antes de olvidarla. Si vuelve antes,
                         # las cuerdas que cruzó mientras no se la veía suenan igualmente
MATCH_DIST = 0.40        # salto máximo de la muñeca entre frames para seguir siendo «la misma mano»
                         # (crece con cada frame que lleva perdida, hasta MATCH_DIST_MAX)
MATCH_DIST_MAX = 0.7
# Suavizado de las manos (filtro «One Euro»): con la mano quieta o lenta suaviza mucho, para que no
# tiemble; cuanto más rápido se mueve, menos suaviza, para que no vaya con retraso.
SMOOTH_MIN_CUTOFF = 1.0  # Hz. Más bajo = más suave en reposo (y algo más de retraso al arrancar)
SMOOTH_BETA = 40.0       # cuánto se afloja el suavizado por cada ancho/s de velocidad. Más alto = menos retraso
SMOOTH_FLOOR = 0.10      # anchos/s. Por debajo de esta velocidad, el movimiento se trata como temblor de la detección
GHOST_FRAMES = 4         # frames que una mano perdida se sigue dibujando (atenuada) donde estaba

# ---------------------------------------------------------------- aspecto
VIDEO_DIM = 0.72         # brillo del vídeo de fondo (1 = sin oscurecer)
HAND_GREEN = (70, 210, 60)      # colores en BGR
HAND_RED = (45, 45, 215)
PINCH_ORANGE = (40, 150, 255)
TICK_SPACING = 0.034     # separación de las marcas de la cuerda
# Hebras de una cuerda vibrando: (modo, amplitud relativa, velocidad relativa, fase)
STRANDS = [(1, 1.0, 1.0, 0.0), (1, -0.8, 1.13, 0.9), (2, 0.55, 1.9, 0.4), (2, -0.45, 2.2, 2.0), (3, 0.3, 3.1, 1.1)]
MAX_SPARKS = 900

# ---------------------------------------------------------------- grabación
REC_FPS = 30             # el vídeo sale a fps constantes aunque la cámara vaya a otro ritmo
REC_COUNTDOWN = 3.0      # s de cuenta atrás tras pulsar R, para colocar las manos
REC_MAX_SECONDS = 600    # una grabación olvidada se cierra sola a los 10 minutos

WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9
INDEX_MCP, INDEX_PIP, INDEX_DIP, PINKY_MCP = 5, 6, 7, 17
TIPS = [4, 8, 12, 16, 20]
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

CAMERA_HELP = """
No puedo abrir la cámara.
  * En macOS: Ajustes del Sistema > Privacidad y seguridad > Cámara, activa la app
    desde la que ejecutas esto (Terminal, iTerm, VS Code...) y vuelve a ejecutar.
  * Si tienes varias cámaras, prueba con:  python air_harp.py --camara 1
"""


# ================================================================ utilidades
def note_freq(idx: int) -> float:
    return BASE_FREQ * 2 ** (SCALE[idx][1] / 12)


def note_color(idx: int, sat: float = 0.6) -> tuple[float, float, float]:
    """BGR. De las graves a las agudas: rosa, amarillo, verde, cian. `sat` baja = más pastel."""
    t = idx / (len(SCALE) - 1)
    r, g, b = colorsys.hsv_to_rgb(((320 + 230 * t) % 360) / 360, sat, 1.0)
    return (b * 255, g * 255, r * 255)


def bgr(col) -> tuple[int, int, int]:
    return tuple(int(min(255, max(0, c))) for c in col)


def ip(p) -> tuple[int, int]:
    return (int(round(float(p[0]))), int(round(float(p[1]))))


def segment_cross(p0, p1, a, b) -> tuple[float, float] | None:
    """Si el recorrido de la yema p0->p1 cruza la cuerda a-b, devuelve (t, u): en qué punto del
    recorrido (0..1) y en qué punto de la cuerda (0..1)."""
    r, s, q = p1 - p0, b - a, a - p0
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < 1e-9:
        return None
    t = (q[0] * s[1] - q[1] * s[0]) / denom
    u = (q[0] * r[1] - q[1] * r[0]) / denom
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return float(t), float(u)
    return None


def point_to_segment(p, a, b) -> tuple[float, float]:
    """Distancia del punto p a la cuerda a-b y posición (0..1) del punto más cercano."""
    ab = b - a
    u = float(np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + u * ab))), u


class OneEuro:
    """Filtro One Euro (Casiez et al.) sobre un array de puntos. Un paso bajo cuya frecuencia de
    corte sube con la velocidad: quita el temblor en reposo sin añadir retraso en los movimientos.

    La velocidad se mide como rapidez (sin dirección), para que un vaivén rápido del dedo cuente
    como movimiento y no se confunda con temblor.
    """

    def __init__(self, min_cutoff: float, beta: float, scale: float, floor: float = 0.0, speed_cutoff: float = 4.0):
        self.min_cutoff, self.beta, self.scale = min_cutoff, beta, scale  # scale: píxeles por unidad de velocidad
        self.floor = floor  # velocidad que se considera puro temblor de la detección
        self.speed_cutoff = speed_cutoff
        self.x = None
        self.speed = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2 * np.pi * cutoff * dt))

    def reset(self, x):
        self.x = np.array(x, dtype=np.float32)
        self.speed = np.zeros(self.x.shape[:-1] + (1,), dtype=np.float32)
        return self.x

    def __call__(self, x, dt: float):
        if self.x is None or dt <= 0 or dt > 0.25:
            return self.reset(x)
        now_speed = np.linalg.norm(x - self.x, axis=-1, keepdims=True) / dt / self.scale
        self.speed = self.speed + self._alpha(self.speed_cutoff, dt) * (now_speed - self.speed)
        a = self._alpha(self.min_cutoff + self.beta * np.maximum(0.0, self.speed - self.floor), dt)
        self.x = (self.x + a * (x - self.x)).astype(np.float32)
        return self.x


# OpenCV 5 dibuja tildes y eñes; OpenCV 4 (el que hay para Mac Intel) las pinta como «?».
_CV2_ASCII_ONLY = int(cv2.__version__.split(".")[0]) < 5


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def put_text(img, text, org, scale, color=(235, 235, 235), thick=1, center=False):
    font = cv2.FONT_HERSHEY_SIMPLEX
    if _CV2_ASCII_ONLY:
        text = _ascii(text)
    x, y = org
    if center:
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        x, y = x - tw / 2, y + th / 2
    off = max(1, int(round(2 * scale)))
    cv2.putText(img, text, (int(x) + off, int(y) + off), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, text, (int(x), int(y)), font, scale, bgr(color), thick, cv2.LINE_AA)


def draw_polys(img, polys, color, thickness):
    """Una o varias polilíneas suaves con precisión subpíxel. `polys`: array (n, puntos, 2) o lista de arrays."""
    if isinstance(polys, np.ndarray) and polys.ndim == 2:
        polys = [polys]
    ps = [np.round(np.asarray(p, dtype=np.float64) * 16).astype(np.int32) for p in polys]
    cv2.polylines(img, ps, False, bgr(color), max(1, int(round(thickness))), cv2.LINE_AA, shift=4)


# ================================================================ sonido
def make_note(freq: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Una cuerda de guitarra acústica pulsada, construida armónico a armónico.

      * Los armónicos salen de pulsar la cuerda a un quinto de su longitud, cerca de la boca.
      * Los agudos se apagan mucho antes que los graves: ataque brillante y cola redonda.
      * Cada armónico cae en dos tiempos, como una cuerda real (rápido al principio, lento después).
      * La caja de madera refuerza los graves y da un pequeño golpe sordo en el ataque.
    """
    dur = 3.0
    t = np.arange(int(sr * dur)) / sr
    pluck_at, stiffness = 0.2, 0.00008
    tone = np.zeros_like(t)
    for k in range(1, 60):
        fk = freq * k * math.sqrt(1 + stiffness * k * k)  # las cuerdas reales son un pelín inarmónicas
        if fk > 9000:
            break
        amp = math.sin(math.pi * k * pluck_at) / k
        body = (1 + 0.9 * math.exp(-((fk - 200) / 90) ** 2) + 0.45 * math.exp(-((fk - 420) / 130) ** 2)) \
            / (1 + (fk / 6000) ** 2)
        rate = 1.6 + 3.0 * (fk / 1000) + 0.35 * (fk / 1000) ** 2
        env = 0.7 * np.exp(-t * rate) + 0.3 * np.exp(-t * rate * 0.35)
        tone += amp * body * env * np.sin(2 * np.pi * fk * t)
    tone /= np.max(np.abs(tone))
    # la caja: resonancias del aire y de la tapa, que suenan como un golpecito sordo al pulsar
    for f_body, amp, rate in ((105, 0.22, 28), (205, 0.16, 38), (410, 0.07, 55)):
        tone += amp * np.exp(-t * rate) * np.sin(2 * np.pi * f_body * t)
    # el roce del dedo: una ráfaga muy corta de ruido filtrado
    rng = np.random.default_rng(int(freq * 100))
    n = int(0.012 * sr)
    noise = np.convolve(rng.standard_normal(n), np.ones(6) / 6, mode="same") * np.linspace(1, 0, n) ** 2
    tone[:n] += 0.10 * noise
    attack, release = int(0.002 * sr), int(0.4 * sr)
    tone[:attack] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, attack))  # entrada redondeada, sin chasquido
    tone[-release:] *= np.linspace(1, 0, release)
    tone /= np.max(np.abs(tone))
    return tone.astype(np.float32)


class Synth:
    """Mezclador polifónico: cada nota es un buffer precalculado que se suma en el callback de audio.

    Para que no sature: volumen general con margen, cada cuerda apaga su nota anterior al volver a
    sonar, y las notas que hay que cortar se apagan en 30 ms en vez de cortarse en seco.
    """

    def __init__(self, audio: bool = True):
        self._bank: dict[float, tuple[np.ndarray, np.ndarray]] = {}  # frecuencia -> (nota, clic)
        self.load_scale()
        self.voices: list[list] = []  # [buffer, posición, ganancia, clave, muestras de apagado o None]
        self.lock = threading.Lock()
        self.stream = None
        self.underruns = 0  # veces que el audio no llegó a tiempo (se oye como un chasquido)
        self.tap: list[np.ndarray] | None = None  # si es una lista, copia de lo que suena (para grabar)
        if not audio:
            return
        if sd is None:
            print(f"Aviso: sin sonido (no se pudo cargar sounddevice: {SD_IMPORT_ERROR})")
            return
        try:
            self.stream = sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                          latency=AUDIO_LATENCY, callback=self._callback)
            self.stream.start()
        except Exception as exc:
            self.stream = None
            print(f"Aviso: sin sonido (no se pudo abrir la salida de audio: {exc})")

    def load_scale(self):
        """Prepara las notas de la escala activa (las ya calculadas se reutilizan)."""
        n = int(0.22 * SAMPLE_RATE)  # versión corta de cada nota: el «clic» al estirar una cuerda
        for i in range(len(SCALE)):
            freq = round(note_freq(i), 3)
            if freq not in self._bank:
                note = make_note(freq)
                self._bank[freq] = (note, (note[:n] * np.linspace(1, 0, n) ** 2).astype(np.float32))
        pairs = [self._bank[round(note_freq(i), 3)] for i in range(len(SCALE))]
        self.notes, self.ticks = [p[0] for p in pairs], [p[1] for p in pairs]

    def _callback(self, outdata, frames, time_info, status):
        if status and getattr(status, "output_underflow", False):
            self.underruns += 1
        mix = np.zeros(frames, dtype=np.float32)
        with self.lock:
            alive = []
            for v in self.voices:
                buf, pos, gain, _, release = v
                start = 0
                if pos < 0:  # nota programada: todavía le faltan -pos muestras para empezar
                    if release is not None:
                        continue  # se cortó antes de sonar
                    start = min(frames, -pos)
                    pos += start
                    if start == frames:
                        v[1] = pos
                        alive.append(v)
                        continue
                n = min(frames - start, len(buf) - pos)
                chunk = buf[pos:pos + n] * gain
                if release is not None:  # apagándose
                    m = min(n, release)
                    chunk[:m] *= np.linspace(release, release - m, m, endpoint=False, dtype=np.float32) / RELEASE
                    chunk[m:] = 0
                    v[4] = release = release - m
                mix[start:start + n] += chunk
                v[1] = pos + n
                if v[1] < len(buf) and release != 0:
                    alive.append(v)
            self.voices = alive
        out = np.tanh(mix * MASTER_GAIN)  # casi lineal a volumen normal; solo redondea los picos
        outdata[:, 0] = out
        tap = self.tap
        if tap is not None:
            tap.append(out)

    def _add(self, buf, gain, key, delay=0.0):
        with self.lock:
            sounding = [v for v in self.voices if v[4] is None]
            for v in sounding:
                if key is not None and v[3] == key:
                    v[4] = RELEASE  # la misma cuerda vuelve a sonar: su nota anterior se apaga
            if len(sounding) >= MAX_VOICES:
                sounding[0][4] = RELEASE
            self.voices.append([buf, -int(delay * SAMPLE_RATE), gain, key, None])

    def play(self, idx: int, gain: float = 0.5, key=None, delay: float = 0.0):
        """`delay`: segundos que tarda en empezar. Sirve para que un rasgueo suene cuerda a cuerda."""
        self._add(self.notes[idx], gain, key, delay)

    def tick(self, idx: int):
        self._add(self.ticks[idx], 0.10, "tick")

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()


# ================================================================ manos
def ensure_model(path: str = MODEL_PATH) -> str:
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print("Descargando el modelo de manos de MediaPipe (unos 8 MB, solo la primera vez)...")
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    tmp = path + ".part"
    try:
        with urllib.request.urlopen(MODEL_URL, context=ctx, timeout=60) as resp, open(tmp, "wb") as f:
            while chunk := resp.read(1 << 16):
                f.write(chunk)
        os.replace(tmp, path)
    except Exception as exc:
        if os.path.exists(tmp):
            os.remove(tmp)
        sys.exit(f"No pude descargar el modelo ({exc}).\nDescárgalo a mano con:\n"
                 f'  curl -L -o "{path}" {MODEL_URL}')
    return path


def hand_shape_points(world: np.ndarray, score: float, pts: np.ndarray) -> int:
    """Cuántas de las cinco condiciones de «forma de mano» cumple una detección (ver HAND_SCORE_MIN y siguientes).
    `world`: sus 21 puntos en 3D (metros). `pts`: sus 21 puntos en la imagen (píxeles)."""
    palm = float(np.linalg.norm(world[WRIST] - world[MIDDLE_MCP])) + 1e-9
    fingers = np.mean([sum(float(np.linalg.norm(world[a + i] - world[a + i + 1])) for i in range(3))
                       for a in (5, 9, 13, 17)])  # índice, corazón, anular y meñique, de nudillo a yema
    depth = float(np.ptp(world[:, 2])) / palm
    a, b = pts - pts[WRIST], world[:, :2] - world[WRIST, :2]  # la imagen frente al 3D visto de frente, a la misma escala
    scale = float((a * b).sum() / ((b * b).sum() + 1e-12))
    misfit = float(np.sqrt(((a - scale * b) ** 2).sum(axis=1).mean())) / (float(np.linalg.norm(pts[WRIST] - pts[MIDDLE_MCP])) + 1e-6)
    return (int(score >= HAND_SCORE_MIN) + int(fingers / palm >= HAND_FINGERS_MIN) + int(depth >= HAND_DEPTH_MIN)
            + int(misfit <= HAND_FIT_MAX) + int(HAND_PALM_CM[0] <= palm * 100 <= HAND_PALM_CM[1]))


def hand_shape_ok(world: np.ndarray, score: float, pts: np.ndarray) -> bool:
    return hand_shape_points(world, score, pts) >= HAND_POINTS_MIN


class HandTracker:
    def __init__(self, model_path: str, num_hands: int = 2):
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            # Algo por debajo de los valores normales de MediaPipe (0,5), para no perder una mano borrosa al
            # moverla rápido. Lo que eso cuela de más (duplicados, un hombro, un póster) se filtra en Harp.
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_ts = -1
        self.ratios: list[float] = []  # por cada mano del último frame: pinza medida en 3D
        self.scores: list[float] = []  # ... y lo seguro que está el modelo de si es izquierda o derecha (para la traza)
        self.world: list = []          # ... y sus 21 puntos en 3D, en metros
        self.shapes: list[int] = []    # ... y cuántas condiciones de «forma de mano» cumple, de 0 a 5 (hand_shape_points)

    def detect(self, frame_bgr, ts_ms: int) -> list[np.ndarray]:
        """Devuelve una lista de manos, cada una con sus 21 puntos en píxeles (21x2)."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(ts_ms), self.last_ts + 1)  # MediaPipe exige timestamps crecientes
        self.last_ts = ts
        result = self.landmarker.detect_for_video(image, ts)
        self.ratios, self.world = [], []
        for world in getattr(result, "hand_world_landmarks", None) or []:
            p = np.array([[lm.x, lm.y, lm.z] for lm in world])
            self.world.append(p)
            self.ratios.append(float(np.linalg.norm(p[THUMB_TIP] - p[INDEX_TIP])
                                     / (np.linalg.norm(p[WRIST] - p[MIDDLE_MCP]) + 1e-6)))
        if len(self.ratios) != len(result.hand_landmarks):
            self.ratios = []
        self.scores = [round(float(hd[0].score), 3) if hd else 0.0 for hd in (getattr(result, "handedness", None) or [])]
        hands = [np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32) for lms in result.hand_landmarks]
        self.shapes = ([hand_shape_points(wl, sc, pts) for wl, sc, pts in zip(self.world, self.scores, hands)]
                       if len(self.world) == len(self.scores) == len(hands) else [])
        return hands

    def close(self):
        self.landmarker.close()


@dataclass
class Hand:
    id: int
    pts: np.ndarray                      # 21x2 en píxeles (suavizado)
    prev_tips: np.ndarray | None = None  # yemas del frame anterior, para la velocidad
    recent: deque = field(default_factory=deque)  # (momento, velocidad de cada yema) de los últimos frames
    sides: dict = field(default_factory=dict)     # (dedo, cuerda) -> [lado de la cuerda en que está, último punto firme]
    armed: bool = False                           # False hasta el primer frame en que puede tocar
    seen_t: float = 0.0                           # última vez que se la vio
    gap: float = 0.0                              # tiempo entre las dos últimas veces que se la vio
    closed_frames: int = 0                        # frames seguidos leyendo los dedos juntos...
    open_frames: int = 0                          # ... o separados
    muted: bool = False                           # pinza cerrada de verdad: esta mano no toca
    wide_t: float | None = None                   # desde cuándo tiene los dedos claramente separados
    smooth: OneEuro | None = None                 # suavizado de sus 21 puntos
    raw: np.ndarray | None = None                 # los 21 puntos tal como salieron de la detección (para la traza)
    seen_frames: int = 1                          # frames seguidos que lleva viéndose
    confirmed: bool = False                       # ya se ha visto lo bastante como para fiarse de que es una mano
    active: bool = False                          # tiene forma de mano de verdad (ver HAND_FINGERS_MIN)
    votes: deque = field(default_factory=lambda: deque(maxlen=HAND_VOTES))  # puntos de forma (0-5) de los últimos frames

    @property
    def usable(self) -> bool:
        """Se dibuja, toca y hace pinzas solo si está confirmada y activa."""
        return self.confirmed and self.active
    r2: float = 9.0                               # última separación pulgar-índice medida en la imagen...
    r3: float | None = None                       # ... y en 3D (para la tecla D)
    draw_t: float | None = None                   # desde cuándo tiene la pinza bien cerrada (para dibujar)
    ratio3d: float | None = None                  # separación pulgar-índice medida en 3D (None si no se sabe)
    visible: bool = True
    missing: int = 0
    pinching: bool = False
    pinch_point: np.ndarray | None = None


@dataclass
class HarpString:
    a: np.ndarray
    b: np.ndarray
    note: int
    born: float
    pluck_t: float = -100.0
    pluck_amp: float = 0.0
    uid: int = field(default_factory=itertools.count().__next__)
    preset: bool = False  # True si la colocó la tecla G (una por nota de la escala)


@dataclass
class Grab:
    """Una cuerda que se está estirando entre dos pinzas."""
    a: int  # id de mano
    b: int
    pa: np.ndarray
    pb: np.ndarray
    note: int | None = None
    t0: float = 0.0      # cuándo empezó
    t_last: float = 0.0  # último momento con las dos pinzas cerradas
    tick_t: float = -1.0  # último «clic» que sonó al estirarla


# ================================================================ chispas
class Sparks:
    """Rayitas de luz que saltan de la cuerda al tocarla y caen despacio."""

    def __init__(self):
        self.rng = np.random.default_rng()
        self.pos = np.zeros((0, 2))
        self.vel = np.zeros((0, 2))
        self.life = np.zeros(0)
        self.max_life = np.zeros(0)
        self.col = np.zeros((0, 3))

    def emit_along(self, u0, a, b, color, strength, sc):
        """Salen de toda la cuerda, más cerca del punto tocado (u0, de 0 a 1), hacia los dos lados."""
        rng = self.rng
        d = b - a
        length = float(np.linalg.norm(d)) + 1e-6
        t = d / length
        n = np.array([-t[1], t[0]])
        count = int((26 + 30 * min(strength, 2.0)) * (0.6 + length / (640 * sc)))
        u = np.where(rng.random(count) < 0.6, rng.normal(u0, 0.16, count), rng.random(count)).clip(0, 1)
        side = rng.uniform(-1, 1, count)
        speed = rng.uniform(40, 300, count) * sc * (0.6 + 0.4 * min(strength, 2.0))
        vel = n[None] * (side * speed)[:, None] + t[None] * rng.uniform(-110, 110, count)[:, None] * sc
        life = rng.uniform(0.35, 1.2, count)
        col = np.asarray(color) * 0.35 + np.array((205.0, 245.0, 255.0)) * 0.65  # blanco cálido teñido de la nota
        self.pos = np.vstack([self.pos, a + u[:, None] * d])[-MAX_SPARKS:]
        self.vel = np.vstack([self.vel, vel])[-MAX_SPARKS:]
        self.life = np.concatenate([self.life, life])[-MAX_SPARKS:]
        self.max_life = np.concatenate([self.max_life, life])[-MAX_SPARKS:]
        self.col = np.vstack([self.col, np.tile(col, (count, 1))])[-MAX_SPARKS:]

    def update(self, dt, sc=1.0):
        if not len(self.life):
            return
        self.vel *= max(0.0, 1 - 1.4 * dt)   # el aire las frena
        self.vel[:, 1] += 150 * sc * dt      # y caen un poco
        self.pos += self.vel * dt
        self.life -= dt
        keep = self.life > 0
        self.pos, self.vel, self.col = self.pos[keep], self.vel[keep], self.col[keep]
        self.life, self.max_life = self.life[keep], self.max_life[keep]

    def draw(self, img, scale, core, sc):
        if not len(self.life):
            return
        ratio = np.clip(self.life / self.max_life, 0, 1)
        speed = np.linalg.norm(self.vel, axis=1, keepdims=True) + 1e-6
        tail = self.vel / speed * np.clip(speed * 0.035, 4 * sc, 13 * sc)  # rayita en la dirección del movimiento
        segs = np.round(np.stack([self.pos, self.pos - tail], axis=1) * scale * 16).astype(np.int32)
        fade = np.minimum(1.0, ratio * 2.5)[:, None]
        cols = (self.col * 0.3 + 255 * 0.7 if core else self.col * 0.55) * fade
        thick = max(1, int(round((1.8 if core else 2.2) * sc * scale)))
        for seg, c in zip(segs, cols):
            cv2.line(img, tuple(seg[0]), tuple(seg[1]), bgr(c), thick, cv2.LINE_AA, shift=4)


# ================================================================ el arpa
class Harp:
    def __init__(self, width: int, height: int, synth: Synth):
        self.W, self.H = width, height
        self.sc = width / 1280
        self.synth = synth
        self.hands: list[Hand] = []
        self.strings: list[HarpString] = []
        self.grabs: list[Grab] = []
        self.sparks = Sparks()
        self.show_help = True
        self.show_debug = False  # tecla D: datos de la pinza junto a cada mano
        self.scale_name = next(k for k, v in SCALES.items() if v == SCALE)
        self.melodies: list[dict] = []    # las del modo guía
        self.guide: dict | None = None    # la melodía que se está siguiendo
        self.guide_pos = 0                # por qué nota va
        self.user_plucks = 0
        self.lost_moving = 0   # veces que se perdió una mano que iba rápido...
        self.recovered = 0     # ...y veces que volvió a tiempo de cubrir el hueco
        self.muted_crossings = 0  # cuerdas cruzadas sin sonar por llevar pulgar e índice juntos
        self.dropped = 0          # detecciones descartadas por duplicadas o diminutas
        self.unconfirmed = 0      # manos que desaparecieron antes de confirmarse (fantasmas)
        self.asleep = 0           # «manos» que nunca tuvieron forma de mano (un hombro, un póster...)
        self.toast: tuple[str, float] | None = None
        self._next_id = 0

    # ------------------------------------------------ lógica
    def update(self, detections: list[np.ndarray], now: float, dt: float, ratios: list[float] | None = None,
               shapes: list[int] | None = None):
        """`ratios` y `shapes`: opcionales, de HandTracker. La separación pulgar-índice de cada mano medida en
        3D y cuántas condiciones de «forma de mano» cumple cada detección (0 a 5)."""
        if ratios is not None and len(ratios) != len(detections):
            ratios = None
        if shapes is not None and len(shapes) != len(detections):
            shapes = None
        detections, ratios, shapes = self._clean_detections(detections, ratios, shapes)
        self._track_hands(detections, now, ratios, shapes)
        self._update_pinches(now)
        self._update_grabs(now)
        self._detect_plucks(now, dt)
        self.sparks.update(dt, self.sc)

    def clear(self):
        self.strings.clear()

    def set_scale(self, name: str):
        """Cambia de escala. Tus cuerdas se quedan donde están y toman la nota que les toca por su longitud."""
        set_scale(name)
        self.scale_name = name
        self.synth.load_scale()
        had_preset = any(s.preset for s in self.strings)
        self.strings = [s for s in self.strings if not s.preset]
        for s in self.strings:
            s.note = self.note_for(s.a, s.b)
        if had_preset:
            self.toggle_preset(0.0)

    def set_guide(self, melody: dict | None, now: float):
        """Modo guía: la cuerda de la siguiente nota de la melodía se ilumina, y al tocarla pasa a la siguiente."""
        self.guide, self.guide_pos = melody, 0
        if melody is None:
            return
        if melody["scale"] != self.scale_name:
            self.set_scale(melody["scale"])
        # solo las cuerdas de las notas que usa la melodía: menos cuerdas, más hueco entre ellas
        self.strings = [s for s in self.strings if not s.preset]
        self.toggle_preset(now, only=sorted(set(melody["notes"])))

    def toggle_preset(self, now: float, only: list[int] | None = None):
        """Pone (o quita) una cuerda vertical por cada nota de la escala, como un arpa: la más grave
        a la izquierda y la más larga. Entre cuerda y cuerda hay hueco para cruzar solo la que quieres,
        y por debajo se puede pasar de una a otra sin tocar ninguna. Con `only`, solo esas notas."""
        if any(s.preset for s in self.strings):
            self.strings = [s for s in self.strings if not s.preset]
            return
        n = len(SCALE)
        wanted = list(range(n)) if only is None else only
        made = []
        for slot, i in enumerate(wanted):
            x = self.W * (slot + 1) / (len(wanted) + 1)
            top = 0.10 * self.H
            length = (0.25 + 0.50 * (1 - i / max(1, n - 1))) * self.H
            made.append(HarpString(np.array([x, top], np.float32), np.array([x, top + length], np.float32),
                                   i, born=now, preset=True))
        self.strings = made + self.strings

    def undo(self):
        if self.strings:
            self.strings.pop()

    def notify(self, text: str, now: float, secs: float = 1.6):
        self.toast = (text, now + secs)

    def note_for(self, pa, pb, current: int | None = -1) -> int | None:
        """La nota que le toca a una cuerda por su longitud (None si es demasiado corta).

        Con `current` (la nota que tiene ahora la cuerda que se está estirando) la nota solo cambia
        cuando la longitud se aleja con claridad: así, justo en la frontera entre dos notas, el
        temblor de las manos no la hace saltar de una a otra sin parar.
        """
        r = float(np.linalg.norm(pb - pa)) / self.W
        if r < MIN_LEN * (1.06 if current is None else 0.94 if current != -1 else 1.0):
            return None
        t = min(1.0, max(0.0, (r - MIN_LEN) / (MAX_LEN - MIN_LEN)))
        x = (1 - t) * (len(SCALE) - 1)
        if current is not None and current >= 0 and abs(x - current) < 0.7:
            return current
        return int(round(x))

    def _clean_detections(self, detections, ratios, shapes=None):
        """Quita las detecciones diminutas y las duplicadas (la misma mano detectada dos veces).

        De dos detecciones casi encima se queda la que continúa una mano que ya se venía siguiendo.
        """
        known = [h.pts[WRIST] for h in self.hands if h.usable]

        def novelty(d):  # distancia a la mano conocida más cercana: cuanto menor, más «la de siempre»
            return min((float(np.linalg.norm(d[WRIST] - w)) for w in known), default=0.0)

        kept: list[int] = []
        for di in sorted(range(len(detections)), key=lambda i: novelty(detections[i])):
            d = detections[di]
            size = float(np.linalg.norm(d[WRIST] - d[MIDDLE_MCP]))
            if size < MIN_HAND_SIZE * self.W:
                self.dropped += 1
                continue
            if any(float(np.linalg.norm(d[WRIST] - detections[k][WRIST]))
                   < DUPLICATE_DIST * max(size, float(np.linalg.norm(detections[k][WRIST] - detections[k][MIDDLE_MCP])))
                   for k in kept):
                self.dropped += 1
                continue
            kept.append(di)
        kept.sort()
        return ([detections[i] for i in kept], [ratios[i] for i in kept] if ratios is not None else None,
                [shapes[i] for i in kept] if shapes is not None else None)

    def _track_hands(self, detections, now, ratios=None, shapes=None):
        """Empareja las manos detectadas con las del frame anterior (por la muñeca).

        Una mano que va rápido sale borrosa y MediaPipe la pierde unos frames. Si vuelve a tiempo
        sigue siendo la misma, y su recorrido salta en línea recta de donde se perdió a donde reaparece.
        """
        pairs = sorted((float(np.linalg.norm(h.pts[WRIST] - d[WRIST])), hi, di)
                       for hi, h in enumerate(self.hands) for di, d in enumerate(detections))
        used_h, used_d = set(), set()
        for dist, hi, di in pairs:
            h = self.hands[hi]
            limit = min(MATCH_DIST_MAX, MATCH_DIST * (1 + h.missing)) * self.W
            if hi in used_h or di in used_d or dist > limit:
                continue
            used_h.add(hi)
            used_d.add(di)
            h.prev_tips = h.pts[TIPS].copy()
            h.gap, h.seen_t = now - h.seen_t, now
            if h.smooth is None:
                h.smooth = OneEuro(SMOOTH_MIN_CUTOFF, SMOOTH_BETA, self.W, SMOOTH_FLOOR)
                h.smooth.reset(h.pts)
            if h.missing:  # vuelve tras perderse: salta a donde está ahora, sin arrastrar la posición vieja
                self.recovered += 1
                h.pts = h.smooth.reset(detections[di]).copy()
            else:
                h.pts = h.smooth(detections[di], h.gap).copy()
            h.visible, h.missing = True, 0
            h.seen_frames += 1
            h.confirmed = h.confirmed or h.seen_frames >= HAND_CONFIRM
            # ¿tiene forma de mano? Se mira con los últimos frames: entrar pide buena forma; salir, forma claramente mala
            h.votes.append(5 if shapes is None else int(shapes[di]))
            recent = list(h.votes)[-10:]
            enough = len(recent) >= 6 or shapes is None  # seis frames (0,2 s) antes de fiarse: dos buenos por suerte no bastan
            if not h.active and enough and np.mean([v >= HAND_POINTS_MIN for v in recent]) >= HAND_VOTES_ON:
                h.active = True
            elif h.active and len(h.votes) >= 10 and float(np.mean(h.votes)) < HAND_POINTS_OFF:
                h.active = False
            h.raw = detections[di]
            h.ratio3d = ratios[di] if ratios else None
        for hi, h in enumerate(self.hands):
            if hi not in used_h:
                if h.visible and h.recent and float(np.max(h.recent[-1][1])) > 0.5:
                    self.lost_moving += 1
                h.visible = False
                h.missing += 1
                h.seen_frames = 0
                if not h.confirmed:  # no llegó a confirmarse: era un fantasma, se olvida al momento
                    h.missing = 10 ** 6
                    self.unconfirmed += 1
        for di, d in enumerate(detections):
            if di not in used_d:
                hand = Hand(self._next_id, d.copy(), seen_t=now, raw=d, confirmed=HAND_CONFIRM <= 1,
                            active=shapes is None, ratio3d=ratios[di] if ratios else None)
                hand.votes.append(5 if shapes is None else int(shapes[di]))
                self.hands.append(hand)
                self._next_id += 1
        holding = {i for g in self.grabs for i in (g.a, g.b)}  # a las manos que sujetan una cuerda se las espera más
        keep = [h for h in self.hands if h.missing <= (HOLD_MISSING if h.id in holding else MAX_HAND_MISSING)]
        self.asleep += sum(1 for h in self.hands if h not in keep and h.confirmed and not h.active and len(h.votes) >= 6)
        self.hands = keep

    def _pinch_reading(self, h: Hand) -> tuple[bool, bool]:
        """¿Se tocan el pulgar y el índice? Devuelve (seguro que sí, seguro que no).

        Manda la separación de las yemas en la imagen, en tamaños de mano (el mayor entre el largo y el
        ancho de la palma, para que una mano de canto no parezca más pequeña de lo que es). La medida en
        3D es demasiado ruidosa para decidir sola: solo descarta la pinza cuando ve los dedos muy
        separados, y la confirma cuando los ve muy juntos y la imagen no lo contradice.
        """
        p = h.pts
        size = max(float(np.linalg.norm(p[WRIST] - p[MIDDLE_MCP])),
                   1.25 * float(np.linalg.norm(p[INDEX_MCP] - p[PINKY_MCP]))) + 1e-6
        h.r2, h.r3 = float(np.linalg.norm(p[THUMB_TIP] - p[INDEX_TIP])) / size, h.ratio3d
        if h.r3 is None:
            return h.r2 < PINCH_ON, h.r2 > PINCH_OFF
        closed = (h.r2 < PINCH_ON and h.r3 < PINCH_3D_OPEN) or (h.r3 < PINCH_ON and h.r2 < PINCH_OFF + 0.07)
        return closed, not closed and (h.r2 > PINCH_OFF or h.r3 > PINCH_3D_OPEN + 0.1)

    def _update_pinches(self, now):
        for h in self.hands:
            if not h.visible or not h.usable:
                continue
            closed, opened = self._pinch_reading(h)
            h.closed_frames = h.closed_frames + 1 if closed else 0
            h.open_frames = h.open_frames + 1 if opened else 0
            # silencio: hacen falta dos lecturas seguidas para entrar (salvo pinza clarísima) y dos para salir.
            # En la sesión real, eso quita casi todos los silencios y sonidos de un solo frame por mala lectura.
            if closed and (h.closed_frames >= 2 or h.r2 < PINCH_SURE):
                h.muted = True
            elif opened and h.open_frames >= 2:
                h.muted = False
            # sujetar una cuerda: solo se suelta con los dedos claramente separados, en la imagen y en 3D,
            # durante un momento seguido. Una lectura mala mientras estiras no la suelta.
            wide = h.r2 > HOLD_OPEN and (h.r3 is None or h.r3 > HOLD_OPEN + 0.05)
            h.wide_t = None if not wide else now if h.wide_t is None else h.wide_t
            if closed:
                h.pinching = True
            elif h.wide_t is not None and now - h.wide_t >= HOLD_RELEASE:
                h.pinching = False
            if closed:  # solo con los dedos juntos: al abrirlos, el extremo de la cuerda no se va detrás del pulgar
                h.pinch_point = (h.pts[THUMB_TIP] + h.pts[INDEX_TIP]) / 2
            # pinza «de dibujar»: dentro de la imagen. Dura hasta que la pinza se abre.
            x, y = (h.pts[THUMB_TIP] + h.pts[INDEX_TIP]) / 2
            mx, my = DRAW_MARGIN * self.W, DRAW_MARGIN * self.H
            if not h.pinching:
                h.draw_t = None
            elif h.draw_t is None and closed and mx < x < self.W - mx and my < y < self.H - my:
                h.draw_t = now

    def _update_grabs(self, now):
        by_id = {h.id: h for h in self.hands}
        for g in list(self.grabs):
            ha, hb = by_id.get(g.a), by_id.get(g.b)
            if ha and hb and ha.pinching and hb.pinching:
                g.pa, g.pb = ha.pinch_point.copy(), hb.pinch_point.copy()
                if ha.closed_frames and hb.closed_frames:
                    g.t_last = now
                note = self.note_for(g.pa, g.pb, current=g.note)
                if note is not None and note != g.note and now - g.t0 >= DRAW_HOLD and now - g.tick_t > 0.08:
                    self.synth.tick(note)  # «clic» suave al pasar por cada nota mientras estiras
                    g.tick_t = now
                g.note = note
            else:  # se soltó una pinza: la cuerda se queda donde estaba, si la pinza fue deliberada
                self.grabs.remove(g)
                if g.t_last - g.t0 >= DRAW_HOLD:
                    self._create_string(g.pa, g.pb, now, g.note)
        busy = {i for g in self.grabs for i in (g.a, g.b)}
        # una cuerda nueva empieza en cuanto las dos pinzas están bien cerradas. Con la guía activa no se dibuja.
        free = [h for h in self.hands if h.visible and h.pinching and h.id not in busy and not self.guide
                and h.draw_t is not None]
        while len(free) >= 2:
            ha, hb = free[0], free[1]
            self.grabs.append(Grab(ha.id, hb.id, ha.pinch_point.copy(), hb.pinch_point.copy(), t0=now, t_last=now))
            free = free[2:]

    def _create_string(self, pa, pb, now, note=-1):
        if note == -1:
            note = self.note_for(pa, pb)
        if note is None:
            return
        s = HarpString(pa.copy(), pb.copy(), note, born=now)
        self.strings.append(s)
        if len(self.strings) > MAX_STRINGS:
            self.strings.pop(0)
        self._pluck(s, 0.5, 0.6, now)

    def _detect_plucks(self, now, dt):
        """Una sola regla: cada vez que la yema del índice cruza una cuerda, esa cuerda suena una vez.

          * Vale en los dos sentidos y a cualquier velocidad. Más rápido = más fuerte.
          * Cruzar varias cuerdas las hace sonar todas, en el orden en que se cruzan (rasgueo).
          * Rodear una cuerda por un extremo no la toca. Quedarse parado encima, tampoco.
          * Si la cámara pierde la mano un momento, al volver cuentan las cuerdas que cruzó entre medias.

        No suenan las dos manos que están sujetando una cuerda nueva ni, con PINCH_MUTES, una mano con el
        pulgar pegado al índice: así se pasa por encima de las cuerdas en silencio. El dedo se sigue
        igualmente, de modo que al separar los dedos la mano toca desde el siguiente cruce.
        """
        if dt <= 0:
            return
        grabbing = {i for g in self.grabs for i in (g.a, g.b)}
        alive = {s.uid for s in self.strings}
        margin = CROSS_MARGIN * self.W
        for h in self.hands:
            if not h.visible or not h.usable:
                continue  # perdida un momento (se queda como estaba, por si vuelve) o aún sin confirmar
            muted = PINCH_MUTES and h.muted
            if not self.strings:
                h.recent.clear()
                h.sides.clear()
                h.armed = False
                continue
            tips = h.pts[TIPS]
            fresh = h.prev_tips is None or not h.armed  # primer frame en que esta mano puede tocar
            h.armed = True
            elapsed = max(h.gap, 1e-3)  # más de un frame si la mano se perdió un momento
            if fresh:
                h.recent.clear()
                h.sides.clear()
                peaks = np.zeros(len(TIPS))
            else:
                h.recent.append((now, np.linalg.norm(tips - h.prev_tips, axis=1) / elapsed / self.W))
                while now - h.recent[0][0] > max(SPEED_WINDOW, elapsed):
                    h.recent.popleft()
                peaks = np.max([sp for _, sp in h.recent], axis=0)
                for key in [key for key in h.sides if key[1] not in alive]:
                    del h.sides[key]
            hits = []
            for k in PLUCK_FINGERS:
                p = tips[k]
                for s in self.strings:
                    d = s.b - s.a
                    # distancia con signo de la yema a la recta de la cuerda: el signo dice de qué lado está
                    dist = float(d[0] * (p[1] - s.a[1]) - d[1] * (p[0] - s.a[0])) / (float(np.linalg.norm(d)) + 1e-6)
                    side = 1 if dist > margin else -1 if dist < -margin else 0
                    state = h.sides.get((k, s.uid))
                    if state is None:
                        h.sides[(k, s.uid)] = [side, p.copy()]  # cuerda nueva para este dedo: solo apuntamos dónde está
                        continue
                    if side == 0:
                        continue  # justo encima de la cuerda: todavía no ha pasado al otro lado
                    old_side, anchor = state
                    state[0], state[1] = side, p.copy()
                    if old_side == side or old_side == 0:
                        continue
                    hit = segment_cross(anchor, p, s.a, s.b)
                    if hit is None:
                        continue  # cambió de lado rodeando la cuerda por un extremo
                    t, u = hit
                    if 0.02 < u < 0.98 and now - s.born >= NEW_STRING_GRACE:
                        hits.append((t, s, u, float(peaks[k])))
            if not hits:
                continue
            if muted or h.id in grabbing:  # cruza cuerdas, pero en silencio
                self.muted_crossings += len(hits) if muted else 0
                continue
            hits.sort(key=lambda hit: hit[0])
            spread = min(elapsed, STRUM_SPREAD)
            for t, s, u, peak in hits:
                self._pluck(s, u, peak, now, delay=(t - hits[0][0]) * spread)
                self.user_plucks += 1
                if self.guide and s.note == self.guide["notes"][self.guide_pos]:
                    self.guide_pos = (self.guide_pos + 1) % len(self.guide["notes"])
                    if self.guide_pos == 0:
                        self.notify("Melodía completa. Empieza otra vez", now, 2.5)

    def _pluck(self, s: HarpString, u: float, strength: float, now: float, delay: float = 0.0):
        s.pluck_t = now
        s.pluck_amp = float(np.clip(7 + 7 * strength, 7, 20)) * self.sc
        self.synth.play(s.note, float(np.clip(0.26 + 0.22 * strength, 0.26, 0.6)), key=s.uid, delay=delay)
        self.sparks.emit_along(u, s.a, s.b, np.array(note_color(s.note)), strength, self.sc)

    # ------------------------------------------------ dibujo
    def _add_string(self, glow, sharp, caps, a, b, note, now, pluck_t=-100.0, amp=0.0):
        """Pinta la luz de una cuerda en `glow` y apunta sus trazos finos en `sharp` y sus extremos en `caps`.

        En reposo es una línea fina con marcas, como una regla. Al tocarla se abre en varias hebras
        que vibran (cada una en un modo distinto) y brilla con el color de su nota.
        """
        sc = self.sc
        d = b - a
        length = float(np.linalg.norm(d)) + 1e-6
        n = np.array([-d[1], d[0]]) / length
        if n[1] > 0:
            n = -n  # las marcas, siempre hacia arriba
        if note is None:  # demasiado corta para ser una cuerda
            soft = vivid = np.array((150.0, 150.0, 150.0))
        else:
            soft, vivid = np.array(note_color(note, 0.28)), np.array(note_color(note, 0.75))
        age = now - pluck_t
        env = amp * math.exp(-age * 2.6)
        flash = math.exp(-age * 4.0)
        line = np.stack([a, b])
        swing = 0.0
        if env >= 0.4:
            u = np.linspace(0, 1, 40)[:, None]
            fv = 5 + 0.5 * note  # las agudas vibran más rápido
            strands = np.stack([a + u * d + n * (env * rel * np.sin(np.pi * mode * u)
                                                   * math.cos(2 * math.pi * fv * mult * age + phase))
                                for mode, rel, mult, phase in STRANDS])
            draw_polys(glow, strands * 0.5, vivid * (0.22 + 0.33 * flash), (1 + 1.5 * flash) * sc)
            sharp.append((strands, vivid * 0.2 + 255 * 0.8, 1.3 * sc))
            _, rel, mult, phase = STRANDS[0]
            swing = env * rel * math.cos(2 * math.pi * fv * mult * age + phase)
        draw_polys(glow, line * 0.5, vivid * (0.2 + 0.3 * flash), (1 + flash) * sc)
        sharp.append((line, soft * (1 - 0.5 * flash) + 255 * 0.5 * flash, 2 * sc))

        count = max(3, int(round(length / (TICK_SPACING * self.W))))
        uu = (np.arange(1, count) / count)[:, None]
        base = a + uu * d + n * (swing * np.sin(np.pi * uu))  # las marcas se mueven con la primera hebra
        tall = np.where(np.arange(1, count) * 2 == count, 15.0, 9.0)[:, None] * sc
        sharp.append((np.stack([base, base + n * tall], axis=1), soft * 0.92, 1.3 * sc))
        ends = np.stack([np.stack([p - n * 9 * sc, p + n * 9 * sc]) for p in (a, b)])
        sharp.append((ends, soft, 2 * sc))
        caps.extend((p, soft) for p in (a, b))

    def render(self, frame, now: float):
        """La imagen «limpia»: vídeo, manos, cuerdas y chispas. Es lo que se graba y se captura."""
        H, W = frame.shape[:2]
        sc = self.sc
        out = cv2.convertScaleAbs(frame, alpha=VIDEO_DIM)      # vídeo un poco oscurecido de fondo
        glow = np.zeros((H // 2, W // 2, 3), np.uint8)         # capa de luz (a media resolución)
        sharp, caps = [], []

        # manos: esqueleto verde con las articulaciones en rojo y un aro en las dos yemas de la pinza
        for h in self.hands:
            if not h.usable or (not h.visible and h.missing > GHOST_FRAMES):
                continue
            # una mano que la cámara pierde un instante se sigue viendo, atenuada, en vez de parpadear
            fade = 1.0 if h.visible else 0.75 - 0.12 * h.missing
            bones = np.stack([np.stack([h.pts[i], h.pts[j]]) for i, j in HAND_CONNECTIONS])
            quiet = h.muted and PINCH_MUTES  # mano «levantada»: se ve en naranja y no toca
            draw_polys(out, bones, np.array(PINCH_ORANGE if quiet else HAND_GREEN) * fade, 3.5 * sc)
            for p in h.pts:
                cv2.circle(out, ip(p), max(2, int(round(5 * sc))), bgr(np.array(HAND_RED) * fade), -1, cv2.LINE_AA)
            ring = bgr(np.array(PINCH_ORANGE if h.muted else (255, 255, 255)) * fade)
            for k in (THUMB_TIP, INDEX_TIP):  # las dos yemas de la pinza; el índice es además el que toca
                cv2.circle(out, ip(h.pts[k]), int(round(9 * sc)), ring, max(1, int(round(2 * sc))), cv2.LINE_AA)

        for s in self.strings:
            self._add_string(glow, sharp, caps, s.a, s.b, s.note, now, s.pluck_t, s.pluck_amp)
        for g in self.grabs:
            self._add_string(glow, sharp, caps, g.pa, g.pb, g.note, now)

        self.sparks.draw(glow, 0.5, core=False, sc=sc)

        # bloom: dos desenfoques sumados dan un halo suave alrededor de las líneas
        small = cv2.GaussianBlur(glow, (0, 0), 2.5 * sc)
        quarter = cv2.resize(glow, (W // 4, H // 4), interpolation=cv2.INTER_AREA)  # el halo ancho no necesita detalle
        wide = cv2.resize(cv2.GaussianBlur(quarter, (0, 0), 4.5 * sc), (W // 2, H // 2), interpolation=cv2.INTER_LINEAR)
        bloom = cv2.add(cv2.addWeighted(small, 1.2, wide, 1.6, 0), glow)
        out = cv2.add(out, cv2.resize(bloom, (W, H), interpolation=cv2.INTER_LINEAR))

        for polys, col, thick in sharp:
            draw_polys(out, polys, col, thick)
        for p, col in caps:
            cv2.circle(out, ip(p), max(2, int(round(6 * sc))), bgr(col), max(1, int(round(1.6 * sc))), cv2.LINE_AA)
        if len(self.sparks.life):  # las chispas se suman como luz: al apagarse no dejan marca oscura
            light = np.zeros_like(out)
            self.sparks.draw(light, 1.0, core=True, sc=sc)
            out = cv2.add(out, light)
        return out

    def draw_hud(self, out, now, fps, rec: tuple[str, float] | None = None):
        """Textos de ayuda e indicador de grabación. Solo se ven en pantalla, no en el vídeo."""
        H, W = out.shape[:2]
        sc = self.sc
        visible = sum(h.visible for h in self.hands)
        hint = None
        if not self.strings and not self.grabs:
            if visible == 0:
                hint = "Muestra las dos manos a la cámara"
            elif visible == 1:
                hint = "Ahora la otra mano"
            else:
                hint = "Junta bien pulgar e índice en las dos manos y sepáralas"
        elif self.strings and self.user_plucks == 0 and not self.grabs:
            hint = "Cruza la cuerda con el dedo índice"
        for g in self.grabs:  # nota de la cuerda que se está estirando
            text = SCALE[g.note][0] if g.note is not None else "corta"
            put_text(out, text, ip((g.pa + g.pb) / 2 + np.array([0, -30 * sc])), 0.6 * sc, (255, 255, 255), 1, center=True)

        if self.guide and sum(1 for h in self.hands if h.visible and h.usable and h.pinching) >= 2:
            put_text(out, "Con la guía activa no se dibujan cuerdas: pulsa M para quitarla", (W / 2, H * 0.2),
                     0.7 * sc, (255, 255, 255), max(1, int(2 * sc)), center=True)

        if self.show_debug:  # tecla D: lo que mide el arpa en cada mano, para ajustar la pinza
            for h in self.hands:
                if h.visible:
                    r3 = "--" if h.r3 is None else f"{h.r3:.2f}"
                    state = "SILENCIO" if h.muted else "toca"
                    put_text(out, f"imagen {h.r2:.2f}   3D {r3}   {state}", ip(h.pts[WRIST] + np.array([0, 34 * sc])),
                             0.6 * sc, (255, 255, 255), max(1, int(2 * sc)), center=True)

        if self.guide:  # modo guía: la cuerda que toca ahora, resaltada y con sus extremos marcados
            notes = self.guide["notes"]
            target = notes[self.guide_pos]
            pulse = 0.5 + 0.5 * math.sin(now * 7)
            marked = [s for s in self.strings if s.note == target]
            for s in marked:
                draw_polys(out, np.stack([s.a, s.b]), np.array(note_color(target, 0.45)) * 0.4 + 255 * 0.6, (5 + 4 * pulse) * sc)
                for p in (s.a, s.b):
                    cv2.circle(out, ip(p), int(round((11 + 5 * pulse) * sc)), (255, 255, 255),
                               max(1, int(round(2 * sc))), cv2.LINE_AA)
            name = SCALE[target][0]
            text = (f"{self.guide['title']}   ·   nota {self.guide_pos + 1} de {len(notes)}   ·   ahora: {name}" if marked
                    else f"{self.guide['title']}   ·   no hay ninguna cuerda {name}: pulsa G")
            put_text(out, text, (W / 2, H * 0.05), 0.6 * sc, (255, 255, 255), max(1, int(2 * sc)), center=True)

        if self.show_help:  # el nombre de la nota, bajo el extremo inferior de cada cuerda
            for s in self.strings:
                low = s.a if s.a[1] > s.b[1] else s.b
                put_text(out, SCALE[s.note][0], ip(low + np.array([0, 22 * sc])), 0.45 * sc,
                         np.array(note_color(s.note, 0.3)), 1, center=True)

        if hint and self.show_help:  # con la ayuda oculta (H) no sale ningún texto de instrucciones
            put_text(out, hint, (W / 2, H * 0.12), 0.85 * sc, (255, 255, 255), max(1, int(2 * sc)), center=True)

        if self.toast and now < self.toast[1]:
            put_text(out, self.toast[0], (W / 2, H * 0.2), 0.7 * sc, (255, 255, 255), 1, center=True)

        if self.show_help:
            bar = int(58 * sc)
            out[H - bar:] = (out[H - bar:] * 0.35).astype(np.uint8)
            put_text(out, "Pinza firme con las dos manos y sepáralas: nueva cuerda (más larga = más grave)"
                     "   ·   Cruza una cuerda con el índice: suena   ·   Pulgar e índice juntos: no toca",
                     (int(16 * sc), H - int(34 * sc)), 0.45 * sc)
            put_text(out, "C borrar  ·  Z deshacer  ·  E escala  ·  G cuerdas de la escala  ·  M guía  ·  R grabar vídeo"
                     "  ·  S captura  ·  F pantalla completa  ·  H ocultar ayuda  ·  Q salir",
                     (int(16 * sc), H - int(12 * sc)), 0.45 * sc, (170, 170, 170))
            n = len(self.strings)
            info = f"escala {SCALE_LABELS[self.scale_name]}   {n} cuerda{'' if n == 1 else 's'}   {fps:4.0f} fps"
            (tw, _), _ = cv2.getTextSize(_ascii(info) if _CV2_ASCII_ONLY else info, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * sc, 1)
            put_text(out, info, (W - tw - int(16 * sc), int(28 * sc)), 0.45 * sc, (170, 170, 170))

        if rec is None:
            return
        state, secs = rec
        if state == "countdown":
            put_text(out, "Grabando en", (W / 2, H * 0.36), 0.8 * sc, (255, 255, 255), max(1, int(2 * sc)), center=True)
            put_text(out, str(max(1, math.ceil(secs))), (W / 2, H * 0.5), 5 * sc, (255, 255, 255),
                     max(2, int(8 * sc)), center=True)
        elif state == "rec":
            if int(secs * 2) % 2 == 0:  # punto rojo que parpadea
                cv2.circle(out, (int(28 * sc), int(26 * sc)), max(3, int(8 * sc)), (40, 40, 235), -1, cv2.LINE_AA)
            put_text(out, f"REC {int(secs) // 60}:{int(secs) % 60:02d}   R para parar", (int(46 * sc), int(33 * sc)),
                     0.6 * sc, (255, 255, 255), max(1, int(2 * sc)))
        elif state == "saving":
            put_text(out, "Guardando el vídeo...", (int(18 * sc), int(33 * sc)), 0.6 * sc, (255, 255, 255),
                     max(1, int(2 * sc)))


# ================================================================ grabación
def find_ffmpeg() -> str | None:
    """ffmpeg del sistema si lo hay; si no, el que trae el paquete imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class Recorder:
    """Graba la imagen limpia y el sonido del arpa en un .mp4 (H.264 + AAC) usando ffmpeg.

    El vídeo se va codificando mientras tocas (los frames viajan por una cola a otro hilo, así
    el arpa no se frena). El sonido se copia tal cual sale del sintetizador y se une al parar.
    """

    def __init__(self, ffmpeg: str, width: int, height: int, synth: Synth, fps: int = REC_FPS):
        self.ffmpeg, self.W, self.H, self.synth, self.fps = ffmpeg, width, height, synth, fps
        self.active = False
        self.t0 = 0.0
        self.path = ""
        self.error: str | None = None
        self._written = 0
        self._queue: queue.Queue = queue.Queue()
        self._proc: subprocess.Popen | None = None
        self._writer: threading.Thread | None = None
        self._finisher: threading.Thread | None = None

    @property
    def saving(self) -> bool:
        return self._finisher is not None and self._finisher.is_alive()

    def start(self, now: float):
        os.makedirs(RECORDINGS_DIR, exist_ok=True)
        self.path = os.path.join(RECORDINGS_DIR, time.strftime("arpa_%Y%m%d_%H%M%S.mp4"))
        self._video_tmp = self.path[:-4] + ".video.mp4"
        self._audio_tmp = self.path[:-4] + ".audio.wav"
        cmd = [self.ffmpeg, "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{self.W}x{self.H}", "-r", str(self.fps), "-i", "-",
               "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",  # H.264 necesita medidas pares
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", self._video_tmp]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.PIPE)
        self._queue = queue.Queue(maxsize=90)
        self._written = 0
        self.error = None
        self._writer = threading.Thread(target=self._write_loop, args=(self._proc, self._queue), daemon=True)
        self._writer.start()
        self.t0 = now
        self.synth.tap = [] if self.synth.stream is not None else None
        self.active = True

    def _write_loop(self, proc, q):
        while (item := q.get()) is not None:
            data, repeat = item
            try:
                for _ in range(repeat):
                    proc.stdin.write(data)
            except (BrokenPipeError, OSError):
                self.error = "ffmpeg se cerró antes de tiempo"
                while q.get() is not None:
                    pass
                return

    def add_frame(self, image, now: float):
        """Mantiene los fps constantes: repite el frame si el arpa va más lenta y lo salta si va más rápida."""
        if not self.active:
            return
        due = int((now - self.t0) * self.fps) + 1 - self._written
        if due <= 0:
            return
        try:
            self._queue.put_nowait((image.tobytes(), due))
            self._written += due
        except queue.Full:  # ffmpeg no da abasto: este frame se pierde y el siguiente cubre el hueco
            pass

    def stop(self):
        """Deja de grabar. El archivo se termina de guardar en segundo plano (ver poll y wait)."""
        if not self.active:
            return
        self.active = False
        audio, self.synth.tap = self.synth.tap, None
        self._queue.put(None)
        self._finisher = threading.Thread(target=self._finish, args=(audio,))
        self._finisher.start()

    def _finish(self, audio):
        self._writer.join()
        proc = self._proc
        try:
            proc.stdin.close()
        except OSError:
            pass
        err = proc.stderr.read().decode(errors="replace").strip()
        proc.wait()
        try:
            if proc.returncode != 0 or self.error or self._written == 0:
                self.error = err or self.error or "no se grabó ningún frame"
                return
            if not audio:
                os.replace(self._video_tmp, self.path)
                return
            n = int(round(self._written / self.fps * SAMPLE_RATE))  # misma duración que el vídeo
            samples = np.concatenate(audio)[:n]
            samples = np.pad(samples, (0, n - len(samples)))
            fade = min(n, int(0.25 * SAMPLE_RATE))  # las notas que siguen sonando no se cortan en seco
            samples[n - fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
            with wave.open(self._audio_tmp, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SAMPLE_RATE)
                w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
            mux = subprocess.run([self.ffmpeg, "-loglevel", "error", "-y", "-i", self._video_tmp,
                                  "-i", self._audio_tmp, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                                  "-ac", "2", "-movflags", "+faststart", self.path],
                                 stdin=subprocess.DEVNULL, capture_output=True)
            if mux.returncode != 0:
                self.error = mux.stderr.decode(errors="replace").strip() or "no se pudo unir el sonido"
        except Exception as exc:
            self.error = str(exc)
        finally:
            for tmp in (self._video_tmp, self._audio_tmp):
                if os.path.exists(tmp):
                    os.remove(tmp)

    def poll(self) -> tuple[bool, str] | None:
        """Cuando termina de guardarse la última grabación devuelve, una sola vez, (salió bien, texto)."""
        if self._finisher is None or self._finisher.is_alive():
            return None
        self._finisher = None
        if self.error:
            return False, f"No se pudo guardar el vídeo: {self.error}"
        return True, self.path

    def wait(self) -> tuple[bool, str] | None:
        if self._finisher is not None:
            self._finisher.join()
        return self.poll()


class Camera:
    """Lee la cámara y detecta las manos en un hilo aparte, y guarda siempre el resultado más reciente.

    Así el bucle principal nunca procesa una imagen vieja, y la detección (unos 10 ms) ocurre a la vez
    que se dibuja y se muestra el frame anterior (unos 20 ms), en vez de sumarse a ello.
    """

    def __init__(self, cap, tracker: HandTracker):
        self.cap, self.tracker = cap, tracker
        self.cond = threading.Condition()
        self.result = None  # (frame en espejo, manos, pinzas en 3D, ms de detección)
        self.seq = 0        # cuántos frames ha entregado la cámara
        self.alive = True
        self.failed = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        fails = 0
        while self.alive:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                fails += 1
                if fails > 60:
                    with self.cond:
                        self.failed = True
                        self.cond.notify_all()
                    return
                time.sleep(0.01)
                continue
            fails = 0
            frame = cv2.flip(frame, 1)  # modo espejo: las manos se mueven en la dirección natural
            t0 = time.monotonic()
            detections = self.tracker.detect(frame, int(t0 * 1000))
            result = (frame, detections, list(self.tracker.ratios), (time.monotonic() - t0) * 1000,
                      list(self.tracker.scores), list(self.tracker.world), list(self.tracker.shapes))
            with self.cond:
                self.result, self.seq = result, self.seq + 1
                self.cond.notify_all()

    def read(self, after: int, timeout: float = 0.2):
        """Espera a que haya un frame posterior al número `after`. Devuelve (resultado, número) o (None, after)."""
        with self.cond:
            self.cond.wait_for(lambda: self.seq > after or self.failed, timeout)
            if self.seq > after:
                return self.result, self.seq
            return None, after

    def close(self):
        self.alive = False
        self.thread.join(timeout=1.0)
        self.cap.release()


# ================================================================ main
def open_camera(index: int, width: int, height: int):
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    deadline = time.monotonic() + 8  # la primera vez macOS pide permiso: le damos unos segundos
    while time.monotonic() < deadline:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            for _ in range(30):
                ok, frame = cap.read()
                if ok and frame is not None:
                    return cap, frame
                time.sleep(0.05)
        cap.release()
        time.sleep(0.8)
    sys.exit(CAMERA_HELP)


def main():
    parser = argparse.ArgumentParser(description="Arpa de aire: cuerdas de luz entre tus dedos.")
    parser.add_argument("--camara", type=int, default=0, help="índice de la webcam (0 = la integrada)")
    parser.add_argument("--ancho", type=int, default=1280, help="ancho pedido a la cámara")
    parser.add_argument("--alto", type=int, default=720, help="alto pedido a la cámara")
    parser.add_argument("--sin-sonido", action="store_true", help="arranca sin abrir la salida de audio")
    parser.add_argument("--escala", choices=list(SCALES), default="pentatonica",
                        help="notas de las cuerdas (también se cambia con la tecla E)")
    args = parser.parse_args()

    set_scale(args.escala)
    model = ensure_model()
    print("Abriendo la cámara...")
    cap, frame = open_camera(args.camara, args.ancho, args.alto)
    H, W = frame.shape[:2]
    tracker = HandTracker(model, num_hands=2)
    synth = Synth(audio=not args.sin_sonido)
    harp = Harp(W, H, synth)
    harp.melodies = load_melodies()
    camera = Camera(cap, tracker)

    ffmpeg = find_ffmpeg()
    recorder = Recorder(ffmpeg, W, H, synth) if ffmpeg else None
    countdown_end = None  # momento en que termina la cuenta atrás y empieza a grabar

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, W, H)
    fullscreen = False
    print(f"Cámara abierta a {W}x{H}. Sonido: {'sí' if synth.stream is not None else 'no'}. "
          f"Grabación de vídeo: {'sí' if recorder else 'no (falta ffmpeg)'}.")
    print(f"Melodías para la guía: {', '.join(m['title'] for m in harp.melodies) or 'ninguna'}.")
    print("Listo. Teclas: C borrar, Z deshacer, E escala, G cuerdas de la escala, M guía, R grabar vídeo, S captura, "
          "F pantalla completa, H ayuda, Q salir.")

    # Traza opcional para depurar el seguimiento: con ARPA_TRAZA=archivo se apunta, frame a frame, qué
    # devuelve la detección y cómo queda tras suavizar. Solo números de las manos, ninguna imagen.
    trace = open(os.environ["ARPA_TRAZA"], "w", encoding="utf-8") if os.environ.get("ARPA_TRAZA") else None
    trace_times: dict[str, float] = {}  # lo que tardó cada parte del frame anterior
    prev = started = time.monotonic()
    fps = 30.0
    frames = seq = skipped = 0
    try:
        while True:
            t_loop = time.monotonic()
            result, new_seq = camera.read(seq)
            if result is None:
                if camera.failed:
                    print("La cámara ha dejado de enviar imagen.")
                    break
                cv2.waitKey(1)
                continue
            skipped += new_seq - seq - 1 if seq else 0  # frames de la cámara que no dio tiempo a procesar
            seq = new_seq
            frame, detections, ratios, detect_ms, scores, world, shapes = result
            now = time.monotonic()
            dt, prev = min(now - prev, 0.1), now
            fps = 0.9 * fps + 0.1 * (1 / max(dt, 1e-3))
            frames += 1

            harp.update(detections, now, dt, ratios, shapes)
            if trace is not None:
                trace_times["wait"] = (now - t_loop) * 1000
                keep = (WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP)
                trace.write(json.dumps({
                    "t": round(now - started, 4), "dt": round(dt, 4), "detect_ms": round(detect_ms, 1),
                    "seq": seq, "ms": {k: round(v, 1) for k, v in trace_times.items()},
                    "dets": [[round(float(d[WRIST][0])), round(float(d[WRIST][1])),
                              round(float(np.linalg.norm(d[WRIST] - d[MIDDLE_MCP]))), sc]
                             for d, sc in zip(detections, scores + [None] * len(detections))],
                    "full": [[[round(float(v)) for v in pt] for pt in d] for d in detections],
                    "world": [[[round(float(v) * 1000) for v in pt] for pt in w] for w in world],
                    "n_det": len(detections), "plucks": harp.user_plucks, "grabs": len(harp.grabs),
                    "hands": [{"id": h.id, "vis": h.visible, "miss": h.missing, "muted": h.muted, "pinch": h.pinching, "act": h.usable,
                               "r2": round(h.r2, 3), "r3": None if h.r3 is None else round(h.r3, 3),
                               "raw": None if h.raw is None else [[round(float(v), 1) for v in h.raw[k]] for k in keep],
                               "pts": [[round(float(v), 1) for v in h.pts[k]] for k in keep]} for h in harp.hands],
                }) + "\n")
            t_render = time.monotonic()
            image = harp.render(frame, now)  # imagen limpia: es la que se graba y se captura

            rec = None
            if recorder is not None:
                if countdown_end is not None and now >= countdown_end:
                    countdown_end = None
                    recorder.start(now)
                if recorder.active:
                    recorder.add_frame(image, now)
                    rec = ("rec", now - recorder.t0)
                    if now - recorder.t0 > REC_MAX_SECONDS:
                        recorder.stop()
                elif countdown_end is not None:
                    rec = ("countdown", countdown_end - now)
                elif recorder.saving:
                    rec = ("saving", 0.0)
                if (result := recorder.poll()) is not None:
                    ok_rec, text = result
                    print(f"Vídeo guardado: {text}" if ok_rec else text)
                    harp.notify("Vídeo guardado en grabaciones/" if ok_rec else "No se pudo guardar el vídeo (mira la terminal)",
                                now, 4.0)

            screen = image.copy()
            harp.draw_hud(screen, now, fps, rec)
            t_show = time.monotonic()
            cv2.imshow(WINDOW, screen)

            key = cv2.waitKey(1) & 0xFF
            trace_times.update(update=(t_render - now) * 1000, render=(t_show - t_render) * 1000,
                               show=(time.monotonic() - t_show) * 1000)
            if key != 255:
                ch = chr(key).lower()
                if ch == "q":
                    break
                if key == 27:  # Esc solo sale de la pantalla completa: cerrar la app es con Q, para no cerrarla sin querer
                    if fullscreen:
                        fullscreen = False
                        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                    else:
                        harp.notify("Para salir, pulsa Q", now, 2.0)
                    continue
                if ch == "c":
                    harp.clear()
                elif ch == "z":
                    harp.undo()
                elif ch == "h":
                    harp.show_help = not harp.show_help
                elif ch == "d":
                    harp.show_debug = not harp.show_debug
                elif ch == "m":
                    if not harp.melodies:
                        harp.notify("No hay melodías en la carpeta melodias/", now, 3.0)
                    else:
                        options = [None] + harp.melodies
                        current = next(i for i, m in enumerate(options) if m is harp.guide)
                        melody = options[(current + 1) % len(options)]
                        harp.set_guide(melody, now)
                        harp.notify(f"Guía: {melody['title']}" if melody else "Guía desactivada", now, 2.5)
                elif ch == "e":
                    harp.set_guide(None, now)
                    names = list(SCALES)
                    harp.set_scale(names[(names.index(harp.scale_name) + 1) % len(names)])
                    harp.notify(f"Escala {SCALE_LABELS[harp.scale_name]}: " + " ".join(n for n, _ in SCALE), now, 3.0)
                elif ch == "g":
                    harp.toggle_preset(now)
                elif ch == "f":
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                elif ch == "s":
                    os.makedirs(CAPTURES_DIR, exist_ok=True)
                    path = os.path.join(CAPTURES_DIR, time.strftime("arpa_%Y%m%d_%H%M%S.png"))
                    cv2.imwrite(path, image)
                    harp.notify("Captura guardada en capturas/", now)
                    print(f"Captura guardada: {path}")
                elif ch == "r":
                    if recorder is None:
                        harp.notify("Para grabar hace falta ffmpeg:  pip install imageio-ffmpeg", now, 4.0)
                    elif recorder.active:
                        recorder.stop()
                    elif countdown_end is not None:
                        countdown_end = None
                        harp.notify("Grabación cancelada", now)
                    elif recorder.saving:
                        harp.notify("Espera: se está guardando el vídeo anterior", now)
                    else:
                        countdown_end = now + REC_COUNTDOWN
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) == 0:
                    break  # cerraron la ventana con el botón rojo
            except cv2.error:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if trace is not None:
            trace.close()
        if recorder is not None:
            recorder.stop()  # si salen a mitad de grabación, el vídeo se guarda igualmente
            if (result := recorder.wait()) is not None:
                print(f"Vídeo guardado: {result[1]}" if result[0] else result[1])
        camera.close()
        tracker.close()
        synth.close()
        cv2.destroyAllWindows()
        if frames:
            print(f"Sesión: {frames / max(time.monotonic() - started, 1e-3):.0f} fps de media "
                  f"({skipped} frames de la cámara sin procesar), {harp.user_plucks} toques. "
                  f"Manos perdidas en pleno movimiento: {harp.lost_moving} (recuperadas a tiempo: {harp.recovered}). "
                  f"Cruces en silencio por llevar pulgar e índice juntos: {harp.muted_crossings}. "
                  f"Manos fantasma descartadas: {harp.dropped} duplicadas o diminutas, {harp.unconfirmed} de menos de {HAND_CONFIRM} frames, "
                  f"{harp.asleep} sin forma de mano.")
        if synth.underruns:
            print(f"Aviso: el audio llegó tarde {synth.underruns} veces (se oye como chasquidos). "
                  "Sube AUDIO_LATENCY en air_harp.py si te pasa a menudo.")


if __name__ == "__main__":
    main()
