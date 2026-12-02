#!/usr/bin/env python3
"""
Pruebas del arpa sin cámara: se simulan las manos punto a punto.

    python tests/test_arpa.py

Comprueban la lógica (notas, escalas, cuerdas, cruces, rasgueos) y que la grabación produce un .mp4
con imagen y sonido. No sustituyen a probarlo con las manos delante de la cámara.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import air_harp as ah  # noqa: E402

W, H, DT = 1280, 720, 1 / 30
REAL_CONFIRM = ah.HAND_CONFIRM
ah.HAND_CONFIRM = 1  # en estas pruebas las manos cuentan desde el primer frame; lo contrario se prueba aparte


class FakeSynth:
    """Apunta las notas que sonarían, sin abrir el audio."""
    stream = None
    tap = None

    def __init__(self):
        self.played: list[tuple[int, float]] = []
        self.delays: list[float] = []
        self.ticks: list[int] = []

    def play(self, idx, gain=0.5, key=None, delay=0.0):
        self.played.append((idx, gain))
        self.delays.append(delay)

    def tick(self, idx):
        self.ticks.append(idx)

    def load_scale(self):
        pass


def hand(tip, pinch=False):
    """Una mano «colgando» hacia abajo con la yema del índice en `tip`."""
    tip = np.array(tip, dtype=np.float32)
    pts = np.tile(tip + (0, 260), (21, 1)).astype(np.float32)   # todo en la muñeca...
    pts[ah.MIDDLE_MCP] = tip + (0, 140)                          # ...menos lo que usa el arpa
    pts[ah.INDEX_TIP] = tip
    # pinch=True: pinza bien cerrada. pinch="floja": dedos cerca (silencia la mano, pero no dibuja)
    pts[ah.THUMB_TIP] = tip + ((40, 0) if pinch == "floja" else (6, 0) if pinch else (-90, 60))
    pts[12], pts[16], pts[20] = tip + (25, 15), tip + (50, 35), tip + (75, 60)
    return pts


class Sim:
    def __init__(self):
        self.synth = FakeSynth()
        self.harp = ah.Harp(W, H, self.synth)
        self.now = 100.0

    def step(self, *hands, ratios=None, shapes=None):
        self.now += DT
        self.harp.update(list(hands), self.now, DT, ratios, shapes)

    def string(self, a, b):
        """Una cuerda ya soltada hace rato (sin periodo de gracia)."""
        a, b = np.array(a, np.float32), np.array(b, np.float32)
        s = ah.HarpString(a, b, self.harp.note_for(a, b), born=self.now - 10)
        self.harp.strings.append(s)
        return s

    def move(self, path):
        """Mueve el índice de una mano por los puntos de `path`, uno por frame. Devuelve los toques."""
        before = self.harp.user_plucks
        for p in path:
            self.step(hand(p))
        return self.harp.user_plucks - before


def line(p0, p1, per_frame):
    """Puntos de p0 a p1 avanzando `per_frame` píxeles por frame, y luego 6 frames quieto."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    n = max(1, int(round(np.linalg.norm(p1 - p0) / per_frame)))
    return [p0 + (p1 - p0) * i / n for i in range(n + 1)] + [p1] * 6


# ---------------------------------------------------------------- pruebas
def test_notas_afinadas():
    sr = ah.SAMPLE_RATE
    for i in range(len(ah.SCALE)):
        want = ah.note_freq(i)
        note = ah.make_note(want)[int(0.2 * sr):int(1.2 * sr)]      # sin el golpe de la caja del ataque
        spec = np.abs(np.fft.rfft(note * np.hanning(len(note)), n=1 << 20))
        freqs = np.arange(len(spec)) * sr / (1 << 20)
        band = (freqs > want * 0.97) & (freqs < want * 1.03)         # el pico de la fundamental
        got = freqs[band][np.argmax(spec[band])]
        cents = 1200 * np.log2(got / want)
        assert abs(cents) < 1, f"{ah.SCALE[i][0]} desafinada {cents:.2f} cents"
        assert spec[band].max() > 0.05 * spec.max(), f"{ah.SCALE[i][0]} sin fundamental"


def test_suena_a_cuerda_pulsada():
    sr = ah.SAMPLE_RATE
    for i in (0, 5, 10):
        note = ah.make_note(ah.note_freq(i))
        assert abs(np.abs(note).max() - 1) < 1e-3
        assert np.abs(note[:int(0.02 * sr)]).max() > 0.5              # ataque inmediato
        loud = lambda a, b: np.sqrt(np.mean(note[int(a * sr):int(b * sr)] ** 2))
        assert loud(1.0, 1.2) < 0.35 * loud(0.02, 0.22)               # se apaga sola, como una cuerda


        def highs(a, b):                                              # energía por encima de 2,5 kHz
            chunk = note[int(a * sr):int(b * sr)]
            spec = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
            return spec[np.fft.rfftfreq(len(chunk), 1 / sr) > 2500].sum()

        assert highs(0.6, 0.8) < 0.15 * highs(0.0, 0.2)               # el brillo se va antes que el cuerpo


def test_mas_larga_mas_grave():
    harp = ah.Harp(W, H, FakeSynth())
    a = np.array([100.0, 300.0])
    notes = [harp.note_for(a, a + (length * W, 0)) for length in np.linspace(0.05, 0.9, 60)]
    assert notes[0] is None                       # demasiado corta
    real = [n for n in notes if n is not None]
    assert real[0] == len(ah.SCALE) - 1 and real[-1] == 0
    assert all(x >= y for x, y in zip(real, real[1:]))
    assert set(real) == set(range(len(ah.SCALE)))  # salen las 11 notas


def test_crear_cuerda_con_dos_pinzas():
    sim = Sim()
    sim.step(hand((300, 300), pinch=True), hand((800, 300), pinch=True))
    assert len(sim.harp.grabs) == 1                            # la cuerda aparece al momento, sin espera
    for _ in range(11):
        sim.step(hand((300, 300), pinch=True), hand((800, 300), pinch=True))
    assert len(sim.harp.grabs) == 1 and not sim.harp.strings
    for _ in range(6):                                         # suelta una pinza (cuenta tras un instante abierta)
        sim.step(hand((300, 300), pinch=True), hand((800, 300)))
    assert len(sim.harp.strings) == 1 and not sim.harp.grabs
    s = sim.harp.strings[0]
    assert abs(np.linalg.norm(s.b - s.a) - 500) < 2


def test_cuerda_corta_se_descarta():
    def from_above(tip, **kw):                                  # la otra mano entra desde arriba: muñecas lejos
        h = hand(tip, **kw)
        h[:, 1] = 2 * tip[1] - h[:, 1]
        return h

    sim = Sim()
    for _ in range(12):
        sim.step(hand((300, 300), pinch=True), from_above((380, 300), pinch=True))
    assert len(sim.harp.grabs) == 1
    for _ in range(6):
        sim.step(hand((300, 300), pinch=True), from_above((380, 300)))
    assert not sim.harp.strings and not sim.harp.grabs


def test_estirar_no_hace_ruido_en_la_frontera_entre_notas():
    rng = np.random.default_rng(2)
    harp = ah.Harp(W, H, FakeSynth())
    edges = [L for L in range(140, 1000) if harp.note_for(np.array([0.0, 0.0]), np.array([L, 0.0]))
             != harp.note_for(np.array([0.0, 0.0]), np.array([L + 1.0, 0.0]))]
    for length in (0.10 * W, edges[3] + 0.5):                   # la longitud mínima y una frontera entre dos notas
        sim = Sim()
        for _ in range(90):                                     # tres segundos sujetando con el pulso temblando
            dx = rng.uniform(-4, 4)
            sim.step(hand((300, 300), pinch=True), hand((300 + length + dx, 300), pinch=True))
        assert len(sim.synth.ticks) <= 1, (length, sim.synth.ticks)
    sim = Sim()                                                 # y al estirar de verdad, un clic por nota
    for x in np.linspace(450, 1250, 90):
        sim.step(hand((300, 300), pinch=True), hand((x, 300), pinch=True))
    assert 8 <= len(sim.synth.ticks) <= 11 and sim.synth.ticks == sorted(sim.synth.ticks, reverse=True)


def test_la_cuerda_solo_se_suelta_al_separar_los_dedos():
    sim = Sim()
    xs = np.linspace(500, 1100, 60)
    for i, x in enumerate(xs):                                  # dos segundos estirando, con todo en contra:
        if 20 <= i < 32:
            sim.step(hand((300, 300), pinch=True))              # la cámara pierde una mano 12 frames
        elif i % 7 == 3:
            sim.step(hand((300, 300), pinch=True), hand((x, 300)), ratios=[0.15, 0.9])   # lectura abierta suelta
        elif i % 7 == 5:
            sim.step(hand((300, 300), pinch=True), hand((x, 300), pinch=True), ratios=[0.15, 0.48])  # 3D dudoso
        else:
            sim.step(hand((300, 300), pinch=True), hand((x, 300), pinch=True), ratios=[0.15, 0.15])
        assert len(sim.harp.grabs) == 1 and not sim.harp.strings, i
    for _ in range(4):                                          # se para un instante con la pinza hecha...
        sim.step(hand((300, 300), pinch=True), hand((1100, 300), pinch=True), ratios=[0.15, 0.15])
    for _ in range(6):                                          # ...y ahora sí separa los dedos de una mano
        sim.step(hand((300, 300), pinch=True), hand((1100, 300)), ratios=[0.15, 0.9])
    assert len(sim.harp.strings) == 1 and not sim.harp.grabs
    s = sim.harp.strings[0]
    assert abs(np.linalg.norm(s.b - s.a) - 800) < 12            # y se queda donde estaba la pinza


def test_el_suavizado_quita_el_temblor_sin_retrasar():
    rng = np.random.default_rng(4)
    f = ah.OneEuro(ah.SMOOTH_MIN_CUTOFF, ah.SMOOTH_BETA, W, ah.SMOOTH_FLOOR)
    still = np.array([f(np.array([[500.0, 300.0]]) + rng.normal(0, 2.5, (1, 2)), DT)[0] for _ in range(300)])
    assert still[50:].std(axis=0).max() < 0.45 * 2.5            # mano quieta: menos de la mitad de temblor
    f = ah.OneEuro(ah.SMOOTH_MIN_CUTOFF, ah.SMOOTH_BETA, W, ah.SMOOTH_FLOOR)
    f(np.array([[0.0, 0.0]]), DT)
    for i in range(1, 40):                                      # mano rápida (1500 px/s): casi sin retraso
        out = f(np.array([[i * 50.0, 0.0]]), DT)
    assert 39 * 50 - out[0, 0] < 0.5 * 50                       # menos de medio frame por detrás


def test_manos_fantasma():
    ah.HAND_CONFIRM = REAL_CONFIRM
    try:
        # 1) la misma mano detectada dos veces, casi encima y leída como pinza: no hay segunda mano ni cuerda
        sim = Sim()
        for i in range(40):
            real = hand((500, 300), pinch=True)
            ghost = hand((530, 310), pinch=True) if i % 3 else None
            sim.step(*([real, ghost] if ghost is not None else [real]))
            assert len([h for h in sim.harp.hands if h.confirmed]) <= 1
        assert not sim.harp.grabs and not sim.harp.strings and sim.harp.dropped > 20
        # 2) una mano falsa de dos frames, lejos, mientras la de verdad hace la pinza: tampoco
        sim = Sim()
        for i in range(40):
            hands = [hand((300, 300), pinch=True)] + ([hand((900, 300), pinch=True)] if i % 10 < 2 else [])
            sim.step(*hands)
        assert not sim.harp.grabs and not sim.harp.strings and sim.harp.unconfirmed == 4
        # 3) una mano diminuta se ignora
        sim = Sim()
        tiny = hand((600, 300)); tiny = (tiny - tiny[ah.INDEX_TIP]) * 0.25 + tiny[ah.INDEX_TIP]
        for _ in range(20):
            sim.step(tiny)
        assert not sim.harp.hands
        # 4) una mano de verdad cuenta al tercer frame, y dos manos de verdad dibujan una cuerda como siempre
        sim = Sim()
        sim.string((600, 100), (600, 500))
        for x in (400, 420, 440):
            sim.step(hand((x, 300)))
        assert sim.harp.hands[0].confirmed
        assert sim.move(line((440, 300), (700, 300), 30)) == 1
        sim = Sim()
        for _ in range(16):
            sim.step(hand((300, 300), pinch=True), hand((800, 300), pinch=True))
        assert len(sim.harp.grabs) == 1
    finally:
        ah.HAND_CONFIRM = 1


def fake_detection(fingers=0.9, depth=0.9, palm_cm=9.0, fit=True):
    """Una detección inventada: sus 21 puntos en 3D (metros) y en la imagen, con las medidas que se piden."""
    palm = palm_cm / 100
    w = np.zeros((21, 3))
    for a in (5, 9, 13, 17):
        w[a] = (0.012 * (a - 9) / 4, palm, 0)
        for i in range(1, 4):
            w[a + i] = w[a] + (0, palm * fingers * i / 3, 0)
    w[9] = (0, palm, 0)
    w[4] = (-0.04, 0.05, -palm * depth)                        # el pulgar sale hacia la cámara
    pts = w[:, :2] * 1200 + (400, 300)                         # la imagen: el mismo dibujo, a escala
    if not fit:
        pts = pts + np.random.default_rng(0).normal(0, 0.25 * palm * 1200, pts.shape)
    return w, pts


def test_forma_de_mano():
    good = dict(fingers=0.9, depth=0.9, palm_cm=9.0, fit=True)
    assert ah.hand_shape_points(*fake_detection(**good)[:1], 0.98, fake_detection(**good)[1]) == 5
    def ok(score=0.98, **change):
        w, pts = fake_detection(**{**good, **change})
        return ah.hand_shape_ok(w, score, pts)
    assert ok()                                                 # una mano: las cinco condiciones
    assert ok(fingers=0.70) and ok(score=0.85) and ok(depth=0.4) and ok(palm_cm=7.8) and ok(fit=False)   # falla una: vale
    assert not ok(fingers=0.62, score=0.75)                     # el hombro de la sesión real: dedos cortos y modelo dudoso
    assert not ok(fingers=0.66, depth=0.45, fit=False)
    assert not ok(score=0.96, fingers=0.67, palm_cm=11.5)       # la «mano» quieta de abajo a la izquierda


def test_un_hombro_no_es_una_mano():
    ah.HAND_CONFIRM = REAL_CONFIRM
    try:
        rng = np.random.default_rng(5)
        # un «hombro»: quieto o dando tumbos, leído como pinza, con forma mala casi siempre (y algún frame bueno suelto)
        for jumpy in (False, True):
            sim = Sim()
            sim.string((200, 400), (500, 400))
            for i in range(300):
                x = 330 + (200 * np.sin(i / 3) if jumpy else 25 * np.sin(i / 40))
                sim.step(hand((x, 380 + rng.normal(0, 3)), pinch=True), hand((900, 300), pinch=True),
                         shapes=[4 if rng.random() < 0.04 else int(rng.integers(0, 3)), 5])   # como el de la sesión real: 0-2 puntos
                assert sum(h.usable for h in sim.harp.hands) <= 1, i
            assert not sim.harp.grabs and len(sim.harp.strings) == 1 and sim.harp.user_plucks == 0
            img = sim.harp.render(np.zeros((H, W, 3), np.uint8), sim.now)       # y no se dibuja: solo sale la mano de verdad
            only_real = ah.Harp(W, H, FakeSynth())
            only_real.strings = sim.harp.strings
            only_real.hands = [h for h in sim.harp.hands if h.usable]
            assert np.array_equal(img, only_real.render(np.zeros((H, W, 3), np.uint8), sim.now))
        # dos manos de verdad quietas desde el principio: cuentan en una décima y dibujan una cuerda
        sim = Sim()
        for i in range(30):
            sim.step(hand((300, 300), pinch=True), hand((800, 300), pinch=True), shapes=[5, 4])
            if i == 7:
                assert all(h.usable for h in sim.harp.hands)
        assert len(sim.harp.grabs) == 1
        # una mano de verdad en mala postura un buen rato (3 puntos de 5, con frames peores): no deja de contar
        sim = Sim()
        sim.string((600, 100), (600, 500))
        for i, pt in enumerate(line((300, 300), (900, 300), 6)):
            sim.step(hand(pt), shapes=[5 if i < 8 else 2 if i % 4 == 0 else 3])
            assert i < 6 or sim.harp.hands[0].usable, i
        assert sim.harp.user_plucks == 1
        # y si lo que se seguía pasa a tener forma de hombro (la mano se fue y quedó el hombro), deja de contar
        for i in range(40):
            sim.step(hand((900, 300)), shapes=[int(rng.integers(0, 3))])
        assert not sim.harp.hands[0].usable
    finally:
        ah.HAND_CONFIRM = 1


def test_no_se_dibujan_cuerdas_por_accidente():
    def strings_after(frames, a, b, guide=False, **kw):
        sim = Sim()
        if guide:
            sim.harp.guide = {"title": "x", "scale": "pentatonica", "notes": [0]}
        for _ in range(frames):
            sim.step(hand(a, **kw), hand(b, **kw))
        for _ in range(6):
            sim.step(hand(a), hand(b))                         # las dos manos se abren
        return len(sim.harp.strings)

    assert strings_after(5, (300, 300), (800, 300), pinch=True) == 0        # pinza de un instante
    assert strings_after(40, (300, 300), (800, 300), pinch="floja") == 0    # dedos cerca, sin cerrar la pinza
    assert strings_after(40, (300, 10), (800, 300), pinch=True) == 0        # una mano asomando por el borde
    assert strings_after(40, (300, 300), (800, 300), guide=True, pinch=True) == 0   # con la guía activa
    assert strings_after(40, (300, 300), (800, 300), pinch=True) == 1       # la pinza deliberada sí


def notes_of(sim):
    return [n for n, _ in sim.synth.played]


def test_cada_cruce_es_una_nota():
    sim = Sim()
    s = sim.string((300, 300), (900, 300))
    assert sim.move(line((600, 460), (600, 140), 40)) == 1     # hacia arriba
    assert sim.move(line((600, 140), (600, 460), 40)) == 1     # y de vuelta
    assert notes_of(sim) == [s.note, s.note]


def test_cruzar_despacio_tambien_suena():
    sim = Sim()
    sim.string((300, 300), (900, 300))
    assert sim.move(line((600, 460), (600, 140), 3)) == 1


def test_cruces_cortos_y_seguidos_suenan_todos():
    sim = Sim()
    sim.string((300, 300), (900, 300))
    sim.step(hand((600, 330)))
    count = 0
    for i in range(12):                                        # 12 cruces de solo 30 px, uno cada 2 frames
        y = 285 if i % 2 == 0 else 315
        count += sim.move([(600, (y + 300) / 2), (600, y)])
    assert count == 12, count


def test_parado_encima_de_la_cuerda_no_suena_sin_parar():
    sim = Sim()
    sim.string((300, 300), (900, 300))
    rng = np.random.default_rng(1)
    assert sim.move(line((600, 400), (600, 301), 10)[:-6]) == 0  # llega justo a la cuerda, sin pasarla
    jitter = [(600 + rng.uniform(-3, 3), 300 + rng.uniform(-3, 3)) for _ in range(90)]
    assert sim.move(jitter) == 0                               # el temblor de la detección no la toca


def test_rodear_la_cuerda_por_un_extremo_no_suena():
    sim = Sim()
    sim.string((300, 300), (900, 300))
    path = line((600, 400), (1000, 400), 30)[:-6] + line((1000, 400), (1000, 200), 30)[:-6] \
        + line((1000, 200), (600, 200), 30)
    assert sim.move(path) == 0                                 # acaba al otro lado, pero dando la vuelta


def test_sin_cruzar_no_suena():
    for path in (line((600, 510), (600, 315), 60),             # rápido y frena a 15 px
                 line((350, 450), (450, 320), 60)[:-6] + line((450, 320), (800, 320), 60)):  # la recorre de cerca
        sim = Sim()
        sim.string((300, 300), (900, 300))
        assert sim.move(path) == 0


def test_cruzar_dos_cuerdas_por_donde_se_cortan():
    sim = Sim()
    a = sim.string((300, 200), (900, 400))
    b = sim.string((300, 400), (1000, 200))
    assert sim.move(line((560, 420), (560, 180), 30)) == 2     # pasa cerca del punto donde se cruzan
    assert sorted(notes_of(sim)) == sorted([a.note, b.note])


def test_el_cruce_lento_suena_mas_flojo():
    gains = []
    for per_frame in (6, 60):
        sim = Sim()
        sim.string((300, 300), (900, 300))
        sim.move(line((600, 520), (600, 280), per_frame))
        gains.append(sim.synth.played[-1][1])
    assert gains[0] < gains[1] <= 0.6


def test_solo_toca_el_indice():
    sim = Sim()
    sim.string((300, 300), (900, 300))
    # la mano baja: anular y meñique cruzan la cuerda, el índice se queda a 30 px por encima
    assert sim.move(line((600, 180), (600, 270), 6)) == 0
    assert sim.move(line((600, 270), (600, 330), 6)) == 1      # ahora sí cruza el índice


def test_pulgar_e_indice_juntos_no_toca():
    sim = Sim()
    try:
        sim.harp.set_scale("ocarina")
        sim.harp.toggle_preset(sim.now - 10)
        xs = [float(s.a[0]) for s in sim.harp.strings]
        gap = lambda i: (xs[i] + xs[i + 1]) / 2                 # hueco entre la cuerda i y la siguiente
        for pt in line((60, 200), (gap(2), 200), 30):           # en pinza cruza Re4, Fa4 y La4: silencio
            sim.step(hand(pt, pinch=True))
        assert sim.harp.user_plucks == 0
        for _ in range(3):                                      # abre la mano parada: tampoco suena nada
            sim.step(hand((gap(2), 200)))
        assert sim.harp.user_plucks == 0
        assert sim.move(line((gap(2), 200), (gap(3), 200), 25)) == 1   # ahora cruza Si4 y suena solo esa
        assert notes_of(sim) == [3]
        for pt in line((gap(3), 200), (gap(0), 200), 30):       # vuelve en pinza por encima de tres cuerdas
            sim.step(hand(pt, pinch=True))
        assert sim.move(line((gap(0), 200), (gap(1), 200), 25)) == 1   # y toca Fa4
        assert notes_of(sim) == [3, 1]
    finally:
        ah.set_scale("pentatonica")


def test_pinza_con_medidas_como_las_reales():
    def plucks(thumb_px, ratio3d):
        """Pasa por 5 cuerdas con el pulgar a `thumb_px` del índice en la imagen (mano de 120 px) y esa medida 3D."""
        sim = Sim()
        five_strings(sim)
        for pt in line((250, 120), (1000, 120), 40):
            h = hand(pt)
            h[ah.THUMB_TIP] = h[ah.INDEX_TIP] + (thumb_px, 0)
            sim.step(h, ratios=None if ratio3d is None else [ratio3d])
        return sim.harp.user_plucks

    # pinza de verdad: en la imagen 0,05-0,15; en 3D, lo que salga (en la sesión real, de 0,1 a 0,7)
    for r3 in (0.10, 0.30, 0.44, 0.58, 0.70, None):
        assert plucks(8, r3) == 0, r3
        assert plucks(18, r3) == 0, r3
    assert plucks(8, 0.95) == 5        # juntos en la imagen pero lejísimos en 3D: índice hacia la cámara, toca
    assert plucks(45, 0.15) == 0       # dudoso en la imagen (0,37) y clarísimo en 3D: pinza
    assert plucks(40, 0.55) == 5       # pulgar recogido cerca del índice, sin tocarlo: toca
    assert plucks(100, 0.15) == 5      # abierta en la imagen: toca, diga lo que diga el 3D
    assert plucks(100, None) == 5


def test_el_ruido_del_3d_no_hace_sonar_la_mano_en_silencio():
    rng = np.random.default_rng(7)
    sim = Sim()
    five_strings(sim)
    for k in range(6):                                          # seis pasadas en pinza con el 3D bailando
        pts = line((250, 120), (1000, 120), 30) if k % 2 == 0 else line((1000, 120), (250, 120), 30)
        for pt in pts:
            sim.step(hand(pt, pinch=True), ratios=[float(rng.uniform(0.09, 0.75))])
    assert sim.harp.user_plucks == 0 and sim.harp.muted_crossings == 30


def test_al_separar_los_dedos_toca_enseguida():
    sim = Sim()
    sim.string((600, 100), (600, 500))
    for pt in line((300, 300), (540, 300), 30)[:-6]:            # llega en pinza hasta 60 px de la cuerda
        sim.step(hand(pt, pinch=True), ratios=[0.4])
    assert sim.harp.hands[0].muted
    assert sim.move([(560, 300), (580, 300), (630, 300)]) == 1  # abre los dedos y cruza: suena a la primera


def test_al_abrir_la_pinza_toca_desde_el_primer_cruce():
    sim = Sim()
    sim.string((600, 100), (600, 500))
    for pt in line((300, 300), (570, 300), 30)[:-6]:            # llega en pinza hasta 30 px de la cuerda
        sim.step(hand(pt, pinch=True))
    assert sim.move([(585, 300), (630, 300)]) == 1              # abre y cruza en los dos frames siguientes


def test_rasgueo_vertical_abajo_y_arriba():
    sim = Sim()
    notes = [sim.string((640 - 90 - 60 * i, y), (640 + 90 + 60 * i, y)).note   # seis cuerdas horizontales
             for i, y in enumerate((150, 200, 250, 300, 350, 400))]
    assert len(set(notes)) == 6
    assert sim.move(line((640, 100), (640, 450), 70)) == 6
    assert notes_of(sim) == notes                              # hacia abajo, en orden
    assert sim.move(line((640, 450), (640, 100), 70)) == 6
    assert notes_of(sim)[6:] == notes[::-1]                    # y hacia arriba, al revés


def five_strings(sim):
    """Cinco cuerdas verticales de distinta longitud (distinta nota), de izquierda a derecha."""
    return [sim.string((x, 20), (x, 170 + 130 * i)).note for i, x in enumerate((400, 500, 600, 700, 800))]


def test_pase_muy_rapido_toca_todas_en_orden():
    for per_frame in (150, 260, 400):                          # de 2 a 4 cuerdas por frame
        sim = Sim()
        notes = five_strings(sim)
        assert sim.move(line((250, 120), (1000, 120), per_frame)) == 5, per_frame
        assert notes_of(sim) == notes, per_frame
        assert max(sim.synth.delays) > 0                       # las de un mismo frame suenan repartidas...
        assert max(sim.synth.delays) <= ah.STRUM_SPREAD        # ...pero en muy poco tiempo


def test_mano_perdida_a_mitad_del_pase():
    sim = Sim()
    notes = five_strings(sim)
    for x in (250, 280, 330):                                  # empieza el pase...
        sim.step(hand((x, 120)))
    for _ in range(4):                                         # ...y la cámara la pierde 4 frames (borrosa)
        sim.step()
    for x in (950, 1000, 1000):                                # reaparece al otro lado
        sim.step(hand((x, 120)))
    assert notes_of(sim) == notes
    assert sim.harp.recovered == 1


def test_mano_que_desaparece_no_toca_con_la_otra():
    sim = Sim()
    five_strings(sim)
    for _ in range(3):
        sim.step(hand((250, 120)), hand((1050, 500)))
    for _ in range(12):                                        # la izquierda sale de cuadro; la derecha sigue quieta
        sim.step(hand((1050, 500)))
    assert sim.harp.user_plucks == 0


def test_escala_de_la_ocarina():
    sim = Sim()
    try:
        sim.harp.set_scale("ocarina")
        assert [n for n, _ in ah.SCALE] == ["Re4", "Fa4", "La4", "Si4", "Re5"]
        freqs = [ah.note_freq(i) for i in range(5)]
        assert np.allclose(freqs, [293.66, 349.23, 440.00, 493.88, 587.33], atol=0.02), freqs
        real = ah.Synth(audio=False)
        assert len(real.notes) == 5
    finally:
        ah.set_scale("pentatonica")


def test_cuerdas_verticales_de_la_escala():
    for name in ah.SCALES:
        sim = Sim()
        try:
            sim.harp.set_scale(name)
            sim.harp.toggle_preset(sim.now - 10)
            n = len(ah.SCALE)
            assert [s.note for s in sim.harp.strings] == list(range(n))
            # por debajo de las cuerdas se pasa de lado a lado sin tocar ninguna
            assert sim.move(line((20, 700), (1260, 700), 40)) == 0
            # y cruzándolas a media altura suenan todas, de la más grave a la más aguda
            assert sim.move(line((1260, 700), (1260, 140), 40)[:-6] + line((1260, 140), (20, 140), 25)) == n
            assert notes_of(sim) == list(range(n))[::-1]
            sim.harp.toggle_preset(sim.now)                    # G otra vez las quita
            assert not sim.harp.strings
        finally:
            ah.set_scale("pentatonica")


def test_cambiar_de_escala_conserva_tus_cuerdas():
    sim = Sim()
    try:
        s = sim.string((200, 300), (1000, 300))
        sim.harp.toggle_preset(sim.now)
        sim.harp.set_scale("ocarina")
        mine = [x for x in sim.harp.strings if not x.preset]
        assert len(mine) == 1 and mine[0] is s and 0 <= s.note < 5
        assert sum(x.preset for x in sim.harp.strings) == 5
    finally:
        ah.set_scale("pentatonica")


def test_guia_de_melodia():
    sim = Sim()
    try:
        sim.string((100, 650), (400, 650))                       # una cuerda tuya, que se conserva
        melody = {"title": "prueba", "scale": "ocarina", "notes": [1, 2, 3, 1, 2, 3]}
        sim.harp.set_guide(melody, sim.now - 10)
        guide = [s for s in sim.harp.strings if s.preset]
        assert sim.harp.scale_name == "ocarina" and len(sim.harp.strings) == 4
        assert [s.note for s in guide] == [1, 2, 3]              # solo las cuerdas que usa la melodía
        xs = [float(s.a[0]) for s in guide]
        assert min(np.diff(xs)) > 250                            # y bien separadas
        left, right = xs[0] - 120, xs[2] + 120
        sim.move(line((left, 600), (left, 200), 30)[:-6])
        assert sim.harp.guide_pos == 0
        sim.move(line((left, 200), (right, 200), 25))            # Fa La Si de una pasada
        assert sim.harp.guide_pos == 3
        sim.move(line((right, 200), (left, 200), 25))            # de vuelta suenan Si La Fa: solo vale el Fa
        assert sim.harp.guide_pos == 4
        sim.move(line((left, 200), (right, 200), 25)[1:])        # Fa otra vez no cuenta; La y Si sí: completa
        assert sim.harp.guide_pos == 0 and sim.harp.toast is not None
        img = sim.harp.render(np.zeros((H, W, 3), np.uint8), sim.now)
        sim.harp.draw_hud(img, sim.now, 30.0)                    # la guía se dibuja sin fallar
        sim.harp.set_guide({"title": "otra", "scale": "aguda", "notes": [9, 0]}, sim.now)
        assert [s.note for s in sim.harp.strings if s.preset] == [0, 9]   # cambia de melodía: cuerdas nuevas
        assert abs(ah.note_freq(9) - 659.26) < 0.02              # Mi5
    finally:
        ah.set_scale("pentatonica")


def test_leer_melodias():
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "mias"))
        with open(os.path.join(tmp, "b.txt"), "w", encoding="utf-8") as f:
            f.write("# Escala\nescala: mayor\nDo4 Re4 Mi4\nFa4\n")
        with open(os.path.join(tmp, "mias", "a.txt"), "w", encoding="utf-8") as f:
            f.write("# La mía\nescala: ocarina\nFa4 La4 Si4\n")
        with open(os.path.join(tmp, "mala.txt"), "w", encoding="utf-8") as f:
            f.write("escala: ocarina\nDo4 Fa4\n")                # Do4 no está en la ocarina
        found = ah.load_melodies(tmp)
    assert [m["title"] for m in found] == ["La mía", "Escala"]   # las tuyas primero; la mala se salta
    assert found[0] == {"title": "La mía", "scale": "ocarina", "notes": [1, 2, 3]}
    assert found[1]["notes"] == [7, 8, 9, 10]
    assert all(m["title"] for m in ah.load_melodies())           # las del proyecto se leen bien


def test_pinza_falsa_de_un_frame_no_corta_el_pase():
    sim = Sim()
    five_strings(sim)
    path = line((250, 120), (1000, 120), 90)
    for i, pt in enumerate(path):
        h = hand(pt)
        if i == 4:                                             # un frame leído como pinza dudosa por error
            h[ah.THUMB_TIP] = h[ah.INDEX_TIP] + (75, 0)
        sim.step(h)
    assert sim.harp.user_plucks == 5


def test_nota_con_retardo_empieza_en_su_sitio():
    synth = ah.Synth(audio=False)
    out = np.zeros((1024, 1), np.float32)
    synth.play(5, 0.5, delay=0.03)                             # 30 ms = 1323 muestras
    synth._callback(out, 1024, None, None)
    assert np.abs(out).max() == 0
    synth._callback(out, 1024, None, None)
    first = int(np.argmax(np.abs(out[:, 0]) > 1e-6))
    assert abs(first + 1024 - 1323) <= 2, first


def test_cuerda_recien_creada_no_se_toca_sola():
    sim = Sim()
    for _ in range(12):
        sim.step(hand((300, 300), pinch=True), hand((800, 300), pinch=True))
    for _ in range(8):   # las dos manos se abren y se apartan deprisa
        sim.step(hand((300, 300 + 40 * _)), hand((800, 300 + 40 * _)))
    assert sim.harp.user_plucks == 0


def test_el_sonido_no_satura():
    synth = ah.Synth(audio=False)
    out = np.zeros((2048, 1), np.float32)
    synth.play(5, 0.6)                                          # una nota al máximo: sin distorsión
    synth._callback(out, 2048, None, None)
    clean = synth.notes[5][:2048] * 0.6 * ah.MASTER_GAIN
    assert np.abs(out[:, 0] - clean).max() < 0.02
    for i in range(8):                                          # ocho notas fuertes a la vez
        synth.play(i, 0.6)
    peak = 0.0
    for _ in range(40):
        synth._callback(out, 2048, None, None)
        peak = max(peak, float(np.abs(out).max()))
    assert peak < 0.98, peak


def test_la_misma_cuerda_no_se_acumula():
    synth = ah.Synth(audio=False)
    out = np.zeros((4096, 1), np.float32)
    for _ in range(10):                                         # diez toques seguidos a la misma cuerda
        synth.play(3, 0.5, key=7)
        synth._callback(out, 4096, None, None)
    assert len(synth.voices) == 1
    assert np.abs(np.diff(out[:, 0])).max() < 0.1               # sin saltos bruscos (chasquidos)


def test_grabacion_mp4_con_sonido():
    ffmpeg = ah.find_ffmpeg()
    if not ffmpeg:
        print("   (sin ffmpeg: prueba saltada)")
        return
    w, h, fps, secs = 321, 240, 30, 2.0                        # ancho impar a propósito
    with tempfile.TemporaryDirectory() as tmp:
        ah.RECORDINGS_DIR = tmp
        synth = ah.Synth(audio=False)
        synth.stream = object()                                 # como si hubiera salida de audio
        rec = ah.Recorder(ffmpeg, w, h, synth, fps)
        rec.start(0.0)
        synth.play(0, 0.8)
        frame = np.zeros((h, w, 3), np.uint8)
        block = 512
        for i in range(int(secs * 24)):                         # la «cámara» va a 24 fps, no a 30
            t = i / 24
            frame[:] = (i * 5 % 255, 80, 160)
            rec.add_frame(frame, t)
            while len(synth.tap) * block < t * ah.SAMPLE_RATE:  # el audio avanza al mismo ritmo
                synth._callback(np.zeros((block, 1), np.float32), block, None, None)
        rec.stop()
        ok, path = rec.wait()
        assert ok, path
        assert os.listdir(tmp) == [os.path.basename(path)], os.listdir(tmp)   # sin temporales
        info = subprocess.run([ffmpeg, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
        assert "Video: h264" in info and "yuv420p" in info, info
        assert "Audio: aac" in info, info
        dur = info.split("Duration: ")[1].split(",")[0]
        hh, mm, ss = dur.split(":")
        total = int(hh) * 3600 + int(mm) * 60 + float(ss)
        assert abs(total - secs) < 0.15, dur
        # el sonido de verdad está dentro (no es silencio)
        pcm = subprocess.run([ffmpeg, "-loglevel", "error", "-i", path, "-f", "s16le", "-ac", "1", "-"],
                             capture_output=True).stdout
        assert np.abs(np.frombuffer(pcm, "<i2")).max() > 3000


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok     {name}")
        except AssertionError as exc:
            failed += 1
            print(f"FALLA  {name}: {exc}")
    print(f"\n{len(tests) - failed} de {len(tests)} pruebas pasan")
    sys.exit(1 if failed else 0)
