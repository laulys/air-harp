# Arpa de aire

**Un instrumento que se toca en el aire, delante de la webcam.** Dibujas cuerdas de luz entre tus manos, se quedan flotando y las tocas con el dedo índice. Cuanto más larga es la cuerda, más grave suena.

[![Demostración: con las dos manos dibujo cuerdas de luz de colores y las toco cruzándolas con el índice; vibran y sueltan chispas](docs/demo.gif)](https://github.com/laulys/air-harp/raw/main/docs/demo.mp4)

▶️ [Descargar la demo con sonido](https://github.com/laulys/air-harp/raw/main/docs/demo.mp4) · 🎵 [Tocando la Canción de Saria de Zelda](#tocando-zelda)

No hace falta más hardware que la cámara del portátil. Está hecho en Python: [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) sigue las manos, OpenCV dibuja y un sintetizador propio, escrito con numpy, pone el sonido de guitarra acústica.

## Tocando Zelda

Con la escala de ocarina y el modo guía, la cuerda de la siguiente nota se ilumina y se puede tocar la Canción de Saria de *Zelda: Ocarina of Time*.

[![Tocando la Canción de Saria: cuerdas verticales, una por nota, que toco una a una con el índice](docs/zelda.gif)](https://github.com/laulys/air-harp/raw/main/docs/zelda.mp4)

▶️ [Descargar con sonido](https://github.com/laulys/air-harp/raw/main/docs/zelda.mp4)

## Qué puedes hacer

- **Dibujar cuerdas** juntando pulgar e índice con las dos manos y separándolas. La longitud elige la nota.
- **Tocarlas** cruzándolas con el índice. Cada cruce es una nota; un pase rápido por varias es un rasgueo.
- **Cambiar de escala** y poner de golpe una cuerda por nota, como un arpa.
- **Seguir una melodía**: la cuerda que toca en cada momento se ilumina.
- **Grabar un vídeo** con la imagen limpia y el sonido directo del instrumento.

## Empezar

Necesitas un Mac con webcam y Python 3.12 (`brew install python@3.12`). Está probado en macOS con Apple Silicon y Python 3.12; con versiones más nuevas de Python, MediaPipe puede no instalarse.

**¿Mac Intel?** También funciona. MediaPipe dejó de publicar versiones para Intel, así que `requirements.txt` instala solo las últimas que sí existen (MediaPipe 0.10.21, OpenCV 4.11, numpy 1.x). Hace falta macOS 13 o posterior. La única diferencia que se nota es que los textos de la pantalla salen sin tildes.

**Lo más rápido:** descarga el repositorio y haz doble clic en `arpa.command`. La primera vez instala lo necesario (un par de minutos) y después abre el arpa.

**A mano:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python air_harp.py
```

La primera vez se descarga el modelo de manos de MediaPipe (unos 8 MB) y macOS pide permiso de cámara para la app desde la que lo abres (Terminal, iTerm, VS Code…). Si la cámara no se abre, actívala en **Ajustes del Sistema → Privacidad y seguridad → Cámara**.

## Cómo se toca

| Gesto | Qué pasa |
|---|---|
| Junta bien pulgar e índice con las **dos** manos | Aparece una cuerda nueva entre las dos pinzas |
| Separa o junta las manos sin soltar | La cuerda cambia de longitud; suena un clic suave en cada nota |
| Separa los dedos de una mano | La cuerda se queda flotando donde estaba |
| Cruza una cuerda con el **índice** | Suena, vibra y saltan chispas. Más rápido, más fuerte |
| Vuelve a cruzarla, en cualquier sentido | Suena otra vez: cada cruce es una nota |
| Pasa el índice por varias cuerdas | Suenan todas, en el orden en que las cruzas |
| Junta pulgar e índice con **una** mano y muévela | No suena nada, como si levantaras el dedo. La mano se ve en naranja |
| Mantén una pinza y vuelve a juntar los dedos de la otra mano | Otra cuerda desde el mismo punto, en abanico |

Solo toca el índice: el pulgar y los demás dedos pueden pasar por las cuerdas sin que suenen. Rodear una cuerda por un extremo tampoco la toca.

Para que no salgan cuerdas por accidente, una cuerda nueva solo se queda si aguantas las dos pinzas al menos un cuarto de segundo.

## Teclas

| Tecla | Acción |
|---|---|
| `C` | Borrar todas las cuerdas |
| `Z` | Deshacer la última cuerda |
| `E` | Cambiar de escala |
| `G` | Poner o quitar una cuerda vertical por cada nota de la escala |
| `M` | Modo guía: seguir una melodía nota a nota |
| `R` | Grabar un vídeo con sonido (cuenta atrás de 3 s; `R` otra vez para parar) |
| `S` | Guardar una captura, sin textos |
| `F` | Pantalla completa (`Esc` la quita) |
| `H` | Mostrar u ocultar los textos de ayuda y los nombres de las notas |
| `D` | Mostrar junto a cada mano lo que mide el arpa de la pinza |
| `Q` | Salir (si estabas grabando, el vídeo se guarda) |

## Escalas

`E` cambia de escala. Las cuerdas que ya tienes se quedan donde están y cada una toma la nota que le toca por su longitud.

| Escala | Notas | Para qué |
|---|---|---|
| Pentatónica | Do Re Mi Sol La, de Do3 a Do5 | Suena bien toques lo que toques |
| Mayor | Do Re Mi Fa Sol La Si, de Do3 a Do5 | Melodías |
| Mayor aguda | Do Re Mi Fa Sol La Si, de Do4 a Mi5 | Melodías en el registro de una ocarina |
| Ocarina | Re4 Fa4 La4 Si4 Re5 | Las cinco notas de la ocarina de *Zelda: Ocarina of Time* |

`G` coloca una cuerda vertical por cada nota, la más grave a la izquierda. Para tocar una nota, cruza su cuerda de lado a lado. Para llegar a otra sin tocar las de en medio, junta pulgar e índice mientras mueves la mano, o pasa por debajo de las cuerdas.

También puedes dibujarlas en horizontal, una encima de otra, y rasguearlas de arriba abajo como una guitarra.

## Modo guía

`M` activa la guía de una melodía. Pone su escala y solo las cuerdas de las notas que usa, ilumina la cuerda que toca ahora y, cuando la tocas, pasa a la siguiente. Las notas equivocadas suenan, pero no avanzan. Pulsa `M` otra vez para cambiar de melodía o quitar la guía. Con la guía activa no se dibujan cuerdas nuevas.

Las melodías son archivos de texto en `melodias/`:

```text
# Oda a la alegría (Beethoven)
escala: mayor
Mi4 Mi4 Fa4 Sol4 Sol4 Fa4 Mi4 Re4
Do4 Do4 Re4 Mi4 Mi4 Re4 Re4
```

La primera línea es el título, la segunda la escala (`pentatonica`, `mayor`, `aguda` u `ocarina`) y después van las notas en orden. Para añadir una melodía, crea otro `.txt`. Las que pongas en `melodias/mias/` salen las primeras y no se suben al repositorio.

## Grabar un vídeo

1. Pulsa `H` para quitar los textos de la pantalla y `F` para pantalla completa.
2. Pulsa `R`. Hay 3 segundos de cuenta atrás para colocar las manos.
3. Toca. Pulsa `R` otra vez para parar.

El vídeo queda en `grabaciones/` como `.mp4` (H.264 + AAC, 30 fps), listo para subir a cualquier red. Lleva la imagen limpia: tú, las cuerdas, las chispas y las manos, sin textos, sin nombres de notas y sin la guía. El sonido es el del instrumento directamente, no el del micrófono, así que no se cuela ruido de la habitación ni tu voz.

Para grabar hace falta ffmpeg. Se instala con `requirements.txt` (paquete `imageio-ffmpeg`); si ya tienes uno en el sistema, se usa ese.

## Cómo funciona

- **Manos.** MediaPipe HandLandmarker da 21 puntos por mano en cada frame. La detección corre en un hilo aparte, a la vez que se dibuja el frame anterior, para no perder frames de la cámara.
- **Manos que no lo son.** El modelo a veces toma por mano un hombro o detecta la misma mano dos veces. Se descartan las detecciones duplicadas, las que duran menos de tres frames y las que no tienen forma de mano: cinco comprobaciones sobre la reconstrucción 3D (por ejemplo, que los dedos midan casi lo mismo que la palma), de las que hay que cumplir cuatro.
- **Suavizado.** Un filtro One Euro: suaviza mucho con la mano quieta, para que no tiemble, y poco cuando se mueve rápido, para que no vaya con retraso.
- **Pinza.** Pulgar e índice juntos, medido en tamaños de mano. Con dos manos sujeta los extremos de una cuerda nueva; con una, silencia esa mano.
- **Longitud → nota.** La longitud de la cuerda, en proporción al ancho de la imagen, elige una nota de la escala. Más larga, más grave.
- **Toque.** Una sola regla: cada vez que la yema del índice cruza una cuerda, suena una vez. La velocidad decide el volumen. Si en un pase rápido el dedo cruza varias cuerdas entre dos frames, suenan todas en orden, repartidas en unas centésimas. Si la cámara pierde la mano un instante, al volver cuentan las cuerdas que cruzó entre medias.
- **Sonido.** Cada nota es una cuerda de guitarra acústica construida armónico a armónico: los agudos se apagan antes que los graves y la caja añade cuerpo y un golpecito en el ataque. Se precalcula y se mezcla en tiempo real, con margen para que varias notas a la vez no saturen.
- **Luz.** En reposo, cada cuerda es una línea fina con marcas, como una regla. Al tocarla se abre en varias hebras que vibran, brilla con el color de su nota y suelta chispas.
- **Grabación.** Cada frame ya compuesto va a ffmpeg por otro hilo, a 30 fps constantes, junto con una copia exacta de lo que sale del sintetizador.

Todo está en un solo archivo, [`air_harp.py`](air_harp.py).

## Ajustes

Las constantes del principio de `air_harp.py` llevan cada una su explicación. Las que más se notan:

| Constante | Qué cambia |
|---|---|
| `PINCH_ON`, `PINCH_OFF` | Lo juntos que tienen que estar pulgar e índice para que cuente como pinza, y lo separados para que deje de contar |
| `DRAW_HOLD` | Cuánto hay que aguantar las dos pinzas para que una cuerda nueva se quede |
| `PLUCK_FINGERS` | Qué dedos tocan. Por defecto solo el índice; con `(0, 1, 2, 3, 4)`, los cinco |
| `PINCH_MUTES` | Ponlo en `False` si no quieres que la pinza de una mano la silencie |
| `SMOOTH_MIN_CUTOFF`, `SMOOTH_BETA` | Suavizado de las manos: baja el primero si tiemblan, sube el segundo si van con retraso |
| `HAND_POINTS_MIN`, `HAND_POINTS_OFF` | Lo exigente que es el filtro de manos que no lo son |
| `MASTER_GAIN`, `AUDIO_LATENCY` | Volumen general y colchón de audio. Si el sonido chasquea, sube el segundo |
| `VIDEO_DIM` | Cuánto se oscurece el vídeo de fondo |
| `SCALES` | Las escalas. Añade la tuya con el nombre de cada nota y sus semitonos sobre Do3 |

Los umbrales de la pinza y del filtro de manos salen de medir sesiones reales con una cámara y una persona. Es normal tener que retocarlos para tu cámara, tu luz y tu forma de tocar.

Opciones al arrancar:

```bash
python air_harp.py --camara 1               # otra webcam
python air_harp.py --ancho 960 --alto 540   # menos resolución si va lento
python air_harp.py --escala ocarina         # empezar en otra escala
python air_harp.py --sin-sonido             # sin abrir la salida de audio
```

## Si algo falla

- **No se abre la cámara.** Es el permiso de macOS. Con varias cámaras, prueba `--camara 1`.
- **No suena.** Revisa el volumen y la salida de audio. La terminal avisa si no pudo abrir el audio.
- **El sonido chasquea.** Al salir, la terminal dice si el audio llegó tarde alguna vez. Si es así, sube `AUDIO_LATENCY`.
- **Pierde las manos o sale una mano donde no la hay.** Luz de frente, fondo despejado y las manos a 40–80 cm de la cámara. Al salir, la terminal resume los fps y cuántas detecciones descartó.
- **`R` no graba.** La terminal dice al arrancar si la grabación está disponible. Si falta ffmpeg: `pip install imageio-ffmpeg`.

Para ver qué mide el arpa, `D` enseña los datos de la pinza junto a cada mano. Y con `ARPA_TRAZA=traza.jsonl python air_harp.py` se guarda, frame a frame, lo que devuelve la detección: solo números, ninguna imagen.

## Pruebas

```bash
python tests/test_arpa.py
```

Son 41 pruebas que simulan las manos punto a punto, sin cámara: afinación, escalas, dibujar y descartar cuerdas, cruces lentos, rápidos y repetidos, rasgueos, la pinza, las manos que no lo son, la guía, que el sonido no satura y que la grabación produce un `.mp4` con imagen y sonido.

## Ideas

- Salida MIDI para tocar con los sonidos de Ableton o Logic.
- Loops: que las cuerdas sigan sonando en bucle mientras tocas encima.
- Grabación en vertical (9:16).
- Dos personas a la vez.
