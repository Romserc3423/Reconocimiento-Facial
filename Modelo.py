# Aqui va el codigo del modelo, encargado de manejar los datos y la logica de negocio de la app.
#
# NOTA IMPORTANTE SOBRE MEDIAPIPE:
# La API antigua "mp.solutions.face_mesh" (usada en versiones viejas de MediaPipe) fue
# descontinuada por Google. Las versiones actuales de mediapipe que todavia se pueden
# instalar por pip ya no la incluyen, por eso este archivo usa la API nueva y soportada:
# "MediaPipe Tasks" (mp.tasks.vision.FaceLandmarker). Los indices de los landmarks (nariz,
# ojos) son los mismos que en la API vieja, asi que la logica de EAR y de puntos de
# referencia no cambia, solo cambia como se obtiene el objeto "landmarks".
#
# Este archivo contiene dos clases:
#   - DetectorFacial: inicializa FaceLandmarker, descarga el modelo si hace falta, procesa
#     cada frame y calcula el EAR (Eye Aspect Ratio) de cada ojo.
#   - DetectorClics: usa esos valores EAR para decidir si el usuario parpadeo o guineo,
#     y lleva el contador total de clics registrados durante la sesion.

import math
import os
import time
import urllib.request
from collections import deque

import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)


# Indices de landmarks usados para reconstruir cada ojo. Cada ojo se describe con 6
# puntos: dos extremos (izquierda/derecha del ojo) y cuatro puntos de los parpados
# (dos arriba, dos abajo), en el orden que necesita la formula clasica del EAR. Estos
# indices son los mismos en la malla de 478 puntos que entrega FaceLandmarker.
OJO_IZQUIERDO = [362, 385, 387, 263, 373, 380]
OJO_DERECHO = [33, 160, 158, 133, 153, 144]

# Landmark de la punta de la nariz, usado como referencia cuando el modo de entrada es "nariz"
PUNTA_NARIZ = 1

# Landmarks de los centros de los iris (derecho e izquierdo del sujeto). FaceLandmarker
# devuelve 478 puntos: los ultimos 10 (468 a 477) son los dos iris. Usar el promedio de
# los centros de los iris (468 y 473) es una estimacion de mirada MUCHO mas precisa que
# el centroide de los ojos, porque el iris se desplaza cuando el usuario mueve los ojos
# sin mover la cabeza.
CENTRO_IRIS_DERECHO = 468
CENTRO_IRIS_IZQUIERDO = 473

# Conectividades de la malla facial (indices estandar de MediaPipe FaceMesh). Se usan en
# la Vista para dibujar el overlay de la malla sobre el frame de la camara.
MALLA_FACE_OVAL = [
    (10, 338), (338, 297), (297, 332), (332, 284), (284, 251), (251, 389), (389, 356),
    (356, 454), (454, 323), (323, 361), (361, 288), (288, 397), (397, 365), (365, 379),
    (379, 378), (378, 400), (400, 377), (377, 152), (152, 148), (148, 176), (176, 149),
    (149, 150), (150, 136), (136, 172), (172, 58), (58, 132), (132, 93), (93, 234),
    (234, 127), (127, 162), (162, 21), (21, 54), (54, 103), (103, 67), (67, 109), (109, 10),
]
MALLA_LABIOS = [
    (61, 146), (146, 91), (91, 181), (181, 84), (84, 17), (17, 314), (314, 405),
    (405, 321), (321, 375), (375, 291), (61, 185), (185, 40), (40, 39), (39, 37),
    (37, 0), (0, 267), (267, 269), (269, 270), (270, 409), (409, 291),
    (78, 95), (95, 88), (88, 178), (178, 87), (87, 14), (14, 317), (317, 402),
    (402, 318), (318, 324), (324, 308), (78, 191), (191, 80), (80, 81), (81, 82),
    (82, 13), (13, 312), (312, 311), (311, 310), (310, 415), (415, 308),
]
MALLA_OJO_IZQUIERDO = [
    (263, 249), (249, 390), (390, 373), (373, 374), (374, 380), (380, 381), (381, 382),
    (382, 362), (263, 466), (466, 388), (388, 387), (387, 386), (386, 385), (385, 384),
    (384, 398), (398, 362),
]
MALLA_OJO_DERECHO = [
    (33, 7), (7, 163), (163, 144), (144, 145), (145, 153), (153, 154), (154, 155),
    (155, 133), (33, 246), (246, 161), (161, 160), (160, 159), (159, 158), (158, 157),
    (157, 173), (173, 133),
]
MALLA_CEJA_IZQUIERDA = [
    (276, 283), (283, 282), (282, 295), (295, 285), (300, 293), (293, 334), (334, 296),
    (296, 336),
]
MALLA_CEJA_DERECHA = [
    (46, 53), (53, 52), (52, 65), (65, 55), (70, 63), (63, 105), (105, 66), (66, 107),
]
MALLA_NARIZ = [
    (168, 6), (6, 197), (197, 195), (195, 5), (5, 4), (4, 45), (45, 220), (220, 115),
    (115, 48), (4, 275), (275, 440), (440, 344), (344, 278), (168, 2), (2, 97), (97, 98),
    (98, 129), (168, 1), (1, 19), (19, 94), (94, 17),
]
MALLA_IRIS_DERECHO = [(468, 469), (469, 470), (470, 471), (471, 472), (472, 468)]
MALLA_IRIS_IZQUIERDO = [(473, 474), (474, 475), (475, 476), (476, 477), (477, 473)]

# Modelo entrenado que necesita FaceLandmarker. Se descarga una sola vez y se guarda
# junto a este archivo, para no tener que descargarlo en cada ejecucion del programa.
_URL_MODELO = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
_RUTA_MODELO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")


def _asegurar_modelo_descargado():
    """
    Verifica si el archivo del modelo (face_landmarker.task) ya existe en la carpeta
    del proyecto; si no existe, lo descarga desde los servidores de Google. Esto solo
    ocurre la primera vez que se ejecuta el programa en una maquina nueva.
    """
    if not os.path.exists(_RUTA_MODELO):
        urllib.request.urlretrieve(_URL_MODELO, _RUTA_MODELO)
    return _RUTA_MODELO


class DetectorFacial:
    """
    Procesa cada frame de la camara con MediaPipe FaceLandmarker (API Tasks) y extrae
    la informacion que el resto de la app necesita: posicion de la nariz, posicion
    aproximada de la mirada (centro de los iris) y el EAR de cada ojo.
    """

    def __init__(self):
        ruta_modelo = _asegurar_modelo_descargado()

        # RunningMode.VIDEO le indica a FaceLandmarker que va a recibir una secuencia
        # de frames de una fuente en vivo (la webcam), en vez de una sola imagen suelta.
        # Esto exige pasar una marca de tiempo creciente en cada llamada a detect_for_video.
        opciones = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ruta_modelo),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
        )
        self.detector = FaceLandmarker.create_from_options(opciones)

        # Contador simple usado como marca de tiempo (en milisegundos "logicos"); solo
        # necesita ser creciente entre llamadas, no representar un reloj real.
        self._marca_tiempo_ms = 0

    def procesar(self, frame_rgb):
        """
        Recibe un frame en formato RGB (numpy array) y devuelve la lista de landmarks
        del primer rostro detectado (478 puntos), o None si no se detecto ningun rostro.
        """
        imagen_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        self._marca_tiempo_ms += 1
        resultado = self.detector.detect_for_video(imagen_mp, self._marca_tiempo_ms)

        if not resultado.face_landmarks:
            return None

        # Solo tomamos el primer rostro detectado (num_faces=1). A diferencia de la
        # API vieja, aqui "landmarks" ya es directamente una lista de puntos, no un
        # objeto con un atributo ".landmark".
        return resultado.face_landmarks[0]

    def obtener_punto_nariz(self, landmarks, ancho, alto):
        """
        Convierte la coordenada normalizada (0.0 a 1.0) de la punta de la nariz en una
        coordenada en pixeles, usando el ancho y alto reales del frame de la camara.
        """
        punto = landmarks[PUNTA_NARIZ]
        return int(punto.x * ancho), int(punto.y * alto)

    def obtener_centro_ojos(self, landmarks, ancho, alto):
        """
        Devuelve el centroide de los 12 landmarks de ambos ojos (6 por ojo), en pixeles.
        Se usa como referencia de "mirada" de respaldo: al promediar mas puntos que solo
        las esquinas, la estimacion es mas estable frente al ruido de deteccion.
        """
        puntos = [landmarks[i] for i in OJO_IZQUIERDO + OJO_DERECHO]
        x = int((sum(p.x for p in puntos) / len(puntos)) * ancho)
        y = int((sum(p.y for p in puntos) / len(puntos)) * alto)
        return x, y

    def obtener_mirada(self, landmarks):
        """
        Estima la mirada separando el movimiento de la cabeza del movimiento de los ojos.

        Devuelve (cabeza_x, cabeza_y, gaze_x, gaze_y):
          - cabeza_x / cabeza_y: centro de ambos ojos en el frame (0..1). Sigue a la
            cabeza y sirve de desplazamiento grueso.
          - gaze_x / gaze_y: desplazamiento del centro del iris respecto al centro de
            su propio ojo, normalizado por el ancho de ese ojo (aprox. -0.5..0.5).
            Sigue a los ojos y es robusto frente a la distancia a la camara.

        Al combinar ambos (en el Controlador) el cursor responde con suavidad tanto al
        mover la cabeza (control grueso) como a la mirada real (ajuste fino), evitando
        que el ruido de los landmarks del iris se amplifique directamente.
        """
        puntos_izq = [landmarks[i] for i in OJO_IZQUIERDO]
        puntos_der = [landmarks[i] for i in OJO_DERECHO]

        centro_izq_x = sum(p.x for p in puntos_izq) / 6.0
        centro_izq_y = sum(p.y for p in puntos_izq) / 6.0
        centro_der_x = sum(p.x for p in puntos_der) / 6.0
        centro_der_y = sum(p.y for p in puntos_der) / 6.0

        ancho_izq = math.hypot(
            landmarks[OJO_IZQUIERDO[0]].x - landmarks[OJO_IZQUIERDO[3]].x,
            landmarks[OJO_IZQUIERDO[0]].y - landmarks[OJO_IZQUIERDO[3]].y,
        )
        ancho_der = math.hypot(
            landmarks[OJO_DERECHO[0]].x - landmarks[OJO_DERECHO[3]].x,
            landmarks[OJO_DERECHO[0]].y - landmarks[OJO_DERECHO[3]].y,
        )

        def offset_iris(centro_x, centro_y, ancho_ojo, indice_iris):
            if ancho_ojo == 0:
                return 0.0, 0.0
            iris = landmarks[indice_iris]
            return (iris.x - centro_x) / ancho_ojo, (iris.y - centro_y) / ancho_ojo

        off_izq_x, off_izq_y = offset_iris(
            centro_izq_x, centro_izq_y, ancho_izq, CENTRO_IRIS_IZQUIERDO
        )
        off_der_x, off_der_y = offset_iris(
            centro_der_x, centro_der_y, ancho_der, CENTRO_IRIS_DERECHO
        )

        # Direccion de la mirada = promedio de ambos ojos; suavizar aqui evita que el
        # ruido de un solo ojo desvie la estimacion.
        gaze_x = (off_izq_x + off_der_x) / 2.0
        gaze_y = (off_izq_y + off_der_y) / 2.0

        cabeza_x = (centro_izq_x + centro_der_x) / 2.0
        cabeza_y = (centro_izq_y + centro_der_y) / 2.0

        return cabeza_x, cabeza_y, gaze_x, gaze_y

    def calcular_ear(self, landmarks, indices_ojo):
        """
        Calcula el EAR (Eye Aspect Ratio) de un ojo a partir de sus 6 landmarks.
        El EAR compara la altura del ojo (distancias verticales) con su ancho
        (distancia horizontal). Cuando el ojo se cierra, la altura baja y el EAR
        cae de forma abrupta, lo que permite detectar el parpadeo.
        """
        puntos = [np.array([landmarks[i].x, landmarks[i].y]) for i in indices_ojo]
        p1, p2, p3, p4, p5, p6 = puntos

        distancia_vertical_1 = np.linalg.norm(p2 - p6)
        distancia_vertical_2 = np.linalg.norm(p3 - p5)
        distancia_horizontal = np.linalg.norm(p1 - p4)

        if distancia_horizontal == 0:
            return 0.0

        return (distancia_vertical_1 + distancia_vertical_2) / (2.0 * distancia_horizontal)

    def obtener_ear_ambos_ojos(self, landmarks):
        """
        Devuelve una tupla (ear_izquierdo, ear_derecho) con el valor EAR de cada ojo
        en el frame actual. DetectorClics usa estos dos valores para distinguir entre
        un parpadeo (ambos ojos cerrados) y un guino (un solo ojo cerrado).
        """
        ear_izq = self.calcular_ear(landmarks, OJO_IZQUIERDO)
        ear_der = self.calcular_ear(landmarks, OJO_DERECHO)
        return ear_izq, ear_der


class DetectorClics:
    """
    Decide, cuadro a cuadro, si el usuario acaba de hacer clic, en base al EAR de los
    ojos y a la accion de clic configurada en la Vista ("parpadeo" o "guino").
    Tambien mantiene el contador total de clics de la sesion.

    Para que los clicks se detecten bien con cualquier persona, distancia o iluminacion:
      - Umbral relativo: cada ojo mantiene una "linea base" del EAR cuando esta abierto
        (EMA que solo se actualiza con el ojo abierto). Un ojo se considera cerrado
        cuando su EAR cae por debajo de un porcentaje de esa base, y no de un valor fijo:
        asi un EAR abierto de 0.20 o de 0.40 se detecta igual de bien.
      - Histeresis: para reabrir el ojo el EAR debe subir por encima del 85% de la base,
        evitando que el estado oscile alrededor del umbral.
      - Frames de confirmacion: el cierre debe sostenerse frames_confirmacion frames
        consecutivos antes de registrar el clic (filtra parpadeos de un solo frame por
        ruido de deteccion).
      - Cooldown temporal entre clic y clic para que un solo gesto no registre dos clics.
    """

    ALPHA_BASELINE = 0.1        # que tan rapido se adapta la linea base del ojo abierto
    RATIO_ABRIR = 0.85          # histeresis: para "abrir", el EAR debe superar el 85% de la base
    RATIO_CIERRE_MIN = 0.55     # ratio de cierre cuando el slider de umbral esta en 0.1
    RATIO_CIERRE_MAX = 0.75     # ratio de cierre cuando el slider de umbral esta en 0.3
    COOLDOWN_CLIC = 0.35        # segundos minimos entre dos clics

    def __init__(self, umbral_ear=0.18, frames_confirmacion=2):
        # Valor del slider "Umbral de parpadeo (EAR)". Ya no es un umbral absoluto:
        # define que porcentaje del EAR de linea base cuenta como "ojo cerrado"
        # (ver _ratio_cierre). Se actualiza en tiempo real desde la Vista.
        self.umbral_ear = umbral_ear

        # Cantidad de frames consecutivos que el gesto debe sostenerse antes de
        # confirmar el clic. Evita que un parpadeo de un solo frame (ruido) registre clic.
        self.frames_confirmacion = frames_confirmacion

        self.contador_frames_cerrado = 0
        self.total_clics = 0

        # Bandera que evita registrar varios clics mientras el ojo sigue cerrado;
        # solo se vuelve a habilitar cuando el ojo se abre de nuevo.
        self.clic_en_curso = False

        # Linea base adaptativa del EAR "abierto" de cada ojo. Se inicializa con el
        # primer valor observado y luego se ajusta solo mientras el ojo esta abierto.
        self._baseline_izq = None
        self._baseline_der = None

        # Estado "abierto/cerrado" de cada ojo, con histeresis.
        self._abierto_izq = True
        self._abierto_der = True

        # Momento (epoch) del ultimo clic confirmado, para aplicar el cooldown.
        self._ultimo_clic_tiempo = 0.0

    def actualizar_umbral(self, nuevo_umbral):
        """Actualiza el valor del slider; el ratio de cierre se recalcula en cada frame."""
        self.umbral_ear = nuevo_umbral

    def _ratio_cierre(self):
        """
        Convierte el valor del slider (0.1..0.3) en el porcentaje de la linea base
        bajo el cual el ojo se considera cerrado. Un slider mas alto = mas sensible
        (se detecta incluso un cierre parcial); mas bajo = requiere cerrar casi del todo.
        """
        t = (self.umbral_ear - 0.1) / 0.2
        t = max(0.0, min(1.0, t))
        return self.RATIO_CIERRE_MIN + t * (self.RATIO_CIERRE_MAX - self.RATIO_CIERRE_MIN)

    def evaluar(self, ear_izq, ear_der, accion_clic):
        """
        Analiza el EAR de ambos ojos en el frame actual y determina si corresponde
        registrar un clic nuevo, segun la accion configurada:
          - "parpadeo": clic cuando AMBOS ojos estan cerrados.
          - "guino": clic cuando UN SOLO ojo esta cerrado y el otro sigue abierto.
        Devuelve True unicamente en el frame donde se confirma el clic (no en cada
        frame que el ojo permanece cerrado).
        """
        # El primer frame solo establece la linea base inicial; los clics se habilitan
        # a partir del segundo.
        if self._baseline_izq is None:
            self._baseline_izq = ear_izq
            self._baseline_der = ear_der
            return False

        ratio = self._ratio_cierre()

        # Histeresis por ojo + actualizacion de la linea base (solo con el ojo abierto,
        # para que un cierre no contamine la referencia del "abierto").
        if ear_izq < self._baseline_izq * ratio:
            self._abierto_izq = False
        elif ear_izq > self._baseline_izq * self.RATIO_ABRIR:
            self._abierto_izq = True
            self._baseline_izq += (ear_izq - self._baseline_izq) * self.ALPHA_BASELINE
        if ear_der < self._baseline_der * ratio:
            self._abierto_der = False
        elif ear_der > self._baseline_der * self.RATIO_ABRIR:
            self._abierto_der = True
            self._baseline_der += (ear_der - self._baseline_der) * self.ALPHA_BASELINE

        ojo_izq_cerrado = not self._abierto_izq
        ojo_der_cerrado = not self._abierto_der

        if accion_clic == "parpadeo":
            ojos_en_posicion_de_clic = ojo_izq_cerrado and ojo_der_cerrado
        else:  # accion_clic == "guino"
            ojos_en_posicion_de_clic = ojo_izq_cerrado != ojo_der_cerrado

        if ojos_en_posicion_de_clic:
            self.contador_frames_cerrado += 1
        else:
            self.contador_frames_cerrado = 0
            self.clic_en_curso = False

        hay_clic_nuevo = (
            self.contador_frames_cerrado >= self.frames_confirmacion
            and not self.clic_en_curso
        )

        if hay_clic_nuevo:
            # El clic solo se confirma si respeto el tiempo minimo entre clics.
            self.clic_en_curso = True  # evita reintentos dentro del mismo cierre
            ahora = time.time()
            if ahora - self._ultimo_clic_tiempo >= self.COOLDOWN_CLIC:
                self.total_clics += 1
                self._ultimo_clic_tiempo = ahora
                return True

        return False

    def reiniciar_contador(self):
        """Reinicia el contador de clics a cero, por ejemplo al presionar 'Reset clics'."""
        self.total_clics = 0
