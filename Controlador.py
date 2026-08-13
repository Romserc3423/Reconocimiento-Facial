# Aqui va el codigo del controlador, encargado de manejar la logica de la app y coordinar
# la interaccion entre el modelo y la vista.
#
# La Vista solo sabe capturar frames de la camara y dibujarlos en pantalla; el Modelo solo
# sabe procesar landmarks faciales y decidir si hubo un clic. El Controlador es quien une
# ambas partes: recibe el frame crudo desde la Vista, se lo pasa al Modelo, y con el
# resultado mueve el cursor real y ejecuta el clic del sistema operativo mediante PyAutoGUI.
#
# Precision del seguimiento:
#   - Si el usuario completo la calibracion de 9 puntos, la posicion de la nariz/iris se
#     convierte en coordenadas de pantalla mediante interpolacion por distancia inversa
#     (IDW) sobre los puntos calibrados. Esto compensa la distancia a la camara, la
#     postura del usuario y el centrado del frame.
#   - Sin calibracion se usa un mapeo por centro del frame con correccion de aspecto
#     y zona muerta.
# El modo "mirada" combina el centro de la cabeza (control grueso) con la direccion de
# los ojos (ajuste fino normalizado por el ancho de los ojos y suavizado).

import math
from collections import deque

import cv2
import numpy as np
import pyautogui

from Modelo import DetectorFacial, DetectorClics


# Se desactiva el "failsafe" de PyAutoGUI para poder mover el cursor hasta las esquinas
# de la pantalla sin que la libreria interrumpa la ejecucion con una excepcion de seguridad.
pyautogui.FAILSAFE = False


class ControladorMouseVirtual:
    """
    Controlador principal de la aplicacion. Cada vez que la Vista captura un frame de
    la camara, se lo entrega a procesar_frame(), que devuelve toda la informacion que
    la Vista necesita para actualizar la interfaz (si se detecto rostro, si hubo clic,
    el contador total de clics, etc.), y ademas mueve el mouse real del sistema.
    """

    # --- Parametros de precision del seguimiento --------------------------------
    ZONA_MUERTA = 0.02           # desplazamiento normalizado bajo el cual el cursor no se mueve
    PRE_SUAVIZADO = {"nariz": 0.7, "mirada": 0.7}  # factor EMA sobre el punto de referencia
    # Parametros del modo "mirada" (cabeza + direccion ocular):
    GANANCIA_MIRADA_X = 0.45     # cuanta amplitud aporta la mirada horizontal (unid. de ancho de ojo)
    GANANCIA_MIRADA_Y = 0.35     # idem vertical: algo menor porque la mirada vertical es mas variable
    GAZE_SUAVIZADO = 0.5         # factor EMA sobre el desplazamiento de los iris (reduce temblor)
    # --- Parametros de la calibracion de 9 puntos --------------------------------
    FRAMES_ESTABLES_CALIBRACION = 12      # frames consecutivos "quietos" para capturar un punto
    UMBRAL_VAR_CALIBRACION = 0.0001       # varianza maxima aceptada (std ~= 1% del frame)
    MAX_MUESTRAS_BUFFER = 10              # frames que se promedian para cada captura

    def __init__(self):
        # Instancias del modelo: deteccion facial y logica de clics.
        self.detector_facial = DetectorFacial()
        self.detector_clics = DetectorClics()

        # Resolucion real de la pantalla del usuario (no la de la camara), usada para
        # mapear la posicion relativa de la nariz/ojos a coordenadas absolutas del mouse.
        self.ancho_pantalla, self.alto_pantalla = pyautogui.size()

        # Ultima posicion de cursor calculada; se usa para aplicar el suavizado
        # (evita que el cursor "tiemble" por pequenas variaciones de deteccion).
        self.ultima_x = self.ancho_pantalla / 2
        self.ultima_y = self.alto_pantalla / 2

        # El seguimiento arranca detenido: la camara puede estar visible sin que el
        # cursor se mueva, hasta que el usuario presione "Iniciar seguimiento".
        self.seguimiento_activo = False

        # Pre-suavizado (EMA) del punto de referencia en pixeles, para reducir el ruido
        # antes de amplificarlo con la sensibilidad.
        self._punto_suave_x = None
        self._punto_suave_y = None

        # Suavizado (EMA) del desplazamiento ocular del modo "mirada": los landmarks
        # de los iris son ruidosos, asi que se filtran antes de combinarlos con la cabeza.
        self._gaze_suave_x = None
        self._gaze_suave_y = None

        # --- Estado de la calibracion de 9 puntos ---
        # Cada punto calibrado guarda (fx_norm, fy_norm, sx, sy): la posicion normalizada
        # de la nariz/iris en el frame (0..1) y la posicion de pantalla a la que apuntaba.
        self.calibracion_activa = False
        self.calibracion_completa = False
        self.calibracion_indice = 0
        self.calibracion_progreso = 0.0
        self.calibracion_puntos = [None] * 9
        self._buffer_muestras = deque(maxlen=self.MAX_MUESTRAS_BUFFER)
        self._frames_estables = 0

    # ------------------------------------------------------------------
    # Control del seguimiento y del modelo
    # ------------------------------------------------------------------
    def iniciar_seguimiento(self):
        """Activa el movimiento de cursor y el registro de clics."""
        self.seguimiento_activo = True

    def detener_seguimiento(self):
        """Desactiva el movimiento de cursor y el registro de clics, sin cerrar la camara."""
        self.seguimiento_activo = False

    def actualizar_umbral_parpadeo(self, umbral):
        """Reenvia al modelo el nuevo umbral EAR configurado desde el slider de la Vista."""
        self.detector_clics.actualizar_umbral(umbral)

    def reiniciar_contador_clics(self):
        """Expone hacia la Vista la posibilidad de reiniciar el contador de clics del modelo."""
        self.detector_clics.reiniciar_contador()

    # ------------------------------------------------------------------
    # Calibracion de 9 puntos
    # ------------------------------------------------------------------
    def iniciar_calibracion(self):
        """Prepara el estado para capturar los 9 puntos de calibracion."""
        self.detener_seguimiento()
        self.calibracion_activa = True
        self.calibracion_completa = False
        self.calibracion_indice = 0
        self.calibracion_progreso = 0.0
        self.calibracion_puntos = [None] * 9
        if not hasattr(self, "_buffer_muestras") or self._buffer_muestras is None:
            self._buffer_muestras = deque(maxlen=self.MAX_MUESTRAS_BUFFER)
        self._buffer_muestras.clear()
        self._frames_estables = 0

    def cancelar_calibracion(self):
        """Descarta la calibracion en curso (por ejemplo, al cerrar la ventana con Escape)."""
        self.calibracion_activa = False
        self.calibracion_completa = False
        self.calibracion_indice = 0
        self.calibracion_progreso = 0.0
        self.calibracion_puntos = [None] * 9
        if hasattr(self, "_buffer_muestras") and self._buffer_muestras is not None:
            self._buffer_muestras.clear()
        self._frames_estables = 0

    def calibracion_perder_rostro(self):
        """Reinicia el progreso de captura si el rostro desaparece a mitad de un punto."""
        if self.calibracion_activa:
            self._frames_estables = 0
            self._buffer_muestras.clear()
            self.calibracion_progreso = 0.0

    def _obtener_target_pantalla(self, indice):
        """Devuelve la posicion de pantalla (en px) del punto de calibracion i (0..8)."""
        xs = [int(self.ancho_pantalla * 0.12), self.ancho_pantalla // 2,
              int(self.ancho_pantalla * 0.88)]
        ys = [int(self.alto_pantalla * 0.12), self.alto_pantalla // 2,
              int(self.alto_pantalla * 0.88)]
        fila, col = divmod(indice, 3)
        return xs[col], ys[fila]

    def _alimentar_calibracion(self, fx_norm, fy_norm):
        """
        Alimenta la calibracion con la posicion normalizada (0..1) del punto de
        referencia de cada frame. Cuando la posicion permanece estable durante
        FRAMES_ESTABLES_CALIBRACION frames, captura el punto actual y avanza.
        """
        self._buffer_muestras.append((fx_norm, fy_norm))

        if len(self._buffer_muestras) < self._buffer_muestras.maxlen:
            self.calibracion_progreso = 0.0
            return

        xs = np.array([m[0] for m in self._buffer_muestras])
        ys = np.array([m[1] for m in self._buffer_muestras])
        var_x = float(np.var(xs))
        var_y = float(np.var(ys))

        if var_x < self.UMBRAL_VAR_CALIBRACION and var_y < self.UMBRAL_VAR_CALIBRACION:
            self._frames_estables += 1
        else:
            self._frames_estables = 0

        self.calibracion_progreso = min(
            1.0, self._frames_estables / self.FRAMES_ESTABLES_CALIBRACION
        )

        if self._frames_estables >= self.FRAMES_ESTABLES_CALIBRACION:
            self._capturar_punto_calibracion(float(np.mean(xs)), float(np.mean(ys)))
            self._frames_estables = 0
            self._buffer_muestras.clear()
            self.calibracion_progreso = 0.0

    def _capturar_punto_calibracion(self, fx_norm, fy_norm):
        """Guarda el punto de calibracion actual y, si fue el ultimo, marca la calibracion completa."""
        if self.calibracion_indice >= 9:
            return
        sx, sy = self._obtener_target_pantalla(self.calibracion_indice)
        self.calibracion_puntos[self.calibracion_indice] = (fx_norm, fy_norm, sx, sy)
        self.calibracion_indice += 1
        if self.calibracion_indice >= 9:
            self.calibracion_activa = False
            self.calibracion_completa = True

    # ------------------------------------------------------------------
    # Mapeo posicion de cara -> coordenadas de pantalla
    # ------------------------------------------------------------------
    def _mapear_posicion(self, fx_norm, fy_norm):
        """
        Convierte la posicion normalizada de la nariz/iris en coordenadas de pantalla
        mediante interpolacion por distancia inversa (IDW) sobre los 4 puntos de
        calibracion mas cercanos. Devuelve None si todavia no hay calibracion suficiente.
        """
        puntos = [p for p in self.calibracion_puntos if p is not None]
        if len(puntos) < 4:
            return None

        distancias = []
        for (px, py, sx, sy) in puntos:
            d2 = (px - fx_norm) ** 2 + (py - fy_norm) ** 2
            distancias.append((d2, sx, sy))
        distancias.sort(key=lambda t: t[0])

        cercanos = distancias[:4]
        pesos = [1.0 / (d2 + 1e-9) for d2, _, _ in cercanos]
        suma_pesos = sum(pesos)

        sx = sum(w * s for (_, s, _), w in zip(cercanos, pesos)) / suma_pesos
        sy = sum(w * s for (_, _, s), w in zip(cercanos, pesos)) / suma_pesos
        return sx, sy

    def _obtener_punto_mirada(self, landmarks, ancho, alto):
        """
        Combina el centro de la cabeza (desplazamiento grueso) con la direccion de los
        ojos (ajuste fino) para obtener el punto de referencia del modo "mirada".

        La cabeza se mueve por todo el frame (0..1), mientras que el desplazamiento de
        los iris se expresa en unidades de ancho de ojo (aprox. -0.5..0.5) y se amplifica
        con GANANCIA_MIRADA para que el cursor recorra la pantalla completa sin que el
        ruido de los landmarks oculares se amplifique desproporcionadamente.
        """
        cabeza_x, cabeza_y, gaze_x, gaze_y = self.detector_facial.obtener_mirada(landmarks)

        # Suavizado exponencial del desplazamiento ocular: los iris son los landmarks
        # mas ruidosos, por eso se filtran con un factor propio antes de combinarlos.
        if self._gaze_suave_x is None:
            self._gaze_suave_x, self._gaze_suave_y = float(gaze_x), float(gaze_y)
        else:
            self._gaze_suave_x += (gaze_x - self._gaze_suave_x) * self.GAZE_SUAVIZADO
            self._gaze_suave_y += (gaze_y - self._gaze_suave_y) * self.GAZE_SUAVIZADO

        px_x = cabeza_x * ancho + self._gaze_suave_x * ancho * self.GANANCIA_MIRADA_X
        px_y = cabeza_y * alto + self._gaze_suave_y * alto * self.GANANCIA_MIRADA_Y
        return px_x, px_y

    def _mapeo_fallback(self, fx_norm, fy_norm, ancho_frame, alto_frame, sensibilidad, modo_entrada):
        """
        Mapeo por defecto (sin calibracion): desplazamiento respecto al centro del
        frame, con correccion de aspecto (para que un mismo movimiento fisico recorra
        la misma distancia relativa en horizontal y vertical) y zona muerta para evitar
        micro-temblores.
        """
        desplazamiento_x = (fx_norm - 0.5) * 2.0
        desplazamiento_y = (fy_norm - 0.5) * 2.0 * (ancho_frame / alto_frame)

        desplazamiento_x = self._aplicar_zona_muerta(desplazamiento_x)
        desplazamiento_y = self._aplicar_zona_muerta(desplazamiento_y)

        # Se limita el desplazamiento a [-1, 1] para que el cursor no intente
        # salirse del rango util de la pantalla antes de aplicar el clamp final.
        desplazamiento_x = max(-1.0, min(1.0, desplazamiento_x))
        desplazamiento_y = max(-1.0, min(1.0, desplazamiento_y))

        objetivo_x = (self.ancho_pantalla / 2) + (
            desplazamiento_x * (self.ancho_pantalla / 2) * sensibilidad
        )
        objetivo_y = (self.alto_pantalla / 2) + (
            desplazamiento_y * (self.alto_pantalla / 2) * sensibilidad
        )
        return objetivo_x, objetivo_y

    def _aplicar_zona_muerta(self, valor):
        """
        Zona muerta suave: los desplazamientos muy pequenos (cerca del centro del frame)
        se anulan para que el cursor no tiemble cuando la cabeza esta quieta. La
        transicion es continua, de modo que el centro de la pantalla sigue siendo
        alcanzable.
        """
        if abs(valor) < self.ZONA_MUERTA:
            return 0.0
        return math.copysign((abs(valor) - self.ZONA_MUERTA) / (1 - self.ZONA_MUERTA), valor)

    # ------------------------------------------------------------------
    # Procesamiento de cada frame
    # ------------------------------------------------------------------
    def procesar_frame(self, frame_bgr, modo_entrada, accion_clic, sensibilidad, suavizado,
                       dibujar_malla=False):
        """
        Procesa un frame de la camara (formato BGR, como lo entrega OpenCV).

        Parametros que vienen directo de la Vista/interfaz:
          - modo_entrada: "nariz" o "mirada", define que punto se usa para mover el cursor.
          - accion_clic: "parpadeo" o "guino", define como se detecta el clic.
          - sensibilidad: cuanto se amplifica el movimiento de cursor por cada unidad de
            desplazamiento de la nariz/ojos (viene del slider "Sensibilidad del cursor").
          - suavizado: que tanto se suaviza el movimiento del cursor entre frames (viene
            del slider "Suavizado (anti-temblor)").
          - dibujar_malla: si es True, el resultado incluye los 478 landmarks en pixeles
            para que la Vista dibuje el overlay de la malla facial.

        Devuelve un diccionario con lo que la Vista necesita para actualizar pantalla:
          - landmarks_detectados: bool, si se encontro un rostro en el frame.
          - punto_referencia: (x, y) en pixeles del punto usado (nariz o iris), o None.
          - hubo_clic: bool, True solo en el frame donde se confirma un clic nuevo.
          - total_clics: contador acumulado de clics de toda la sesion.
          - ear_izq / ear_der: valores EAR actuales, utiles para mostrarlos en el log.
          - landmarks_px: lista de (x, y) con los 478 puntos, si dibujar_malla es True.
          - calibracion_indice / calibracion_progreso / calibracion_capturado /
            calibracion_completa: estado de la calibracion para la ventana de calibracion.
        """
        alto, ancho = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        landmarks = self.detector_facial.procesar(frame_rgb)

        resultado = {
            "landmarks_detectados": False,
            "punto_referencia": None,
            "hubo_clic": False,
            "total_clics": self.detector_clics.total_clics,
            "ear_izq": 0.0,
            "ear_der": 0.0,
            "landmarks_px": None,
            "calibracion_indice": self.calibracion_indice,
            "calibracion_capturado": False,
            "calibracion_progreso": self.calibracion_progreso,
            "calibracion_completa": self.calibracion_completa,
        }

        # Si no se detecto ningun rostro en este frame, no hay nada mas que hacer:
        # no se mueve el cursor y no se evaluan clics, para evitar comportamientos raros.
        if landmarks is None:
            return resultado

        resultado["landmarks_detectados"] = True

        # Segun el modo de entrada elegido en la Vista, se obtiene el punto de referencia
        # que se usara para mover el cursor: la punta de la nariz, o la combinacion de
        # centro de la cabeza + direccion de los ojos (mirada real, precisa).
        if modo_entrada == "nariz":
            x_rel, y_rel = self.detector_facial.obtener_punto_nariz(landmarks, ancho, alto)
        else:  # modo_entrada == "mirada"
            try:
                x_rel, y_rel = self._obtener_punto_mirada(landmarks, ancho, alto)
            except IndexError:
                # Si el modelo no incluyera los landmarks de los iris, se cae al
                # centroide de los ojos como referencia gruesa.
                x_rel, y_rel = self.detector_facial.obtener_centro_ojos(landmarks, ancho, alto)

        # Pre-suavizado exponencial del punto de referencia: reduce el ruido de la
        # deteccion antes de que la sensibilidad lo amplifique.
        alpha = self.PRE_SUAVIZADO.get(modo_entrada, 0.7)
        if self._punto_suave_x is None:
            self._punto_suave_x, self._punto_suave_y = float(x_rel), float(y_rel)
        else:
            self._punto_suave_x += (x_rel - self._punto_suave_x) * alpha
            self._punto_suave_y += (y_rel - self._punto_suave_y) * alpha

        x_suave = int(round(self._punto_suave_x))
        y_suave = int(round(self._punto_suave_y))
        resultado["punto_referencia"] = (x_suave, y_suave)

        if dibujar_malla:
            resultado["landmarks_px"] = [
                (int(l.x * ancho), int(l.y * alto)) for l in landmarks
            ]

        ear_izq, ear_der = self.detector_facial.obtener_ear_ambos_ojos(landmarks)
        resultado["ear_izq"] = ear_izq
        resultado["ear_der"] = ear_der

        # Durante la calibracion no se mueve el cursor ni se evaluan clics: cada frame
        # se usa para alimentar el capturador de puntos de la calibracion.
        if self.calibracion_activa:
            fx_norm = self._punto_suave_x / ancho
            fy_norm = self._punto_suave_y / alto
            indice_previo = self.calibracion_indice
            self._alimentar_calibracion(fx_norm, fy_norm)
            resultado["calibracion_indice"] = self.calibracion_indice
            resultado["calibracion_capturado"] = self.calibracion_indice > indice_previo
            resultado["calibracion_progreso"] = self.calibracion_progreso
            resultado["calibracion_completa"] = self.calibracion_completa
            return resultado

        # El movimiento de cursor y la deteccion de clics solo ocurren si el usuario
        # presiono "Iniciar seguimiento"; asi la camara puede mostrarse sin tomar el
        # control del mouse real de la computadora.
        if self.seguimiento_activo:
            self._mover_cursor(x_suave, ancho, y_suave, alto, sensibilidad, suavizado,
                               modo_entrada)

            hubo_clic = self.detector_clics.evaluar(ear_izq, ear_der, accion_clic)
            if hubo_clic:
                pyautogui.click()
                resultado["hubo_clic"] = True
                resultado["total_clics"] = self.detector_clics.total_clics

        return resultado

    def _mover_cursor(self, x_rel, ancho_frame, y_rel, alto_frame, sensibilidad, suavizado,
                      modo_entrada):
        """
        Convierte la posicion relativa dentro del frame de la camara en coordenadas
        absolutas de la pantalla y mueve el cursor. Si hay calibracion completada se usa
        el mapeo calibrado (IDW); si no, el mapeo por centro de frame. Sobre el objetivo
        se aplica el suavizado exponencial entre frames.
        """
        fx_norm = x_rel / ancho_frame
        fy_norm = y_rel / alto_frame

        objetivo = self._mapear_posicion(fx_norm, fy_norm)
        if objetivo is None:
            objetivo = self._mapeo_fallback(fx_norm, fy_norm, ancho_frame, alto_frame,
                                            sensibilidad, modo_entrada)
        objetivo_x, objetivo_y = objetivo

        # Se limitan las coordenadas para que el cursor nunca intente salir de la pantalla
        objetivo_x = max(0, min(self.ancho_pantalla - 1, objetivo_x))
        objetivo_y = max(0, min(self.alto_pantalla - 1, objetivo_y))

        # Suavizado exponencial: entre mas alto el valor de suavizado, mas lento y estable
        # se movera el cursor (mezcla mas de la posicion anterior que de la nueva)
        nueva_x = self.ultima_x + (objetivo_x - self.ultima_x) * (1 - suavizado)
        nueva_y = self.ultima_y + (objetivo_y - self.ultima_y) * (1 - suavizado)

        self.ultima_x, self.ultima_y = nueva_x, nueva_y
        pyautogui.moveTo(nueva_x, nueva_y)
