# Aqui importamos tkinter para poder crear la interfaz visual que se mostrará en la pantalla del usuario
import tkinter as tk
from tkinter import ttk


# Librerías necesarias que se estarán usando para el seguimiento facial y el control del mouse
import cv2
import time
from PIL import Image, ImageTk
import mediapipe as mp
import pyautogui
import numpy as np

# Controlador: coordina la deteccion facial del Modelo con lo que se muestra en esta Vista
from Controlador import ControladorMouseVirtual
# Conectividades de la malla facial para dibujar el overlay real de MediaPipe sobre el video
from Modelo import (
    MALLA_FACE_OVAL,
    MALLA_LABIOS,
    MALLA_OJO_IZQUIERDO,
    MALLA_OJO_DERECHO,
    MALLA_CEJA_IZQUIERDA,
    MALLA_CEJA_DERECHA,
    MALLA_NARIZ,
    MALLA_IRIS_IZQUIERDO,
    MALLA_IRIS_DERECHO,
)

# Paleta de colores 
#Se usa un diccionario para definir los colores que se usarán en la interfaz, esto nos permite cambiar los colores de una maneera mas sencilla y rápida, ya que solo tenemos que cambiar el valor en el diccionario y se reflejará en toda la interfaz
COLORS = {
    "bg_app": "#eef0f2",
    "panel": "#ffffff",
    "border": "#d6dadf",
    "text": "#23272b",
    "text_dim": "#6b7176",
    "accent": "#2d6cdf",
    "accent_dark": "#1e4fae",
    "ok": "#2e8b47",
    "warn": "#d98c11",
    "cam_bg": "#14171a",
    "cam_line": "#2a2e33",
    "titlebar": "#2b2e33",
}


class CalibrationWindow(tk.Toplevel):
    """
    Ventana a pantalla completa que guia la calibracion de 9 puntos. Muestra los 9
    objetivos (en las posiciones exactas de pantalla donde el cursor debe llegar) y
    resalta el punto actual. Cada frame la aplicacion principal le informa el progreso
    de captura con actualizar(); cuando el usuario mantiene la nariz/mirada quieta el
    tiempo suficiente, el controlador captura el punto y el indice avanza solo.
    """

    def __init__(self, master):
        super().__init__(master)
        # -fullscreen ya elimina los bordes de la ventana; no debe combinarse con
        # overrideredirect(True) porque Tkinter los considera incompatibles.
        self.attributes("-fullscreen", True)
        self.attributes("-topmost", True)
        self.configure(bg="#0d0f11")

        self._canvas = tk.Canvas(self, bg="#0d0f11", highlightthickness=0)
        self._canvas.pack(fill="both", expand=True)

        self._indice_actual = 0
        self._progreso = 0.0
        self._targets = self._calcular_targets()

        self.bind("<Escape>", lambda e: self.destroy())
        self._dibujar()

    def _calcular_targets(self):
        ancho = self.winfo_screenwidth()
        alto = self.winfo_screenheight()
        xs = [int(ancho * 0.12), ancho // 2, int(ancho * 0.88)]
        ys = [int(alto * 0.12), alto // 2, int(alto * 0.88)]
        return [(xs[c], ys[r]) for r in range(3) for c in range(3)]

    def _dibujar(self):
        c = self._canvas
        c.delete("all")
        for i, (x, y) in enumerate(self._targets):
            if i < self._indice_actual:
                color, radio = "#2e8b47", 16
            elif i == self._indice_actual:
                color, radio = "#e74c3c", 22
            else:
                color, radio = "#3a4048", 12
            c.create_oval(x - radio, y - radio, x + radio, y + radio,
                          outline=color, width=3)
        c.create_text(
            self.winfo_screenwidth() // 2, 40,
            text=f"Calibración {min(self._indice_actual + 1, 9)}/9",
            fill="#eeeeee", font=("Segoe UI", 18, "bold"),
        )
        c.create_text(
            self.winfo_screenwidth() // 2, 75,
            text="Mira fijamente al punto rojo y mantén la posición hasta que avance.   [Esc] cancelar",
            fill="#9aa0a6", font=("Segoe UI", 11),
        )
        self._dibujar_progreso()

    def _dibujar_progreso(self):
        c = self._canvas
        c.delete("barra")
        if self._indice_actual >= 9:
            return
        x, y = self._targets[self._indice_actual]
        ancho_barra = 120
        c.create_rectangle(x - ancho_barra // 2, y + 40, x + ancho_barra // 2, y + 50,
                           outline="#3a4048", fill="#0d0f11", tags="barra")
        fin = x - ancho_barra // 2 + ancho_barra * self._progreso
        c.create_rectangle(x - ancho_barra // 2, y + 40, fin, y + 50,
                           fill="#e74c3c", tags="barra")

    def actualizar(self, indice, capturado, progreso):
        """Actualiza la vista segun el estado de captura reportado por el controlador."""
        if indice != self._indice_actual:
            self._indice_actual = min(indice, 8)
            self._dibujar()
        elif capturado or abs(progreso - self._progreso) >= 0.05:
            self._progreso = progreso
            self._dibujar_progreso()


class MouseVirtualApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Mouse Virtual - Control por Nariz / Mirada")
        self.geometry("960x600")
        self.configure(bg=COLORS["bg_app"])
        self.resizable(False, False)

        self.modo_entrada = tk.StringVar(value="nariz")
        self.accion_clic = tk.StringVar(value="parpadeo")

        # Variables numericas ligadas a los sliders de la derecha. Se guardan como
        # atributos porque el Controlador las necesita en cada frame para saber que
        # tan sensible/suave debe ser el movimiento del cursor y donde esta el umbral
        # de parpadeo.
        self.var_sensibilidad = tk.DoubleVar(value=6.5)
        self.var_suavizado = tk.DoubleVar(value=0.35)
        self.var_umbral_parpadeo = tk.DoubleVar(value=0.18)

        # Texto del contador de clics que se muestra en la barra de herramientas
        self.var_texto_clics = tk.StringVar(value="Clics: 0")

        # Estado de la camara y de la malla facial (overlay opcional)
        self.var_estado_cam = tk.StringVar(value="● Cámara activa")
        self.var_mostrar_malla = tk.BooleanVar(value=False)

        # Instancia del controlador: es quien recibe cada frame y decide si hay que
        # mover el cursor o registrar un clic (ver Controlador.py)
        self.controlador = ControladorMouseVirtual()

        # Estado de la cámara web
        self.cam_ancho = 520
        self.cam_alto = 390
        self.cap = None
        self.cam_activa = False
        self.cam_imagen_actual = None  # referencia para que Tkinter no la borre (garbage collector)
        self._ultimo_tiempo_frame = None

        # Ventana de calibracion (None mientras no se este calibrando)
        self._ventana_calibracion = None
        self._calib_labels = []  # etiquetas del grid de calibracion, para actualizarlo en vivo

        self._build_titlebar()
        self._build_toolbar()

        main = tk.Frame(self, bg=COLORS["panel"])
        main.pack(fill="both", expand=True, padx=1, pady=(0, 1))

        self._build_cam_panel(main)
        self._build_control_panel(main)

        # La camara se abre tras arrancar el mainloop para que la ventana se dibuje al
        # instante y muestre "Iniciando camara..." aunque el dispositivo tarde en abrir.
        self.after(60, self._iniciar_camara)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    def _build_titlebar(self):
        bar = tk.Frame(self, bg=COLORS["titlebar"], height=34)
        bar.pack(fill="x")
        tk.Label(
            bar, text="●", fg="#8fd694", bg=COLORS["titlebar"],
            font=("Segoe UI", 10)
        ).pack(side="left", padx=(10, 4), pady=6)
        tk.Label(
            bar, text="Mouse Virtual - Control por Nariz / Mirada",
            fg="#eeeeee", bg=COLORS["titlebar"], font=("Segoe UI", 10)
        ).pack(side="left", pady=6)

    def _build_toolbar(self):
        bar = tk.Frame(self, bg="#f7f8f9", height=44,
                        highlightbackground=COLORS["border"], highlightthickness=1)
        bar.pack(fill="x")

        tk.Button(
            bar, text="▶ Iniciar seguimiento", bg=COLORS["accent"], fg="white",
            relief="flat", font=("Segoe UI", 10, "bold"), padx=12, pady=5,
            command=self._iniciar_seguimiento
        ).pack(side="left", padx=(10, 6), pady=6)

        tk.Button(
            bar, text="■ Detener", bg="white", fg="#c0392b",
            relief="solid", bd=1, font=("Segoe UI", 10), padx=12, pady=4,
            command=self._detener_seguimiento
        ).pack(side="left", padx=6, pady=6)

        tk.Button(
            bar, text="◎ Calibrar (9 pts)", bg="white", fg=COLORS["accent_dark"],
            relief="solid", bd=1, font=("Segoe UI", 10, "bold"), padx=12, pady=4,
            command=self._iniciar_calibracion
        ).pack(side="left", padx=6, pady=6)

        chip = tk.Frame(bar, bg="#e7f6ea", highlightbackground="#bfe3c7",
                         highlightthickness=1)
        chip.pack(side="right", padx=10, pady=8)
        tk.Label(chip, textvariable=self.var_estado_cam, bg="#e7f6ea",
                  fg=COLORS["ok"], font=("Segoe UI", 9), padx=8, pady=2).pack()

        # Chip con el contador de clics. Usa textvariable para actualizarse solo cada
        # vez que var_texto_clics cambia, sin necesidad de volver a crear el widget.
        chip_clics = tk.Frame(bar, bg="#e8f0fe", highlightbackground="#bcd3fb",
                               highlightthickness=1)
        chip_clics.pack(side="right", padx=6, pady=8)
        tk.Label(chip_clics, textvariable=self.var_texto_clics, bg="#e8f0fe",
                  fg=COLORS["accent_dark"], font=("Segoe UI", 9, "bold"),
                  padx=8, pady=2).pack()

    # ------------------------------------------------------------------
    def _build_cam_panel(self, parent):
        panel = tk.Frame(parent, bg=COLORS["cam_bg"], width=560)
        panel.pack(side="left", fill="both", padx=(0, 0), pady=0)
        panel.pack_propagate(False)

        cam_frame = tk.Frame(panel, bg="#0d0f11", highlightbackground=COLORS["cam_line"],
                              highlightthickness=1)
        cam_frame.pack(fill="x", padx=14, pady=(14, 0))

        self.cam_canvas = tk.Canvas(cam_frame, width=self.cam_ancho, height=self.cam_alto,
                                     bg="#0d0f11", highlightthickness=0)
        self.cam_canvas.pack()
        # Texto que se muestra mientras la cámara no ha entregado ningún frame todavía
        self.cam_canvas_texto = self.cam_canvas.create_text(
            self.cam_ancho / 2, self.cam_alto / 2, text="Iniciando cámara...",
            fill="#6b7176", font=("Segoe UI", 11)
        )
        self.cam_canvas_imagen_id = None  # id del create_image, se crea al llegar el primer frame

        tk.Label(cam_frame, text="webcam0", fg="#8fd694", bg="#0d0f11",
                 font=("Consolas", 8)).place(x=6, y=4)
        self.lbl_cam_fps = tk.Label(cam_frame, text="", fg="#8fd694", bg="#0d0f11",
                                     font=("Consolas", 8))
        self.lbl_cam_fps.place(x=400, y=4)

        tk.Label(panel, text="MediaPipe FaceLandmarker · nariz = lm 1 · iris = lm 468/473",
                 fg="#9aa0a6", bg=COLORS["cam_bg"], font=("Consolas", 9)).pack(pady=6)

        self.console = tk.Text(panel, height=6, bg="#0d0f11", fg="#9fe39f",
                                font=("Consolas", 9), relief="flat",
                                highlightbackground=COLORS["cam_line"],
                                highlightthickness=1)
        self.console.pack(fill="x", padx=14, pady=(0, 14))
        self._log("[INFO] interfaz lista")
        self._log("[INFO] MediaPipe FaceLandmarker · modelo face_landmarker.task (478 puntos)")
        self._log("[INFO] modo por defecto: nariz · clic: parpadeo")
        self._log("[INFO] usa 'Calibrar' para un seguimiento mas preciso")

    # ------------------------------------------------------------------
    # Cámara web (OpenCV -> Tkinter)
    # ------------------------------------------------------------------
    def _iniciar_camara(self):
        """
        Abre la webcam (índice 0) y arranca el ciclo de actualización de frames.
        En Windows el backend MSMF (por defecto) puede quedarse colgado abriendo la
        camara si esta ocupada por otra aplicacion; por eso se intenta primero con
        DirectShow (CAP_DSHOW), que abre mas rapido y devuelve el control enseguida,
        y solo si falla se prueba el backend por defecto.
        """
        self.cap = None
        for backend in (cv2.CAP_DSHOW, None):
            try:
                cap = cv2.VideoCapture(0, backend) if backend is not None else cv2.VideoCapture(0)
            except Exception:
                continue
            if cap is not None and cap.isOpened():
                self.cap = cap
                break
            if cap is not None:
                cap.release()

        if self.cap is None:
            self.cam_canvas.itemconfig(
                self.cam_canvas_texto,
                text="No se pudo abrir la cámara (webcam0)"
            )
            self.var_estado_cam.set("● Sin cámara")
            self._log("[ERROR] no se pudo abrir la cámara")
            return

        self.cam_activa = True
        self._log("[INFO] cámara abierta correctamente")
        self._actualizar_frame_camara()

    def _actualizar_frame_camara(self):
        """Lee un frame de la webcam, lo procesa con el Controlador (deteccion de
        nariz/ojos y clics) y lo dibuja en el canvas. Se reprograma sola con after()."""
        if not self.cam_activa or self.cap is None:
            return

        ok, frame = self.cap.read()
        if not ok:
            self.after(30, self._actualizar_frame_camara)
            return

        # OpenCV entrega BGR, Tkinter/Pillow necesitan RGB
        frame = cv2.flip(frame, 1)  # efecto espejo, más natural para el usuario

        # Se envia el frame (aun en BGR y a resolucion original) al controlador, junto
        # con la configuracion actual elegida en la interfaz: modo de entrada, accion de
        # clic y los valores de los sliders. El controlador devuelve si se detecto un
        # rostro, el punto usado como referencia, y si se registro un clic nuevo.
        resultado = self.controlador.procesar_frame(
            frame,
            self.modo_entrada.get(),
            self.accion_clic.get(),
            self.var_sensibilidad.get(),
            self.var_suavizado.get(),
            dibujar_malla=self.var_mostrar_malla.get(),
        )
        self._procesar_resultado_deteccion(resultado)

        # Si se detecto rostro, se dibuja el overlay de la malla facial (opcional) y un
        # punto verde sobre la posicion exacta que se está usando para mover el cursor
        # (nariz o centro de los iris), como retroalimentación visual para el usuario.
        if resultado["landmarks_detectados"]:
            if self.var_mostrar_malla.get() and resultado["landmarks_px"]:
                self._dibujar_malla(frame, resultado["landmarks_px"])
            if resultado["punto_referencia"] is not None:
                x_ref, y_ref = resultado["punto_referencia"]
                cv2.circle(frame, (x_ref, y_ref), 6, (79, 217, 143), -1)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb = cv2.resize(frame_rgb, (self.cam_ancho, self.cam_alto))

        imagen = Image.fromarray(frame_rgb)
        self.cam_imagen_actual = ImageTk.PhotoImage(image=imagen)

        if self.cam_canvas_imagen_id is None:
            # primer frame: quitamos el texto "Iniciando cámara..." y creamos la imagen
            self.cam_canvas.delete(self.cam_canvas_texto)
            self.cam_canvas_imagen_id = self.cam_canvas.create_image(
                0, 0, anchor="nw", image=self.cam_imagen_actual
            )
        else:
            #Aquí actualizamos la imagen del canvas con el nuevo frame de la cámara
            self.cam_canvas.itemconfig(self.cam_canvas_imagen_id, image=self.cam_imagen_actual)

        # Cálculo simple de fps reales a partir del tiempo entre frames
        ahora = time.time()
        if self._ultimo_tiempo_frame is not None:
            delta = ahora - self._ultimo_tiempo_frame
            if delta > 0:
                fps = 1 / delta
                self.lbl_cam_fps.config(text=f"{fps:.0f} fps")
                self.var_estado_cam.set(f"● Cámara activa · {fps:.0f} fps")
        self._ultimo_tiempo_frame = ahora

        # Se mantiene viva la ventana de calibracion con el estado reportado por el
        # controlador en cada frame.
        self._actualizar_calibracion(resultado)

        # ~30 fps
        self.after(30, self._actualizar_frame_camara)

    def _dibujar_malla(self, frame, puntos):
        """Dibuja sobre el frame BGR las conexiones de la malla facial de MediaPipe."""
        def trazar(conexiones, color, grosor=1):
            for i, j in conexiones:
                cv2.line(frame, puntos[i], puntos[j], color, grosor)

        trazar(MALLA_FACE_OVAL, (58, 150, 210))       # contorno de la cara
        trazar(MALLA_CEJA_IZQUIERDA, (210, 170, 60))
        trazar(MALLA_CEJA_DERECHA, (210, 170, 60))
        trazar(MALLA_LABIOS, (210, 120, 210))         # labios
        trazar(MALLA_OJO_IZQUIERDO, (120, 220, 120))
        trazar(MALLA_OJO_DERECHO, (120, 220, 120))
        trazar(MALLA_NARIZ, (90, 200, 240))           # nariz
        trazar(MALLA_IRIS_IZQUIERDO, (240, 240, 240)) # iris
        trazar(MALLA_IRIS_DERECHO, (240, 240, 240))

    def _procesar_resultado_deteccion(self, resultado):
        """
        Traduce el diccionario que devuelve el Controlador en actualizaciones visibles
        de la interfaz: escribe en la consola el EAR de los ojos cuando hay rostro
        detectado, y si hubo un clic nuevo, lo anuncia en el log y actualiza el chip
        del contador de clics.
        """
        if not resultado["landmarks_detectados"]:
            return

        if resultado["hubo_clic"]:
            self._log(
                f"[{time.strftime('%H:%M:%S')}] clic registrado "
                f"(modo={self.accion_clic.get()}, EAR_izq={resultado['ear_izq']:.2f}, "
                f"EAR_der={resultado['ear_der']:.2f})"
            )
            self.var_texto_clics.set(f"Clics: {resultado['total_clics']}")

    # ------------------------------------------------------------------
    # Seguimiento
    # ------------------------------------------------------------------
    def _iniciar_seguimiento(self):
        """Activa en el controlador el movimiento de cursor y el registro de clics."""
        self.controlador.iniciar_seguimiento()
        self._log("[INFO] seguimiento iniciado: el cursor ya responde a la nariz/mirada")

    def _detener_seguimiento(self):
        """Desactiva el movimiento de cursor y el registro de clics (la camara sigue activa)."""
        self.controlador.detener_seguimiento()
        self._log("[INFO] seguimiento detenido")

    def _reset_clics(self):
        """Reinicia el contador de clics del modelo y refleja el cambio en la interfaz."""
        self.controlador.reiniciar_contador_clics()
        self.var_texto_clics.set("Clics: 0")
        self._log("[INFO] contador de clics reiniciado")

    # ------------------------------------------------------------------
    # Calibracion de 9 puntos
    # ------------------------------------------------------------------
    def _iniciar_calibracion(self):
        """Abre la ventana de calibracion a pantalla completa y activa la captura."""
        if self._ventana_calibracion is not None:
            try:
                if self._ventana_calibracion.winfo_exists():
                    return
            except tk.TclError:
                self._ventana_calibracion = None

        self.controlador.iniciar_calibracion()
        self._ventana_calibracion = CalibrationWindow(self)
        self.var_estado_cam.set("● Calibrando…")
        self._actualizar_grid_calibracion(0)
        self._log("[INFO] calibración iniciada: mira cada punto rojo hasta que avance")

    def _actualizar_calibracion(self, resultado):
        """Mantiene viva la ventana de calibracion con el estado del controlador."""
        if self._ventana_calibracion is None:
            return

        try:
            if not self._ventana_calibracion.winfo_exists():
                self._ventana_calibracion = None
                self.controlador.cancelar_calibracion()
                self.var_estado_cam.set("● Cámara activa")
                self._log("[INFO] calibración cancelada")
                return
        except tk.TclError:
            self._ventana_calibracion = None
            return

        if not resultado["landmarks_detectados"]:
            self.controlador.calibracion_perder_rostro()

        self._ventana_calibracion.actualizar(
            resultado["calibracion_indice"],
            resultado["calibracion_capturado"],
            resultado["calibracion_progreso"],
        )
        self._actualizar_grid_calibracion(resultado["calibracion_indice"])

        if resultado["calibracion_capturado"]:
            self._log(
                f"[INFO] punto {resultado['calibracion_indice']}/9 capturado"
            )

        if resultado["calibracion_completa"]:
            self._finalizar_calibracion()

    def _finalizar_calibracion(self):
        """Cierra la ventana de calibracion y marca el seguimiento como calibrado."""
        if self._ventana_calibracion is not None:
            try:
                self._ventana_calibracion.destroy()
            except tk.TclError:
                pass
        self._ventana_calibracion = None
        self.var_estado_cam.set("● Cámara activa")
        self._actualizar_grid_calibracion(9)
        self._log("[INFO] calibración completada (9/9): seguimiento calibrado")

    # ------------------------------------------------------------------
    def _on_close(self):
        """Libera la cámara antes de cerrar la ventana para no dejarla ocupada."""
        if self._ventana_calibracion is not None:
            try:
                self._ventana_calibracion.destroy()
            except tk.TclError:
                pass
        self.cam_activa = False
        if self.cap is not None:
            self.cap.release()
        self.destroy()

    def _log(self, texto):
        self.console.insert("end", texto + "\n")
        self.console.see("end")

    # ------------------------------------------------------------------
    def _build_control_panel(self, parent):
        panel = tk.Frame(parent, bg=COLORS["panel"],
                          highlightbackground=COLORS["border"], highlightthickness=1)
        panel.pack(side="left", fill="both", expand=True, padx=0, pady=0)

        pad = {"padx": 18, "pady": (14, 4)}

        self._section_title(panel, "Modo de entrada", pad)
        self._radio_row(
            panel, ["Nariz", "Mirada (iris)"], self.modo_entrada, ["nariz", "mirada"]
        )

        self._section_title(panel, "Acción de clic", pad)
        self._radio_row(
            panel, ["Parpadeo rápido", "Guiño (ojo)"], self.accion_clic,
            ["parpadeo", "guino"]
        )

        # Los tres sliders ahora quedan ligados a variables de tkinter (self.var_*) para
        # que el Controlador pueda leer su valor actual en cada frame procesado.
        self._slider(panel, "Sensibilidad del cursor", 1, 10, self.var_sensibilidad)
        self._slider(panel, "Suavizado (anti-temblor)", 0, 1, self.var_suavizado)
        # Este slider ademas notifica al controlador cada vez que cambia, para que el
        # umbral de deteccion de parpadeo se actualice de inmediato (on_change).
        self._slider(
            panel, "Umbral de parpadeo (EAR)", 0.1, 0.3, self.var_umbral_parpadeo,
            on_change=self._on_cambio_umbral_parpadeo
        )

        # Overlay opcional de la malla facial sobre el video
        tk.Checkbutton(
            panel, text="Mostrar malla facial (478 pts)", variable=self.var_mostrar_malla,
            bg=COLORS["panel"], fg=COLORS["text"], activebackground=COLORS["panel"],
            font=("Segoe UI", 9)
        ).pack(anchor="w", padx=18, pady=(6, 2))

        self._section_title(panel, "Calibración (9 puntos)", pad)
        grid = tk.Frame(panel, bg=COLORS["panel"])
        grid.pack(padx=18, pady=(4, 10), fill="x")
        for i in range(9):
            r, c = divmod(i, 3)
            self._calib_labels.append(self._calib_dot(grid, r, c, "pending"))

        tk.Button(
            panel, text="⟳ Reiniciar contador de clics", bg="white", fg=COLORS["text"],
            relief="solid", bd=1, font=("Segoe UI", 9), padx=10, pady=4,
            command=self._reset_clics
        ).pack(anchor="w", padx=18, pady=(0, 4))

        nota = (
            "Proyecto académico — Accesibilidad: mouse manos-libres para "
            "personas con discapacidad motora. Librerías: OpenCV, MediaPipe, "
            "PyAutoGUI. Consejo: completa la calibración de 9 puntos para un "
            "seguimiento de nariz y mirada mucho más preciso."
        )
        tk.Label(panel, text=nota, fg=COLORS["text_dim"], bg=COLORS["panel"],
                  font=("Segoe UI", 8), wraplength=300, justify="left").pack(
            padx=18, pady=(10, 14), anchor="w"
        )

    def _section_title(self, parent, texto, pad):
        tk.Label(parent, text=texto.upper(), fg=COLORS["text_dim"], bg=COLORS["panel"],
                  font=("Segoe UI", 9, "bold")).pack(anchor="w", **pad)

    def _radio_row(self, parent, labels, var, values):
        row = tk.Frame(parent, bg=COLORS["panel"])
        row.pack(fill="x", padx=18, pady=(0, 6))
        buttons = []
        for label, value in zip(labels, values):
            b = tk.Button(
                row, text=label, relief="flat",
                bg="#e8f0fe" if var.get() == value else "#f7f8f9",
                fg=COLORS["accent_dark"] if var.get() == value else COLORS["text"],
                font=("Segoe UI", 9, "bold" if var.get() == value else "normal"),
                command=lambda v=value: self._set_radio(var, v, buttons, values)
            )
            b.pack(side="left", expand=True, fill="x", padx=3)
            buttons.append(b)
        return buttons

    def _set_radio(self, var, value, buttons, values):
        var.set(value)
        for b, v in zip(buttons, values):
            activo = v == value
            b.config(bg="#e8f0fe" if activo else "#f7f8f9",
                      fg=COLORS["accent_dark"] if activo else COLORS["text"],
                      font=("Segoe UI", 9, "bold" if activo else "normal"))

    def _slider(self, parent, texto, minv, maxv, variable, on_change=None):
        """
        Crea una fila de slider (etiqueta + valor + control deslizante).
        A diferencia de la version original, ahora recibe una variable de tkinter
        (self.var_sensibilidad, self.var_suavizado o self.var_umbral_parpadeo) en vez
        de un valor fijo, para que el valor elegido por el usuario quede disponible
        para el Controlador en cada frame. El parametro on_change es opcional y permite
        avisar de inmediato a otro componente (por ejemplo, el DetectorClics del modelo)
        cuando el valor cambia, en vez de esperar a que se vuelva a leer la variable.
        """
        wrap = tk.Frame(parent, bg=COLORS["panel"])
        wrap.pack(fill="x", padx=18, pady=(4, 8))

        top = tk.Frame(wrap, bg=COLORS["panel"])
        top.pack(fill="x")
        tk.Label(top, text=texto, bg=COLORS["panel"], fg=COLORS["text"],
                  font=("Segoe UI", 9)).pack(side="left")
        val_label = tk.Label(top, text=f"{variable.get():.2f}", bg=COLORS["panel"],
                              fg=COLORS["accent"], font=("Consolas", 9, "bold"))
        val_label.pack(side="right")

        def actualizar(v):
            # Actualiza el texto visible con el valor formateado
            val_label.config(text=f"{float(v):.2f}")
            # Guarda el valor en la variable de tkinter, que es lo que lee el Controlador
            variable.set(float(v))
            # Si se registro un callback (como en el umbral de parpadeo), se notifica
            # de inmediato al resto de la app
            if on_change is not None:
                on_change(float(v))

        scale = ttk.Scale(wrap, from_=minv, to=maxv, value=variable.get(),
                           orient="horizontal", command=actualizar)
        scale.pack(fill="x", pady=(4, 0))

    def _on_cambio_umbral_parpadeo(self, valor):
        """Notifica al controlador (y este al modelo) el nuevo umbral EAR elegido por el usuario."""
        self.controlador.actualizar_umbral_parpadeo(valor)

    def _calib_dot(self, grid, r, c, estado):
        """Crea una celda del grid de calibracion y devuelve el widget para actualizarlo."""
        colores = {
            "done": ("#e7f6ea", COLORS["ok"], "✓"),
            "current": ("#fff4e0", COLORS["warn"], "●"),
            "pending": (COLORS["panel"], COLORS["text_dim"], ""),
        }
        bg, fg, txt = colores[estado]
        lbl = tk.Label(grid, text=txt, bg=bg, fg=fg, font=("Segoe UI", 9, "bold"),
                        width=4, height=2, relief="solid", bd=1)
        lbl.grid(row=r, column=c, padx=3, pady=3, sticky="nsew")
        grid.columnconfigure(c, weight=1)
        return lbl

    def _actualizar_grid_calibracion(self, indice):
        """Refleja en el grid el progreso real de la calibracion (pending/current/done)."""
        colores = {
            "done": ("#e7f6ea", COLORS["ok"], "✓"),
            "current": ("#fff4e0", COLORS["warn"], "●"),
            "pending": (COLORS["panel"], COLORS["text_dim"], ""),
        }
        for i, lbl in enumerate(self._calib_labels):
            if i < indice:
                estado = "done"
            elif i == indice and indice < 9:
                estado = "current"
            else:
                estado = "pending"
            bg, fg, txt = colores[estado]
            lbl.config(text=txt, bg=bg, fg=fg)
