# Mouse Virtual — Control por Nariz / Mirada

Aplicación de escritorio que controla el **mouse con las manos libres** usando
reconocimiento facial en tiempo real: mueves el cursor con la cabeza o la mirada y
haces clic con un parpadeo o un guiño.

## Funcionalidades

- **Dos modos de movimiento**:
  - *Nariz*: el cursor sigue la punta de la nariz.
  - *Mirada (iris)*: combina el centro de la cabeza con la dirección de los ojos
    (normalizada por el ancho del ojo) para un control fino y estable.
- **Dos acciones de clic**:
  - *Parpadeo rápido*: clic cuando ambos ojos se cierran.
  - *Guiño*: clic cuando se cierra un solo ojo.
  - Detección con **umbral relativo adaptativo** (línea base del EAR por ojo), que
    funciona sin importar la persona, la distancia o la iluminación.
- **Calibración de 9 puntos** a pantalla completa: mapea el rostro a tu pantalla
  (mejora notablemente la precisión). Se puede cancelar con `[Esc]`.
- **Ajustes en vivo**: sensibilidad, suavizado anti-temblor y umbral de parpadeo.
- **Overlay de malla facial** (478 puntos) y contador de clics.

## Requisitos

- Windows (la cámara se abre con DirectShow)
- Webcam
- Python 3.9+

## Instalación

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

El modelo de MediaPipe (`face_landmarker.task`) se descarga automáticamente la
primera vez que ejecutas la app (no hace falta subirlo al repositorio).

## Uso

```powershell
python Inicio.py
```

1. Presiona **Iniciar seguimiento** para que el cursor responda a tu cara.
2. Opcional: presiona **Calibrar (9 pts)** y mira fijamente cada punto rojo hasta
   que avance.
3. Elige en el panel el modo de entrada (*Nariz* / *Mirada*) y la acción de clic
   (*Parpadeo* / *Guiño*).
4. Usa los sliders para ajustar sensibilidad, suavizado y umbral de parpadeo.

## Cómo funciona

- **MediaPipe FaceLandmarker** detecta 478 landmarks faciales en cada frame.
- **EAR (Eye Aspect Ratio)**: mide si un ojo está abierto o cerrado; la línea base
  de "ojo abierto" se adapta solo (EMA), así el umbral de clic es relativo.
- **Arquitectura MVC**: `Inicio.py` (entrada) → `Vista.py` (interfaz Tkinter) →
  `Controlador.py` (lógica y mapeo a pantalla) → `Modelo.py` (MediaPipe y clics).

## Notas

- El `face_landmarker.task` está excluido del repositorio porque se descarga solo.
- Los mensajes de `MediaPipe`/`TensorFlow Lite` en consola son avisos inofensivos
  de carga del modelo y están silenciados en `Inicio.py`.
