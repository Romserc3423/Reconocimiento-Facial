#Aqui solo importamos la interfaz visual desde Vista.py y la iniciamos
#
# Estas variables deben definirse ANTES de importar mediapipe (que se importa a traves
# de Vista -> Controlador -> Modelo). Silencian los mensajes internos de glog (MediaPipe)
# y de TensorFlow Lite en la consola: no son errores, solo avisos de carga del modelo.
import os
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from Vista import MouseVirtualApp

if __name__ == "__main__":
    app = MouseVirtualApp()
    app.mainloop()