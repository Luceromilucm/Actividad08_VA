"""
Verificación facial one-shot con caras REALES (complementa a demo_siamesa.py).

  demo_siamesa.py  ->  cómo APRENDE una red siamesa (tripletas, datos sintéticos)
  demo_webcam.py   ->  cómo se USA una red ya entrenada (webcam, una foto de registro)

Flujo:  foto -> detectar y alinear (YuNet) -> embedding de 128 números (SFace) -> d² -> umbral

Aquí no se entrena nada. Ojo: SFace NO se entrenó con triplet loss, sino con su propia loss;
lo siamés es que la MISMA red se aplica a las dos fotos y se comparan sus embeddings.

Privacidad: los rostros y embeddings viven solo en memoria; al cerrar, se borran.

Ejecutar:  python demo_webcam.py                        (webcam)
           python demo_webcam.py --camara 1             (otra cámara)
           python demo_webcam.py --fotos a.jpg b.jpg    (compara dos fotos, sin cámara)
Teclas:    R registrar    N cambiar "dice ser"    B borrar registros    Q salir
"""
import argparse
import hashlib
import urllib.request
from pathlib import Path

import cv2
import numpy as np

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)     # oculta avisos internos de OpenCV 5

# El umbral oficial de SFace es coseno >= 0.363. Con vectores de norma 1: d² = 2 - 2·cos
UMBRAL = 2 - 2 * 0.363      # = 1.274

CARPETA = Path(__file__).with_name("modelos")
URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
YUNET = ("face_detection_yunet/face_detection_yunet_2023mar.onnx",
         "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4")
SFACE = ("face_recognition_sface/face_recognition_sface_2021dec.onnx",
         "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79")


def ruta_modelo(modelo):
    """Devuelve la ruta del modelo; si falta, lo descarga y comprueba su huella."""
    remoto, sha = modelo
    ruta = CARPETA / Path(remoto).name
    if not ruta.exists():
        print(f"Descargando {ruta.name}...")
        with urllib.request.urlopen(URL + remoto) as r:
            datos = r.read()
        if hashlib.sha256(datos).hexdigest() != sha:
            raise SystemExit(f"{ruta.name}: la descarga no coincide con el original")
        CARPETA.mkdir(exist_ok=True)
        ruta.write_bytes(datos)
    return str(ruta)


# ---------------- El flujo de verificación ----------------
class Verificador:
    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(ruta_modelo(YUNET), "", (320, 320), score_threshold=0.8)
        self.red = cv2.FaceRecognizerSF.create(ruta_modelo(SFACE), "")

    def buscar_cara(self, imagen):
        """La cara más grande de la imagen (caja + 5 puntos: ojos, nariz, boca), o None."""
        self.detector.setInputSize((imagen.shape[1], imagen.shape[0]))
        _, caras = self.detector.detect(imagen)
        return None if caras is None else max(caras, key=lambda c: c[2] * c[3])

    def f(self, imagen, cara):
        """La 'rama' siamesa: imagen -> (cara alineada 112x112, embedding de norma 1)."""
        recorte = self.red.alignCrop(imagen, cara)
        e = self.red.feature(recorte).flatten()
        return recorte, e / np.linalg.norm(e)


def dist2(u, v):
    return float(((u - v) ** 2).sum())


# ---------------- Pantalla ----------------
VERDE, ROJO, BLANCO, GRIS, FONDO = (110, 190, 90), (70, 80, 230), (255, 255, 255), (170, 160, 150), (48, 26, 15)
ANCHO_PANEL = 300


def escribir(img, texto, x, y, tam=0.6, color=BLANCO, grosor=1):
    cv2.putText(img, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, tam, color, grosor, cv2.LINE_AA)


class App:
    def __init__(self, verificador):
        self.v = verificador
        self.registros = []          # [(nombre, recorte, embedding)]
        self.dice_ser = 0            # índice de la identidad reclamada
        self.escribiendo = None      # texto del nombre mientras se registra
        self.pendiente = None        # (recorte, embedding) congelado al pulsar R
        self.actual = None           # (recorte, embedding) del último cuadro
        self.d = None

    def procesar(self, cuadro):
        """Analiza un cuadro y devuelve la imagen para mostrar."""
        cara = self.v.buscar_cara(cuadro)
        self.actual = None if cara is None else self.v.f(cuadro, cara)
        self.d = None
        if self.actual and self.registros:
            self.d = dist2(self.actual[1], self.registros[self.dice_ser][2])

        vista = cuadro.copy()
        if cara is not None:
            x, y, w, h = cara[:4].astype(int)
            color = GRIS if self.d is None else VERDE if self.d < UMBRAL else ROJO
            cv2.rectangle(vista, (x, y), (x + w, y + h), color, 3)
            for px, py in cara[4:14].reshape(5, 2).astype(int):
                cv2.circle(vista, (px, py), 3, BLANCO, -1)
        return np.hstack([vista, self.panel(vista.shape[0])])

    def panel(self, alto):
        p = np.full((alto, ANCHO_PANEL, 3), FONDO, np.uint8)
        if self.escribiendo is not None:
            p[60:172, 20:132] = self.pendiente[0]
            escribir(p, "Nombre:", 20, 35)
            escribir(p, self.escribiendo + "_", 20, 210, 0.8, VERDE, 2)
            escribir(p, "ENTER guarda   ESC cancela", 20, 245, 0.45, GRIS)
            return p
        if not self.registros:
            escribir(p, "Nadie registrado", 20, 40, 0.7)
            escribir(p, "Pulsa R: basta UNA foto", 20, 70, 0.5, GRIS)
        else:
            nombre, recorte, _ = self.registros[self.dice_ser]
            escribir(p, f"Dice ser: {nombre}", 20, 35, 0.7, BLANCO, 2)
            p[60:172, 20:132] = recorte
            escribir(p, "registro", 20, 190, 0.45, GRIS)
            escribir(p, "ahora", 160, 190, 0.45, GRIS)
            if self.actual:
                p[60:172, 160:272] = self.actual[0]
            if self.d is None:
                escribir(p, "No veo una cara", 20, 235, 0.6, GRIS)
            else:
                ok = self.d < UMBRAL
                color = VERDE if ok else ROJO
                escribir(p, f"d2 = {self.d:.2f} {'<' if ok else '>='} {UMBRAL:.2f}", 20, 235, 0.7)
                escribir(p, "ACEPTA" if ok else "RECHAZA", 20, 280, 1.1, color, 3)
                # Barra de distancia: de 0 (idénticas) a 2 (sin relación), con la marca del umbral
                largo = ANCHO_PANEL - 40
                cv2.rectangle(p, (20, 305), (20 + largo, 317), (90, 70, 60), -1)
                cv2.rectangle(p, (20, 305), (20 + int(largo * min(self.d, 2) / 2), 317), color, -1)
                marca = 20 + int(largo * UMBRAL / 2)
                cv2.line(p, (marca, 298), (marca, 324), BLANCO, 2)
                escribir(p, "umbral", marca - 24, 340, 0.45, GRIS)
        for k, t in enumerate(("R registrar    N dice ser otro", "B borrar todo    Q salir")):
            escribir(p, t, 20, alto - 38 + 22 * k, 0.45, GRIS)
        return p

    def tecla(self, k):
        """Atiende una tecla. Devuelve False para salir."""
        if self.escribiendo is not None:
            if k == 13:
                nombre = self.escribiendo.strip() or f"Persona {len(self.registros) + 1}"
                self.registros.append((nombre, *self.pendiente))       # one-shot: 1 foto, sin reentrenar
                self.dice_ser = len(self.registros) - 1
                self.escribiendo = None
            elif k == 27:
                self.escribiendo = None
            elif k == 8:
                self.escribiendo = self.escribiendo[:-1]
            elif 32 <= k < 127 and len(self.escribiendo) < 12:
                self.escribiendo += chr(k)
            return True
        if k in (ord("q"), ord("Q"), 27):
            return False
        if k in (ord("r"), ord("R")) and self.actual:
            self.pendiente, self.escribiendo = self.actual, ""
        elif k in (ord("n"), ord("N")) and self.registros:
            self.dice_ser = (self.dice_ser + 1) % len(self.registros)
        elif k in (ord("b"), ord("B")):
            self.registros, self.dice_ser = [], 0
        return True


# ---------------- Modos ----------------
def modo_fotos(v, rutas):
    embeddings = []
    for ruta in rutas:
        try:
            img = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            img = None
        if img is None:
            raise SystemExit(f"No pude leer la imagen {ruta}")
        cara = v.buscar_cara(img)
        if cara is None:
            raise SystemExit(f"No encontre una cara en {ruta}")
        embeddings.append(v.f(img, cara)[1])
    d = dist2(*embeddings)
    print(f"d² = {d:.3f}  umbral = {UMBRAL:.3f}  ->  {'ACEPTA' if d < UMBRAL else 'RECHAZA'}")


def modo_webcam(v, indice):
    camara = cv2.VideoCapture(indice)
    if not camara.isOpened():
        raise SystemExit(f"No pude abrir la camara {indice}. Cierra Zoom/Teams o prueba --camara 1")
    camara.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    app, ventana = App(v), "Verificacion facial one-shot"
    try:
        while True:
            ok, cuadro = camara.read()
            if not ok:
                print("La camara dejo de enviar imagen.")
                break
            cv2.imshow(ventana, app.procesar(cv2.flip(cuadro, 1)))      # efecto espejo
            k = cv2.waitKey(1) & 0xFF
            if k != 255 and not app.tecla(k):
                break
            if cv2.getWindowProperty(ventana, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camara.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Verificacion facial one-shot con caras reales")
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--fotos", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()
    verificador = Verificador()
    modo_fotos(verificador, args.fotos) if args.fotos else modo_webcam(verificador, args.camara)
