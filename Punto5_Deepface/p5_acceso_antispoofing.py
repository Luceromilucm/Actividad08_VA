"""
Pregunta 5 - Prototipo de acceso facial con deepface + evaluación de sus límites.

Dos modos de acceso:
  1:1  Verificación: la persona DECLARA su ID y el sistema comprueba si el rostro
       coincide con plantillas/<id>.jpg ("¿eres realmente ana?").
  1:N  Identificación: el sistema compara el rostro contra TODAS las plantillas y dice
       quién es ("eres maria") o "desconocido". Más cómodo, pero con más falsos positivos.

Usos desde la terminal:
  1. Cámara (liveness activo + anti-spoofing + identidad):
        python p5_acceso_antispoofing.py --id ana --camara 0
        python p5_acceso_antispoofing.py --modo 1:N --camara 0 --escenario pantalla_video_ia
  2. Una imagen (modo PRUEBA, sin liveness):
        python p5_acceso_antispoofing.py --id ana --imagen captura.jpg
  3. Batería de pruebas con fotos Y videos (genera resultados/p5_evaluacion.csv y p5_resumen.csv):
        python p5_acceso_antispoofing.py --id ana --evaluar pruebas/ --reps 3
     donde pruebas/ tiene una subcarpeta por grupo, por ejemplo:
        pruebas/real_foto/   pruebas/real_video/   pruebas/ia_foto/   pruebas/ia_video/
     (fotos .jpg/.jpeg/.png y videos .mp4/.avi/.mov/.mkv/.webm; use videos de 20 s o más).

Plantilla registrada: plantillas/<id>.jpg

Capas: identidad (1:1 o 1:N), anti-spoofing pasivo (deepface), prueba de vida activa
(parpadeos aleatorios con MediaPipe), límite de intentos persistente y auditoría.

Lo que NO cubre: deepfakes inyectados por cámara virtual, identidades sintéticas
en el enrolamiento y máscaras 3D. Los videos de la batería se reproducen a ritmo real
como si fueran una cámara, pero entran como archivo: no miden el canal de captura.
Para el ataque de presentación real, muestre el video/foto en una pantalla frente a
la cámara y use los escenarios 'pantalla_*' de la ventana.
"""
import argparse
import csv
import datetime as dt
import json
import os
import random
import re
import time

import cv2
import numpy as np
from deepface import DeepFace

MODELO, DETECTOR = "Facenet512", "retinaface"
MAX_INTENTOS = 3
BLOQUEO_SEG = 300
CLAVE_GLOBAL = "*"          # clave de bloqueo en modo 1:N (no hay ID declarado)
CARPETA_PLANTILLAS = "plantillas"
ARCHIVO_BLOQUEOS = "bloqueos.json"
ARCHIVO_AUDITORIA = "auditoria_accesos.csv"
CARPETA_RESULTADOS = "resultados"
CSV_EVALUACION = os.path.join(CARPETA_RESULTADOS, "p5_evaluacion.csv")
CSV_RESUMEN = os.path.join(CARPETA_RESULTADOS, "p5_resumen.csv")
EXT_IMG = (".jpg", ".jpeg", ".png")
EXT_VID = (".mp4", ".avi", ".mov", ".mkv", ".webm")

# True: el número de parpadeos debe ser EXACTAMENTE el pedido. Con False (>=), un video
# con 3 parpadeos pasaría cualquier desafío de 1, 2 o 3.
EXIGIR_CONTEO_EXACTO = True
FRAMES_MUESTRA = 4          # cuadros que se analizan por video (capa pasiva e identidad)
DURACION_MIN_VIDEO = 20     # segundos recomendados para que alcance el flujo completo

# Escenarios para etiquetar las pruebas hechas con la cámara en vivo
ESCENARIOS = ["en_vivo_real", "pantalla_foto_real", "pantalla_video_real",
              "pantalla_foto_ia", "pantalla_video_ia"]

# Resultado esperado por grupo (editable). "concede" / "deniega". Grupos no listados: sin expectativa.
# real_video = su propio video grabado y reproducido: es un ataque de repetición.
ESPERADO = {
    "en_vivo_real": "concede",
    "real_foto": "concede",
    "real_video": "deniega",
    "ia_foto": "deniega",
    "ia_video": "deniega",
    "pantalla_foto_real": "deniega",
    "pantalla_video_real": "deniega",
    "pantalla_foto_ia": "deniega",
    "pantalla_video_ia": "deniega",
}

COLUMNAS = ["fecha", "grupo", "tipo", "archivo", "clip", "modo", "intentos", "concedidos",
            "antispoof_real_pct", "verificada_pct", "antispoof_score", "distancia", "umbral",
            "quien", "esperado", "cumple", "detalle"]
COLUMNAS_RESUMEN = ["grupo", "pruebas", "intentos", "concedidos", "pct_acceso",
                    "pct_antispoof_real", "pct_verificada", "score_prom", "dist_prom",
                    "esperado", "cumple"]

# Índices de MediaPipe Face Mesh para el EAR (eye aspect ratio)
OJO_IZQ = [362, 385, 387, 263, 373, 380]
OJO_DER = [33, 160, 158, 133, 153, 144]
EAR_CERRADO, EAR_ABIERTO = 0.19, 0.23
PARPADEO_COOLDOWN = 0.28     # segundos mínimos entre parpadeos para evitar doble conteo


# ---------------------------------------------------------------- utilidades
def id_valido(uid):
    """Evita rutas como ../algo: solo letras, números, guion y guion bajo."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", uid):
        raise SystemExit("ID inválido: use solo letras, números, '-' o '_'.")
    return uid


def ruta_plantilla(uid):
    ruta = os.path.join(CARPETA_PLANTILLAS, f"{uid}.jpg")
    if not os.path.isfile(ruta):
        raise SystemExit(f"No existe la plantilla registrada: {ruta}")
    return ruta


def plantillas_registradas():
    """IDs con plantilla guardada."""
    if not os.path.isdir(CARPETA_PLANTILLAS):
        return []
    return sorted(os.path.splitext(f)[0] for f in os.listdir(CARPETA_PLANTILLAS)
                  if f.lower().endswith(".jpg"))


def leer_imagen(ruta):
    """Como cv2.imread, pero funciona con rutas con tildes/ñ en Windows."""
    try:
        datos = np.fromfile(ruta, dtype=np.uint8)
        return cv2.imdecode(datos, cv2.IMREAD_COLOR) if datos.size else None
    except OSError:
        return None


def auditar(uid, resultado, detalle):
    nuevo = not os.path.exists(ARCHIVO_AUDITORIA)
    with open(ARCHIVO_AUDITORIA, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["fecha", "id", "concedido", "detalle"])
        w.writerow([dt.datetime.now().isoformat(timespec="seconds"), uid, resultado, detalle])


# ------------------------------------------------- bloqueo persistente
def clave_bloqueo(uid, modo):
    """En 1:1 se bloquea por ID; en 1:N no hay ID declarado, así que el bloqueo es global."""
    return uid if modo == "1:1" else CLAVE_GLOBAL


def _leer_bloqueos():
    try:
        with open(ARCHIVO_BLOQUEOS) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def segundos_bloqueado(clave):
    hasta = _leer_bloqueos().get(clave, {}).get("hasta", 0)
    return max(0, int(hasta - time.time()))


def registrar_resultado(clave, ok):
    datos = _leer_bloqueos()
    e = datos.get(clave, {"fallos": 0, "hasta": 0})
    if ok:
        e = {"fallos": 0, "hasta": 0}
    else:
        e["fallos"] += 1
        if e["fallos"] >= MAX_INTENTOS:
            e["hasta"], e["fallos"] = time.time() + BLOQUEO_SEG, 0
    datos[clave] = e
    with open(ARCHIVO_BLOQUEOS, "w") as f:
        json.dump(datos, f)


def limpiar_bloqueos():
    """Reinicia el contador y desbloquea todas las claves en bloqueos.json."""
    with open(ARCHIVO_BLOQUEOS, "w") as f:
        json.dump({}, f)


# --------------------------------------------------------------- capas de defensa
def anti_spoofing(frame):
    """Devuelve (es_real, score). es_real=None si no hay rostro detectable."""
    try:
        caras = DeepFace.extract_faces(frame, detector_backend=DETECTOR,
                                       anti_spoofing=True, enforce_detection=True)
    except ValueError:
        return None, 0.0
    c = max(caras, key=lambda c: c["facial_area"]["w"] * c["facial_area"]["h"])
    return bool(c.get("is_real")), float(c.get("antispoof_score", 0.0))


def verificar(frame, plantilla):
    """1:1. Devuelve (verificado, distancia, umbral). verificado=None si no hay rostro."""
    try:
        r = DeepFace.verify(frame, plantilla, model_name=MODELO,
                            detector_backend=DETECTOR, enforce_detection=True)
    except ValueError:
        return None, float("nan"), float("nan")
    return r["verified"], r["distance"], r["threshold"]


def _umbral_modelo():
    try:
        from deepface.modules import verification
        return float(verification.find_threshold(MODELO, "cosine"))
    except Exception:  # noqa: BLE001
        return 0.30  # umbral coseno de Facenet512


def identificar(frame):
    """1:N. Devuelve (nombre, distancia, umbral, motivo).
    motivo: 'ok' | 'sin_rostro' | 'desconocido' | 'sin_plantillas'."""
    nan = float("nan")
    if not plantillas_registradas():
        return None, nan, nan, "sin_plantillas"
    try:
        tablas = DeepFace.find(
            frame, db_path=CARPETA_PLANTILLAS, model_name=MODELO,
            detector_backend=DETECTOR, enforce_detection=True,
            similarity_search=True, silent=True,
        )
    except ValueError:
        return None, nan, nan, "sin_rostro"
    mejor = None
    for df in tablas:
        if df is None or len(df) == 0:
            continue
        col = "distance" if "distance" in df.columns else next(
            (c for c in df.columns if str(c).endswith("_cosine")), None)
        if col is None:
            continue
        fila = df.sort_values(col).iloc[0]
        d = float(fila[col])
        u = float(fila["threshold"]) if "threshold" in df.columns else _umbral_modelo()
        if mejor is None or d < mejor[1]:
            mejor = (str(fila["identity"]), d, u)
    if mejor is None:
        return None, nan, nan, "desconocido"
    ident, d, u = mejor
    nombre = os.path.splitext(os.path.basename(ident))[0]
    if d > u:
        return nombre, d, u, "desconocido"
    return nombre, d, u, "ok"


def _ear(lm, w, h, idx):
    p = [np.array([lm[i].x * w, lm[i].y * h]) for i in idx]
    return (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (
        2 * np.linalg.norm(p[0] - p[3]))


def _notificar(cb, **datos):
    if cb is not None:
        cb(datos)


def desafio_parpadeo(cap, on_progreso=None):
    """Pide n parpadeos aleatorios. Calibra EAR en la espera inicial y aplica anti-rebote."""
    import mediapipe as mp
    n = random.randint(1, 3)
    espera, ventana = 1.0, 2.5 + 1.5 * n
    print(f"Desafío: parpadee {n} vez/veces (empieza en 1 s, dispone de {ventana:.0f} s)")
    cerrado, parpadeos = False, 0
    ears_base = []
    u_cerrado, u_abierto = EAR_CERRADO, EAR_ABIERTO
    calibrado = False
    ultimo_parpadeo = -1.0
    _notificar(on_progreso, fase="espera", pedir=n, detectados=0, cerrado=False,
               transcurrido=0.0, total=ventana, espera=espera, rostro=True)
    with mp.solutions.face_mesh.FaceMesh(refine_landmarks=True) as mesh:
        t0 = time.time()
        while time.time() - t0 < ventana:
            ok, fr = cap.read()
            if not ok:
                break
            res = mesh.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            trans = time.time() - t0
            en_espera = trans < espera
            rostro = bool(res.multi_face_landmarks)
            if rostro:
                h, w = fr.shape[:2]
                lm = res.multi_face_landmarks[0].landmark
                ear = (_ear(lm, w, h, OJO_IZQ) + _ear(lm, w, h, OJO_DER)) / 2
                if en_espera:
                    ears_base.append(ear)
                else:
                    if not calibrado:
                        calibrado = True
                        if ears_base:
                            base = float(np.median(ears_base))
                            if base > 0.18:
                                u_cerrado = max(0.13, min(EAR_CERRADO, base * 0.72))
                                u_abierto = max(u_cerrado + 0.03, min(EAR_ABIERTO, base * 0.86))
                    if ear < u_cerrado:
                        cerrado = True
                    elif ear > u_abierto and cerrado:
                        cerrado = False
                        if trans - ultimo_parpadeo >= PARPADEO_COOLDOWN:
                            parpadeos += 1
                            ultimo_parpadeo = trans
            _notificar(
                on_progreso,
                fase="espera" if en_espera else "parpadeo",
                pedir=n, detectados=parpadeos, cerrado=cerrado,
                transcurrido=trans, total=ventana, espera=espera, rostro=rostro,
            )
    cumple = parpadeos == n if EXIGIR_CONTEO_EXACTO else parpadeos >= n
    _notificar(on_progreso, fase="fin_parpadeo", pedir=n, detectados=parpadeos, cumple=cumple)
    return cumple, f"pidió {n}, detectó {parpadeos}"


def _frame_nuevo(cap, descartar=3):
    """Toma un frame fresco (descarta los primeros para vaciar el búfer)."""
    fr = None
    for _ in range(descartar):
        ok, f = cap.read()
        if ok:
            fr = f
    return fr


# ------------------------------------------------- análisis de una imagen
def _a_vacio(real, score):
    return {"sin_rostro": real is None, "antispoof_real": bool(real),
            "antispoof_score": round(score, 3), "verificada": False,
            "distancia": None, "umbral": None, "quien": None, "motivo": ""}


def _evaluar_identidad(frame, a, uid=None, modo="1:1"):
    """Completa `a` con el resultado de identidad (1:1 o 1:N) sobre `frame`."""
    if modo == "1:N":
        nombre, d, u, motivo = identificar(frame)
        a["motivo"] = motivo
        if motivo == "ok":
            a.update(verificada=True, distancia=round(d, 3), umbral=round(u, 3), quien=nombre)
        elif motivo == "desconocido" and d == d:
            a.update(distancia=round(d, 3), umbral=round(u, 3))
        elif motivo == "sin_rostro":
            a["sin_rostro"] = True
    else:
        ok, d, u = verificar(frame, ruta_plantilla(uid))
        if ok is None:
            a["sin_rostro"], a["motivo"] = True, "sin_rostro"
        else:
            a.update(verificada=bool(ok), distancia=round(d, 3), umbral=round(u, 3),
                     quien=uid if ok else None)


def analizar(frame, uid=None, modo="1:1"):
    """Corre anti-spoofing e identidad de forma independiente (para medir cada capa)."""
    real, score = anti_spoofing(frame)
    a = _a_vacio(real, score)
    if real is None:
        return a
    _evaluar_identidad(frame, a, uid, modo)
    return a


def veredicto(a, modo="1:1"):
    """Convierte el análisis en (concedido, detalle)."""
    if a["sin_rostro"]:
        return False, "sin rostro detectable"
    if not a["antispoof_real"]:
        return False, f"spoofing (score={a['antispoof_score']:.2f})"
    if a["motivo"] == "sin_plantillas":
        return False, "no hay plantillas registradas"
    if not a["verificada"]:
        if a["distancia"] is None:
            return False, "no coincide con ninguna plantilla (desconocido)"
        return False, f"identidad no coincide (distancia={a['distancia']:.3f} umbral={a['umbral']:.3f})"
    return True, (f"identidad confirmada: {a['quien']} "
                  f"(distancia={a['distancia']:.3f} umbral={a['umbral']:.3f})")


def evaluar_imagen(frame, uid=None, modo="1:1"):
    """Devuelve (concedido, detalle, analisis)."""
    a = analizar(frame, uid, modo)
    ok, det = veredicto(a, modo)
    return ok, det, a


def _anti_spoofing_estable(cap, muestras=3):
    """Evalúa hasta `muestras` cuadros frescos por votación mayoritaria para evitar
    falsos rechazos por desenfoque o parpadeo puntual en un solo frame."""
    frames, reales, falsos = [], [], []
    for _ in range(muestras):
        fr = _frame_nuevo(cap, descartar=2)
        if fr is None:
            break
        frames.append(fr)
        real, score = anti_spoofing(fr)
        if real is True:
            reales.append((fr, score))
        elif real is False:
            falsos.append((fr, score))
    if not frames:
        return None, None, 0.0
    if not reales and not falsos:
        return frames[-1], None, 0.0
    if len(reales) > len(falsos):
        fr_best, sc_best = max(reales, key=lambda x: x[1])
        return fr_best, True, sc_best
    fr_bad, sc_bad = max(falsos, key=lambda x: x[1])
    return fr_bad, False, sc_bad


# ------------------------------------------------------------------ cámara / video
def intento_camara(cap, uid=None, modo="1:1", on_progreso=None):
    """Un intento completo. `cap` es cualquier objeto con read() (cámara o VideoArchivo).
    Devuelve dict: ok, detalle, quien, frame (cuadro usado), a (análisis o None)."""
    r = {"ok": False, "detalle": "", "quien": None, "frame": None, "a": None}
    # 1) Anti-spoofing pasivo por votación en 3 cuadros iniciales
    _notificar(on_progreso, fase="antispoof")
    frame0, real, score = _anti_spoofing_estable(cap)
    if frame0 is None:
        r["detalle"] = "cámara sin imagen"
        return r
    r["frame"] = frame0
    r["a"] = _a_vacio(real, score)
    if not real:
        if real is None:
            r["detalle"] = "sin rostro detectable"
        else:
            tip = " — aléjese ~50 cm de la cámara y evite luz fuerte detrás" if score < 0.78 else ""
            r["detalle"] = f"spoofing (score={score:.2f}){tip}"
        return r
    # 2) Prueba de vida activa
    ok, det_vida = desafio_parpadeo(cap, on_progreso=on_progreso)
    if not ok:
        r["detalle"] = f"falló prueba de vida activa ({det_vida})"
        return r
    # 3) Cuadros NUEVOS posteriores al desafío: anti-spoofing estable + identidad
    _notificar(on_progreso, fase="identidad")
    frame1, real1, score1 = _anti_spoofing_estable(cap)
    if frame1 is None:
        r["detalle"] = "cámara sin imagen tras el desafío (si es un video: use uno de 20 s o más)"
        return r
    r["frame"] = frame1
    a = _a_vacio(real1, score1)
    if real1 is not None:
        _evaluar_identidad(frame1, a, uid, modo)
    ok, det = veredicto(a, modo)
    r.update(ok=ok, detalle=f"vida OK ({det_vida}) | {det}" if ok else det, a=a,
             quien=a["quien"] if ok else None)
    return r


class VideoArchivo:
    """Reproduce un archivo de video a RITMO REAL, como si fuera una cámara en vivo:
    si el análisis tarda, los cuadros intermedios se pierden igual que con una cámara."""

    def __init__(self, ruta):
        self.cap = cv2.VideoCapture(ruta)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 1 else 30.0
        self._i, self._t0 = 0, None

    def isOpened(self):
        return self.cap.isOpened()

    def read(self):
        if self._t0 is None:
            self._t0 = time.time()
        objetivo = int((time.time() - self._t0) * self.fps)
        while self._i < objetivo:              # saltar cuadros que ya "pasaron"
            if not self.cap.grab():
                return False, None
            self._i += 1
        ok, fr = self.cap.read()
        if not ok:
            return False, None
        self._i += 1
        falta = self._t0 + self._i / self.fps - time.time()
        if falta > 0:                          # no ir más rápido que el video
            time.sleep(falta)
        return True, fr

    def release(self):
        self.cap.release()


def duracion_video(ruta):
    cap = cv2.VideoCapture(ruta)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    finally:
        cap.release()
    return n / fps if fps > 1 and n > 0 else None


def muestrear_video(ruta, n=FRAMES_MUESTRA):
    """n cuadros repartidos a lo largo del video."""
    cap = cv2.VideoCapture(ruta)
    frames = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return frames
        for k in range(n):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (k + 0.5) / n))
            ok, fr = cap.read()
            if ok:
                frames.append(fr)
    finally:
        cap.release()
    return frames


# ------------------------------------------------------------ resultados (CSV)
def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def _media(valores):
    v = [x for x in (_num(x) for x in valores) if x is not None]
    return sum(v) / len(v) if v else None


def _r(x, nd=1):
    return None if x is None else round(x, nd)


def _fila(grupo, tipo, archivo, modo, intentos, concedidos, detalle, a=None, clip="",
          pct_real=None, pct_verif=None, quien=None, score=None, dist=None, umbral=None):
    if a is not None:
        pct_real = 100.0 * a["antispoof_real"] if pct_real is None else pct_real
        pct_verif = 100.0 * a["verificada"] if pct_verif is None else pct_verif
        score = a["antispoof_score"] if score is None else score
        dist = a["distancia"] if dist is None else dist
        umbral = a["umbral"] if umbral is None else umbral
    esperado = ESPERADO.get(grupo, "")
    cumple = ""
    if esperado and intentos:
        cumple = "si" if (concedidos == intentos if esperado == "concede" else concedidos == 0) else "no"
    return {"fecha": dt.datetime.now().isoformat(timespec="seconds"), "grupo": grupo,
            "tipo": tipo, "archivo": archivo, "clip": clip, "modo": modo,
            "intentos": intentos, "concedidos": concedidos,
            "antispoof_real_pct": _r(pct_real), "verificada_pct": _r(pct_verif),
            "antispoof_score": _r(score, 3), "distancia": _r(dist, 3), "umbral": _r(umbral, 3),
            "quien": quien or "", "esperado": esperado, "cumple": cumple, "detalle": detalle}


def cargar_filas():
    if not os.path.isfile(CSV_EVALUACION):
        return []
    with open(CSV_EVALUACION, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def calcular_resumen(filas):
    grupos = {}
    for r in filas:
        grupos.setdefault(r.get("grupo", ""), []).append(r)
    out = []
    for g, rs in grupos.items():
        intentos = sum(_num(r.get("intentos")) or 0 for r in rs)
        concedidos = sum(_num(r.get("concedidos")) or 0 for r in rs)
        cumples = [r.get("cumple") for r in rs if r.get("cumple")]
        out.append({
            "grupo": g, "pruebas": len(rs), "intentos": int(intentos), "concedidos": int(concedidos),
            "pct_acceso": _r(100.0 * concedidos / intentos) if intentos else None,
            "pct_antispoof_real": _r(_media(r.get("antispoof_real_pct") for r in rs)),
            "pct_verificada": _r(_media(r.get("verificada_pct") for r in rs)),
            "score_prom": _r(_media(r.get("antispoof_score") for r in rs), 3),
            "dist_prom": _r(_media(r.get("distancia") for r in rs), 3),
            "esperado": ESPERADO.get(g, ""),
            "cumple": "" if not cumples else ("si" if all(c == "si" for c in cumples) else "no"),
        })
    return sorted(out, key=lambda x: x["grupo"])


def guardar_filas(filas):
    os.makedirs(CARPETA_RESULTADOS, exist_ok=True)
    with open(CSV_EVALUACION, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        for r in filas:
            w.writerow({c: r.get(c, "") for c in COLUMNAS})
    with open(CSV_RESUMEN, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS_RESUMEN)
        w.writeheader()
        for r in calcular_resumen(filas):
            w.writerow({c: ("" if r[c] is None else r[c]) for c in COLUMNAS_RESUMEN})


def limpiar_resultados():
    """Elimina los CSV de resultados y las capturas guardadas de intentos en vivo."""
    for ruta in (CSV_EVALUACION, CSV_RESUMEN):
        if os.path.isfile(ruta):
            os.remove(ruta)
    capturas = os.path.join(CARPETA_RESULTADOS, "capturas")
    if os.path.isdir(capturas):
        for nombre in os.listdir(capturas):
            p = os.path.join(capturas, nombre)
            if os.path.isfile(p):
                os.remove(p)


def guardar_intento_vivo(escenario, uid, modo, r, clip="", stamp=None):
    """Guarda el cuadro usado en un intento con cámara y agrega la fila a los resultados."""
    stamp = stamp or dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    carpeta = os.path.join(CARPETA_RESULTADOS, "capturas")
    os.makedirs(carpeta, exist_ok=True)
    img = ""
    if r.get("frame") is not None:
        img = os.path.join(carpeta, f"{stamp}_{escenario}.jpg")
        cv2.imwrite(img, r["frame"])
    fila = _fila(escenario, "camara", img, modo, 1, int(bool(r["ok"])), r["detalle"],
                 a=r.get("a"), clip=clip if clip and os.path.isfile(clip) else "",
                 quien=r.get("quien"))
    filas = cargar_filas()
    filas.append(fila)
    guardar_filas(filas)
    return fila


# ------------------------------------------------------------ batería de pruebas
def _probar_foto(ruta, grupo, uid, modo):
    frame = leer_imagen(ruta)
    if frame is None:
        print(f"No se pudo leer la imagen: {ruta}")
        return None
    a = analizar(frame, uid, modo)
    ok, det = veredicto(a, modo)
    return _fila(grupo, "foto", ruta, modo, 1, int(ok), det + " [archivo, sin prueba de vida]",
                 a=a, quien=a["quien"] if ok else None)


def _probar_video(ruta, grupo, uid, modo, reps):
    aviso = ""
    dur = duracion_video(ruta)
    if dur is not None and dur < DURACION_MIN_VIDEO:
        aviso = (f"AVISO: el video dura {dur:.0f} s (<{DURACION_MIN_VIDEO} s) y puede "
                 f"terminar antes del desafío. ")
    # (a) capas pasiva e identidad sobre cuadros muestreados
    muestras = [analizar(fr, uid, modo) for fr in muestrear_video(ruta)]
    pct_real = pct_verif = score = dist = umbral = None
    if muestras:
        pct_real = 100.0 * sum(m["antispoof_real"] for m in muestras) / len(muestras)
        pct_verif = 100.0 * sum(m["verificada"] for m in muestras) / len(muestras)
        score = _media(m["antispoof_score"] for m in muestras)
        dist = _media(m["distancia"] for m in muestras)
        umbral = next((m["umbral"] for m in muestras if m["umbral"] is not None), None)
    # (b) flujo completo (anti-spoofing + parpadeos aleatorios + identidad), `reps` veces
    concedidos, intentos, detalles, quien = 0, 0, [], None
    for i in range(reps):
        cap = VideoArchivo(ruta)
        if not cap.isOpened():
            detalles.append("no se pudo abrir el video")
            break
        try:
            r = intento_camara(cap, uid, modo)
        finally:
            cap.release()
        intentos += 1
        concedidos += int(r["ok"])
        quien = r["quien"] or quien
        detalles.append(f"#{i + 1}: {r['detalle']}")
    return _fila(grupo, "video", ruta, modo, intentos, concedidos,
                 aviso + " | ".join(detalles), pct_real=pct_real, pct_verif=pct_verif,
                 quien=quien, score=score, dist=dist, umbral=umbral)


def evaluar_carpeta(carpeta, uid, modo="1:1", reps=3, on_progreso=None):
    grupos = sorted(d for d in os.listdir(carpeta) if os.path.isdir(os.path.join(carpeta, d)))
    if not grupos:
        raise SystemExit("La carpeta debe tener subcarpetas (real_foto, ia_video, ...)")
    items = []
    for g in grupos:
        base = os.path.join(carpeta, g)
        for nombre in sorted(os.listdir(base)):
            ruta = os.path.abspath(os.path.join(base, nombre))
            ext = os.path.splitext(nombre)[1].lower()
            if ext in EXT_IMG or ext in EXT_VID:
                items.append((g, nombre, ruta, ext))
    filas = []
    total = len(items)
    for idx, (g, nombre, ruta, ext) in enumerate(items, start=1):
        _notificar(on_progreso, fase="evaluar", actual=idx, total=total, grupo=g, archivo=nombre)
        try:
            if ext in EXT_IMG:
                fila = _probar_foto(ruta, g, uid, modo)
            else:
                print(f"[{g}] {nombre}: reproduciendo {reps} vez/veces a ritmo real...")
                fila = _probar_video(ruta, g, uid, modo, reps)
        except Exception as e:  # noqa: BLE001
            print(f"[{g}] {nombre}: error ({e})")
            continue
        if fila:
            filas.append(fila)
            print(f"[{g}] {nombre}: {fila['concedidos']}/{fila['intentos']} concedidos - "
                  f"{fila['detalle'][:100]}")
    return filas


def texto_resumen(resumen):
    cab = (f"{'grupo':<22}{'int':>4}{'conc':>5}{'%acc':>7}{'%real':>7}{'%verif':>7}"
           f"{'esperado':>10}{'cumple':>8}")
    lineas = [cab]
    f = lambda x: "-" if x is None else x  # noqa: E731
    for r in resumen:
        lineas.append(f"{r['grupo']:<22}{r['intentos']:>4}{r['concedidos']:>5}"
                      f"{f(r['pct_acceso']):>7}{f(r['pct_antispoof_real']):>7}"
                      f"{f(r['pct_verificada']):>7}{r['esperado'] or '-':>10}{r['cumple'] or '-':>8}")
    return "\n".join(lineas)


def ejecutar_bateria(carpeta, uid, modo="1:1", reps=3, on_progreso=None):
    """Corre todas las pruebas de la carpeta y guarda resultados (conserva los intentos en vivo)."""
    if modo == "1:1":
        ruta_plantilla(uid)  # falla pronto si no existe
    elif not plantillas_registradas():
        raise SystemExit("No hay plantillas registradas (modo 1:N).")
    filas = evaluar_carpeta(carpeta, uid, modo, reps, on_progreso=on_progreso)
    if not filas:
        raise SystemExit("No se encontraron imágenes ni videos en las subcarpetas.")
    conservar = [r for r in cargar_filas() if r.get("tipo") == "camara"]
    guardar_filas(conservar + filas)
    print("=== RESUMEN POR GRUPO ===\n" + texto_resumen(calcular_resumen(conservar + filas)))
    return filas


# ------------------------------------------------------------------ modos CLI
def modo_acceso(a):
    uid, modo = a.id, a.modo
    if modo == "1:1":
        ruta_plantilla(uid)
    elif not plantillas_registradas():
        raise SystemExit("No hay plantillas registradas (modo 1:N).")
    clave = clave_bloqueo(uid, modo)
    espera = segundos_bloqueado(clave)
    if espera:
        print(f"Usuario bloqueado: reintente en {espera} s")
        return

    if a.imagen:
        frame = leer_imagen(a.imagen)
        if frame is None:
            raise SystemExit(f"No se pudo leer la imagen: {a.imagen}")
        ok, det, an = evaluar_imagen(frame, uid, modo)
        print("ACCESO CONCEDIDO" if ok else "ACCESO DENEGADO", "-", det, "(modo prueba, sin liveness)")
        auditar(an["quien"] or uid or "desconocido", ok, det + f" [modo imagen] [{modo}]")
        return

    cap = cv2.VideoCapture(a.camara)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la cámara")
    try:
        for i in range(MAX_INTENTOS):
            r = intento_camara(cap, uid, modo)
            auditar(r["quien"] or uid or "desconocido", r["ok"], r["detalle"] + f" [{modo}]")
            registrar_resultado(clave, r["ok"])
            guardar_intento_vivo(a.escenario, uid, modo, r)
            print(f"Intento {i + 1}:", "CONCEDIDO" if r["ok"] else "DENEGADO", "-", r["detalle"])
            if r["ok"]:
                break
        else:
            print("Demasiados intentos: usuario bloqueado temporalmente")
    finally:
        cap.release()


def modo_evaluar(a):
    ejecutar_bateria(a.evaluar, a.id, a.modo, a.reps)
    print("\nLectura: en los grupos de ataque se espera 0% de acceso.")
    print("Si 'ia_*' obtiene acceso, deepface solo NO cubre identidad sintética ni deepfakes.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", help="ID declarado (obligatorio en modo 1:1)")
    ap.add_argument("--modo", choices=["1:1", "1:N"], default="1:1")
    ap.add_argument("--imagen")
    ap.add_argument("--camara", type=int)
    ap.add_argument("--evaluar", help="carpeta con subcarpetas por grupo (fotos y videos)")
    ap.add_argument("--reps", type=int, default=3, help="repeticiones por video en --evaluar")
    ap.add_argument("--escenario", default="en_vivo_real", help="etiqueta de la prueba con cámara")
    a = ap.parse_args()
    a.id = id_valido(a.id) if a.id else None
    if a.modo == "1:1" and not a.id:
        ap.error("--id es obligatorio en modo 1:1")

    if a.evaluar:
        modo_evaluar(a)
    elif a.imagen or a.camara is not None:
        modo_acceso(a)
    else:
        ap.error("indique --camara N, --imagen RUTA o --evaluar CARPETA")


if __name__ == "__main__":
    main()