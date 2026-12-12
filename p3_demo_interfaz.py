"""
Pregunta 3 (demo interactiva) - Verificación 1:1 vs. reconocimiento 1:N, lado a lado.

Una misma foto de consulta (del dataset, subida o tomada con la cámara) pasa por
el flujo de trabajo. Las dos columnas muestran en vivo cada paso:

  Pasos COMPARTIDOS (se calculan UNA sola vez y sirven a ambos):
     1. Detección   2. Alineación   3. Embedding
  Pasos que los DIFERENCIAN:
     4. Comparación: 1 plantilla (1:1) vs. N plantillas (1:N)
     5. Decisión:    umbral sobre 1 distancia vs. ranking top-k + umbral

La galería real son las fotos del dataset de deepface agrupadas en 13 personas
(según master.csv y face-recognition-pivot.csv). Para llegar a N grande se agregan
vectores sintéticos normalizados: solo sirven para medir el costo de buscar, no la
exactitud (ver la nota de falsos positivos en la app).

Uso (cualquiera de las dos):
    python p3_demo_interfaz.py                      <- se abre solo en el navegador
    .venv\\Scripts\\streamlit run p3_demo_interfaz.py
"""
import csv
import glob
import math
import os
import sys
import time

for _f in (sys.stdout, sys.stderr):   # la consola de Windows (cp1252) no imprime emojis de deepface
    try:
        _f.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

AQUI = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("DEEPFACE_HOME", AQUI)          # pesos en ./.deepface/weights
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def _lanzar_streamlit_si_hace_falta():
    """Permite abrir la demo con un simple `python p3_demo_interfaz.py`:
    si no estamos dentro de Streamlit, se relanza con el Python del .venv."""
    try:
        from streamlit import runtime
        if runtime.exists():          # ya estamos dentro de `streamlit run`
            return
    except ImportError:
        pass
    import subprocess
    py_venv = os.path.join(AQUI, ".venv", "Scripts", "python.exe")
    py = py_venv if os.path.exists(py_venv) else sys.executable
    env = dict(os.environ, PYTHONUTF8="1")
    print("Abriendo la demo en el navegador (http://localhost:8501). Ctrl+C para cerrar.")
    try:
        subprocess.call([py, "-m", "streamlit", "run", os.path.abspath(__file__)], cwd=AQUI, env=env)
    except KeyboardInterrupt:
        pass
    sys.exit(0)


if __name__ == "__main__":
    _lanzar_streamlit_si_hace_falta()

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from deepface import DeepFace

DATASET = os.path.join(AQUI, "deepface_repo", "tests", "unit", "dataset")
RESULTADOS = os.path.join(AQUI, "resultados")
MODELO = "Facenet512"
N_SINT_BLOQUE = 100_000      # bloque sintético reutilizado para llegar a 1 M
CHUNK = 50_000               # tamaño de cada lote de comparación (para la barra de progreso)
COLOR_COMP = "#4C72B0"       # pasos compartidos
COLOR_1A1 = "#55A868"
COLOR_1AN = "#C44E52"

st.set_page_config(page_title="P3 · Verificación 1:1 vs Reconocimiento 1:N", layout="wide")


# ----------------------------------------------------------------- datos y modelos
def umbral_por_defecto():
    try:
        from deepface.modules.verification import find_threshold
        return float(find_threshold(MODELO, "cosine"))
    except Exception:
        return 0.30


def identidades():
    """Agrupa las fotos por persona uniendo los pares 'Yes' de los dos CSV del dataset."""
    padre = {}

    def raiz(x):
        padre.setdefault(x, x)
        while padre[x] != x:
            x = padre[x]
        return x

    for nombre, col in [("master.csv", "Decision"), ("face-recognition-pivot.csv", "decision")]:
        ruta = os.path.join(DATASET, nombre)
        if not os.path.exists(ruta):
            continue
        for fila in csv.DictReader(open(ruta, encoding="utf-8")):
            a, b = os.path.basename(fila["file_x"]), os.path.basename(fila["file_y"])
            _ = (raiz(a), raiz(b))   # asignado: si no, la "magia" de Streamlit lo imprime
            if fila[col] == "Yes":
                padre[raiz(a)] = raiz(b)
    grupos = {}
    for f in sorted(glob.glob(os.path.join(DATASET, "img*.jpg"))):
        b = os.path.basename(f)
        if "reflection" in b:
            continue
        grupos.setdefault(raiz(b), []).append(b)
    grupos = sorted(grupos.values(), key=lambda g: (-len(g), g[0]))
    return {foto: f"Persona {i + 1:02d}" for i, g in enumerate(grupos) for foto in g}


@st.cache_resource(show_spinner="Cargando modelos (la 1ra vez descarga los pesos)...")
def cargar_modelos(detector):
    img = cv2.imread(os.path.join(DATASET, "img1.jpg"))
    DeepFace.extract_faces(img, detector_backend=detector, enforce_detection=False, align=False)
    DeepFace.represent(img[:160, :160], model_name=MODELO, detector_backend="skip",
                       enforce_detection=False)
    return True


@st.cache_resource(show_spinner="Generando bloque de vectores sintéticos...")
def bloque_sintetico(dim):
    rng = np.random.default_rng(0)
    s = rng.standard_normal((N_SINT_BLOQUE, dim), dtype=np.float32)
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    return s


# ----------------------------------------------------------------- pasos del flujo
def paso_detectar(img, detector):
    t = time.perf_counter()
    caras = DeepFace.extract_faces(img, detector_backend=detector, enforce_detection=False,
                                   align=False)
    dt = time.perf_counter() - t
    caras = [c for c in caras if c.get("confidence", 0) > 0]
    if not caras:
        return None, dt
    mejor = max(caras, key=lambda c: c["facial_area"]["w"] * c["facial_area"]["h"])
    return mejor["facial_area"], dt


def paso_alinear(img, area):
    t = time.perf_counter()
    ojos = [area.get("left_eye"), area.get("right_eye")]
    angulo = 0.0
    rot = img
    if all(o is not None for o in ojos):
        p1, p2 = sorted(ojos, key=lambda p: p[0])
        angulo = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
        centro = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)
        M = cv2.getRotationMatrix2D(centro, angulo, 1.0)
        rot = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                             borderMode=cv2.BORDER_REPLICATE)
    x, y, w, h = (int(area[k]) for k in ("x", "y", "w", "h"))
    recorte = rot[max(y, 0):y + h, max(x, 0):x + w].copy()
    return recorte, angulo, time.perf_counter() - t


def paso_embedding(recorte):
    t = time.perf_counter()
    r = DeepFace.represent(recorte, model_name=MODELO, detector_backend="skip",
                           enforce_detection=False)
    v = np.asarray(r[0]["embedding"], dtype=np.float32)
    v /= np.linalg.norm(v)
    return v, time.perf_counter() - t


def flujo_completo(img, detector):
    area, t_det = paso_detectar(img, detector)
    if area is None:
        return None
    recorte, ang, t_ali = paso_alinear(img, area)
    v, t_emb = paso_embedding(recorte)
    return v, t_det, t_ali, t_emb


def galeria(detector):
    """Embeddings de todas las fotos del dataset (inscripción). Se guardan en disco."""
    ruta = os.path.join(RESULTADOS, f"p3_galeria_{MODELO}_{detector}.npz")
    if os.path.exists(ruta):
        z = np.load(ruta)
        return z["emb"], list(z["archivos"]), z["t_inscripcion"]
    os.makedirs(RESULTADOS, exist_ok=True)
    nombres = identidades()
    archivos = sorted(nombres)
    barra = st.progress(0.0, text="Inscribiendo la galería (solo la 1ra vez)...")
    embs, arch, tiempos = [], [], []
    for i, a in enumerate(archivos):
        r = flujo_completo(cv2.imread(os.path.join(DATASET, a)), detector)
        if r is not None:
            embs.append(r[0])
            arch.append(a)
            tiempos.append(sum(r[1:]))
        barra.progress((i + 1) / len(archivos), text=f"Inscribiendo {a} ({i + 1}/{len(archivos)})")
    barra.empty()
    emb = np.stack(embs)
    np.savez(ruta, emb=emb, archivos=np.array(arch), t_inscripcion=np.array(tiempos))
    return emb, arch, np.array(tiempos)


def buscar_1aN(q, G, etiquetas, N, S, al_avanzar=None, k=5):
    """Compara q contra N plantillas: G reales + (N-len(G)) sintéticas, por lotes.
    Solo se cronometra la aritmética, no el dibujo de la interfaz."""
    t_total = 0.0
    n_real = min(N, len(G))
    t = time.perf_counter()
    d = 1.0 - G[:n_real] @ q
    t_total += time.perf_counter() - t
    candidatos = [(float(d[i]), etiquetas[i], i) for i in np.argsort(d)[:k]]
    restantes, hechos = N - n_real, 0
    if al_avanzar:
        al_avanzar(n_real, t_total)
    while hechos < restantes:
        n = min(CHUNK, restantes - hechos)
        off = hechos % len(S)
        t = time.perf_counter()
        d = 1.0 - S[off:off + n] @ q
        idx = np.argpartition(d, k)[:k] if n > k else np.arange(n)
        t_total += time.perf_counter() - t
        candidatos += [(float(d[i]), "sintético", n_real + hechos + int(i)) for i in idx]
        candidatos = sorted(candidatos)[:k]
        hechos += n
        if al_avanzar:
            al_avanzar(n_real + hechos, t_total)
    return t_total, candidatos


def tiempo_1a1(q, t_vec, reps=2000):
    t = time.perf_counter()
    for _ in range(reps):
        d = 1.0 - float(t_vec @ q)
    return (time.perf_counter() - t) / reps, d


# ----------------------------------------------------------------- utilidades de dibujo
def rgb(img):
    return img[:, :, ::-1]


def dibujar_caja(img, area):
    out = img.copy()
    x, y, w, h = (int(area[k]) for k in ("x", "y", "w", "h"))
    g = max(2, img.shape[1] // 200)
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), g)
    for o in (area.get("left_eye"), area.get("right_eye")):
        if o is not None:
            cv2.circle(out, (int(o[0]), int(o[1])), g * 2, (0, 0, 255), -1)
    return out


def fig_embedding(v):
    fig, ax = plt.subplots(figsize=(3.2, 1.1))
    ax.imshow(v.reshape(16, -1), cmap="coolwarm", aspect="auto")
    ax.set_axis_off()
    fig.tight_layout(pad=0.1)
    return fig


def ms(s):
    return f"{s * 1000:,.3f} ms" if s < 0.01 else f"{s * 1000:,.1f} ms"


def duracion_humana(seg):
    for u, f in [("días", 86400), ("horas", 3600), ("min", 60)]:
        if seg >= f:
            return f"{seg / f:,.1f} {u}"
    return f"{seg:,.1f} s"


def etiqueta_paso(num, nombre, t=None, compartido=False, estado="ok"):
    icono = {"ok": "✅", "run": "⏳", "wait": "⬜"}[estado]
    marca = " 🔗 *compartido*" if compartido else ""
    tt = f" — **{ms(t)}**" if t is not None else ""
    return f"{icono} **{num}. {nombre}**{tt}{marca}"


# ----------------------------------------------------------------- interfaz
st.title("Pregunta 3 · Verificación facial 1:1 vs. Reconocimiento facial 1:N")
st.caption("La misma foto pasa por el mismo flujo. Los pasos 🔗 se calculan **una sola vez** y "
           "sirven a ambos; solo los pasos 4 y 5 son distintos.")

with st.sidebar:
    st.header("Configuración")
    detector = st.selectbox("Detector", ["retinaface", "yunet", "mtcnn", "opencv"], index=0,
                            help="retinaface: más preciso y lento · yunet/opencv: más rápidos")
    N = st.select_slider("Personas en la galería (N) para 1:N",
                         options=[13, 100, 1_000, 10_000, 100_000, 1_000_000], value=1_000_000,
                         format_func=lambda n: f"{n:,}")
    umbral = st.slider("Umbral de distancia coseno", 0.05, 0.80, umbral_por_defecto(), 0.01)
    far = st.select_slider("FAR por comparación (para estimar falsos positivos)",
                           options=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6], value=1e-4,
                           format_func=lambda x: f"{x:g}")
    lento = st.toggle("Animación en cámara lenta", value=True,
                      help="Solo agrega pausas visuales; los tiempos mostrados son los medidos.")

if not os.path.isdir(DATASET):
    st.error(f"No encuentro el dataset en {DATASET}. Clona deepface en ./deepface_repo")
    st.stop()

cargar_modelos(detector)
nombres = identidades()
G_base, archivos_g, t_insc = galeria(detector)
S = bloque_sintetico(G_base.shape[1])
if "extra" not in st.session_state:
    st.session_state.extra = []     # [(nombre, emb, miniatura)] inscritos desde la cámara

# --- entrada
st.subheader("1 · Foto de consulta")
c_in, c_prev = st.columns([2, 1])
with c_in:
    fuente = st.radio("Fuente", ["Foto del dataset", "Cámara", "Subir archivo"], horizontal=True)
    img, archivo_q = None, None
    if fuente == "Foto del dataset":
        num = lambda a: int("".join(ch for ch in a if ch.isdigit()) or 0)
        por_persona = {}
        for a in sorted(archivos_g, key=num):
            por_persona.setdefault(nombres.get(a, "?"), []).append(a)
        lista_p = sorted(por_persona)
        p_def = nombres.get("img2.jpg", lista_p[0])
        cp1, cp2 = st.columns(2)
        persona_q = cp1.selectbox("Persona", lista_p,
                                  index=lista_p.index(p_def) if p_def in lista_p else 0,
                                  format_func=lambda p: f"{p}  ({len(por_persona[p])} fotos)")
        fotos_p = por_persona[persona_q]
        archivo_q = cp2.selectbox("Foto", fotos_p,
                                  index=fotos_p.index("img2.jpg") if "img2.jpg" in fotos_p else 0)
        img = cv2.imread(os.path.join(DATASET, archivo_q))
    elif fuente == "Cámara":
        foto = st.camera_input("Toma una foto")
        if foto is not None:
            img = cv2.imdecode(np.frombuffer(foto.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    else:
        foto = st.file_uploader("Imagen", type=["jpg", "jpeg", "png"])
        if foto is not None:
            img = cv2.imdecode(np.frombuffer(foto.getvalue(), np.uint8), cv2.IMREAD_COLOR)

# galería efectiva: sin la foto de consulta (leave-one-out) + personas inscritas con la cámara
mask = [a != archivo_q for a in archivos_g]
G = G_base[mask]
etq = [nombres[a] for a, m in zip(archivos_g, mask) if m]
arch_eff = [a for a, m in zip(archivos_g, mask) if m]
for nombre, e, _ in st.session_state.extra:
    G = np.vstack([G, e[None]])
    etq.append(nombre)
    arch_eff.append(None)
personas = sorted(set(etq))

with c_in:
    verdad = nombres.get(archivo_q) if archivo_q else None
    reclamo = st.selectbox("Para 1:1 — ¿quién **dice** ser?", personas,
                           index=personas.index(verdad) if verdad in personas else 0,
                           key=f"reclamo_{archivo_q}",
                           help="Cámbialo a otra persona para simular a un impostor.")
with c_prev:
    if img is not None:
        st.image(rgb(img), caption="Consulta", width=230)

if img is None:
    st.info("Elige o toma una foto para empezar.")
    st.stop()

correr = st.button("▶ Ejecutar verificación y reconocimiento a la vez", type="primary",
                   use_container_width=True)

# --- las dos columnas
st.subheader("2 · Flujo de trabajo, paso a paso")
col1, col2 = st.columns(2, gap="large")
with col1:
    caja1 = st.container(border=True)
    caja1.markdown(f"### 🔐 Verificación 1:1\n*«¿Eres **{reclamo}**?»* — compara con **1** plantilla")
    ph1 = [caja1.empty() for _ in range(5)]
with col2:
    caja2 = st.container(border=True)
    caja2.markdown(f"### 🔎 Reconocimiento 1:N\n*«¿Quién eres?»* — compara con **N = {N:,}** plantillas")
    ph2 = [caja2.empty() for _ in range(5)]

NOMBRES = ["Detección", "Alineación", "Embedding (Facenet512, 512-D)", "Comparación", "Decisión"]
for i in range(5):
    ph1[i].markdown(etiqueta_paso(i + 1, NOMBRES[i], estado="wait"))
    ph2[i].markdown(etiqueta_paso(i + 1, NOMBRES[i], estado="wait"))


def pintar_compartido(i, t, contenido):
    for ph in (ph1[i], ph2[i]):
        with ph.container():
            st.markdown(etiqueta_paso(i + 1, NOMBRES[i], t, compartido=True))
            contenido()


def pausa(s):
    if lento:
        time.sleep(s)


def mini(arch):
    return rgb(cv2.imread(os.path.join(DATASET, arch))) if arch else None


def pintar_top(candidatos, contenedor):
    cols = contenedor.columns(len(candidatos))
    for c, (d, et, idx) in zip(cols, candidatos):
        with c:
            if et == "sintético":
                st.markdown("🎲")
                st.caption(f"sintético #{idx:,}\nd = {d:.3f}")
            else:
                a = arch_eff[idx]
                if a:
                    st.image(mini(a), width=80)
                else:
                    th = next(x[2] for x in st.session_state.extra if x[0] == et)
                    st.image(th, width=80)
                st.caption(f"{et}\nd = {d:.3f} {'✅' if d < umbral else ''}")


if correr:
    for i in range(3):
        ph1[i].markdown(etiqueta_paso(i + 1, NOMBRES[i], estado="run"))
        ph2[i].markdown(etiqueta_paso(i + 1, NOMBRES[i], estado="run"))
        if i == 0:
            area, t_det = paso_detectar(img, detector)
            if area is None:
                st.error("No se detectó ningún rostro en la consulta.")
                st.stop()
            pintar_compartido(0, t_det, lambda: st.image(rgb(dibujar_caja(img, area)), width=220,
                                                         caption="rostro + ojos"))
        elif i == 1:
            recorte, ang, t_ali = paso_alinear(img, area)
            pintar_compartido(1, t_ali, lambda: st.image(rgb(recorte), width=110,
                                                         caption=f"rotado {ang:+.1f}° según los ojos"))
        else:
            q, t_emb = paso_embedding(recorte)
            pintar_compartido(2, t_emb, lambda: st.pyplot(fig_embedding(q), clear_figure=True))
        pausa(0.5)

    # --- paso 4 y 5 en 1:1 (instantáneo)
    pos = [j for j, e in enumerate(etq) if e == reclamo]
    t1, d1 = tiempo_1a1(q, G[pos[0]])
    with ph1[3].container():
        st.markdown(etiqueta_paso(4, "Comparación", t1))
        st.markdown(f"1 distancia contra la plantilla de **{reclamo}**: `d = {d1:.3f}`")
    acepta = d1 < umbral
    with ph1[4].container():
        st.markdown(etiqueta_paso(5, "Decisión", 0))
        st.markdown(f"`{d1:.3f} {'<' if acepta else '≥'} {umbral:.2f}` → "
                    + (f"✅ **SÍ es {reclamo}**" if acepta else f"❌ **NO es {reclamo}**"))
        st.success("🏁 Terminó")

    # --- paso 4 y 5 en 1:N (por lotes, con progreso)
    with ph2[3].container():
        st.markdown(etiqueta_paso(4, "Comparación", estado="run"))
        barra = st.progress(0.0)
        txt = st.empty()

    def avance(hechas, t):
        barra.progress(hechas / N)
        txt.markdown(f"Comparadas **{hechas:,} / {N:,}** — {ms(t)} de cálculo")
        pausa(0.06)

    tN, top = buscar_1aN(q, G, etq, N, S, avance)
    with ph2[3].container():
        st.markdown(etiqueta_paso(4, "Comparación", tN))
        st.progress(1.0)
        st.markdown(f"{N:,} distancias → **{tN / max(t1, 1e-9):,.0f}× más** que en 1:1")
    t = time.perf_counter()
    mejor_d, mejor_et, _ = top[0]
    t_rank = time.perf_counter() - t
    with ph2[4].container():
        st.markdown(etiqueta_paso(5, "Decisión (ranking top-5 + umbral)", t_rank))
        pintar_top(top, st)
        if mejor_d < umbral:
            st.markdown(f"→ ✅ **Es {mejor_et}** (d = {mejor_d:.3f})")
        else:
            st.markdown(f"→ ❓ **Desconocido** (mejor d = {mejor_d:.3f} ≥ {umbral:.2f})")
        st.success("🏁 Terminó")

    st.session_state.res = dict(t_det=t_det, t_ali=t_ali, t_emb=t_emb, t1=t1, tN=tN, N=N,
                                q=q, img=img, recorte=recorte, d1=d1, acepta=acepta,
                                reclamo=reclamo, top=top)

# ----------------------------------------------------------------- resultados
res = st.session_state.get("res")
if not res:
    st.stop()
if not correr:
    st.caption("Mostrando la última ejecución. Pulsa ▶ para repetir con la configuración actual.")

st.subheader("3 · ¿Dónde se va el tiempo y desde cuándo empieza a demorar?")
compartido = res["t_det"] + res["t_ali"] + res["t_emb"]
t_insc_med = float(np.median(t_insc))
costo_por_persona = res["tN"] / res["N"]                 # s por cada plantilla comparada
N_doble = compartido / max(costo_por_persona, 1e-15)     # N donde buscar cuesta = todo lo demás


def n_corto(n):
    for u, u1, f in [(" mil millones", " mil millones", 1e9), (" millones", " millón", 1e6),
                     (" mil", " mil", 1e3)]:
        if n >= f:
            v = f"{n / f:,.0f}" if n / f >= 10 else f"{n / f:.1f}".rstrip("0").rstrip(".")
            return v + (u1 if v == "1" else u)
    return f"{n:,.0f}"


g1, g2 = st.columns([1, 1], gap="large")

# --- Gráfico A: una consulta, con el tiempo de cada paso escrito encima
with g1:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    pasos = [("1. Detección", res["t_det"], 1.0), ("2. Alineación", res["t_ali"], .7),
             ("3. Embedding", res["t_emb"], .45)]
    total_max = compartido + max(res["tN"], res["t1"])
    for fila, (nombre, tc, col) in enumerate([("Reconocimiento 1:N", res["tN"], COLOR_1AN),
                                              ("Verificación 1:1", res["t1"], COLOR_1A1)]):
        x = 0.0
        for (lab, dur, alpha) in pasos:
            ax.barh(fila, dur, left=x, color=COLOR_COMP, alpha=alpha, edgecolor="white", height=.55)
            if dur / total_max > 0.12:            # solo se escribe si cabe
                ax.text(x + dur / 2, fila, f"{lab}\n{dur:.2f} s", ha="center", va="center",
                        color="white", fontsize=8, fontweight="bold")
            x += dur
        ax.barh(fila, max(tc, total_max * 0.004), left=x, color=col, height=.55)
        ax.annotate(f"4. Comparación\n+{ms(tc)}", xy=(x + tc, fila), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=col, fontweight="bold")
    ax.axvline(compartido, color="k", ls="--", lw=1)
    ax.text(compartido, 1.48, "aquí se separan ↓", ha="right", va="bottom", fontsize=9)
    ax.text(res["t_det"] + res["t_ali"] / 2, -0.33, f"2. Alineación: {res['t_ali'] * 1000:.0f} ms ↑",
            ha="center", va="top", fontsize=7, color=COLOR_COMP)
    ax.text(compartido / 2, -0.62, f"COMPARTIDO (se calcula 1 vez): {compartido:.2f} s",
            ha="center", va="top", fontsize=9, color=COLOR_COMP, fontweight="bold")
    ax.set_yticks([0, 1], ["1:N", "1:1"])
    ax.set_xlim(0, total_max * 1.35)
    ax.set_ylim(-1.0, 1.75)
    ax.set_xlabel("segundos")
    ax.set_title(f"Una consulta (N = {res['N']:,})", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)

# --- Gráfico B: tiempo total según N → dónde empieza a demorar
with g2:
    n = np.logspace(0, 9.3, 300)
    t_1a1 = np.full_like(n, compartido + res["t1"])
    t_1an = compartido + costo_por_persona * n
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(n, t_1a1, color=COLOR_1A1, lw=2.5, label="Verificación 1:1 (siempre igual)")
    medido = n <= res["N"]
    ax.plot(n[medido], t_1an[medido], color=COLOR_1AN, lw=2.5, label="Reconocimiento 1:N (medido)")
    ax.plot(n[~medido], t_1an[~medido], color=COLOR_1AN, lw=2.5, ls="--",
            label="Reconocimiento 1:N (proyectado, O(N))")
    ax.plot(res["N"], compartido + res["tN"], "o", color=COLOR_1AN)
    ax.annotate(f"tu prueba: N={n_corto(res['N'])}\n{compartido + res['tN']:.2f} s",
                xy=(res["N"], compartido + res["tN"]), xytext=(-95, 28), textcoords="offset points",
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=.8))
    ax.axvline(N_doble, color="k", ls=":", lw=1.2)
    ax.annotate(f"AQUÍ EMPIEZA A DEMORAR\nN ≈ {n_corto(N_doble)}: buscar ya\ncuesta lo mismo que\n"
                f"todo lo demás (×2)", xy=(N_doble, 2 * compartido), xytext=(-150, 45),
                textcoords="offset points", fontsize=8, fontweight="bold",
                arrowprops=dict(arrowstyle="->", lw=1))
    for ref, nombre in [(1e3, "una empresa"), (3.4e7, "Perú"), (1.4e9, "India")]:
        if ref <= n[-1]:
            ax.text(ref, 0.02, nombre, rotation=90, fontsize=7, color="gray",
                    transform=ax.get_xaxis_transform(), ha="right", va="bottom")
            ax.axvline(ref, color="gray", lw=.5, alpha=.4)
    ax.set_xscale("log")
    ax.set_ylim(0, max(6 * compartido, compartido * 1.5))
    ax.set_xlabel("N = personas en la galería (escala log)")
    ax.set_ylabel("tiempo total por consulta (s)")
    ax.set_title("¿Desde qué N el reconocimiento se vuelve lento?", fontsize=11)
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, which="major", alpha=.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)

st.info(
    f"**Lectura:** los pasos 1-3 cuestan **{compartido:.2f} s** y son idénticos en los dos. "
    f"La diferencia empieza en el paso 4: 1:1 suma **{ms(res['t1'])}** (1 comparación) y 1:N suma "
    f"**{ms(res['tN'])}** ({res['N']:,} comparaciones, {res['tN'] / max(res['t1'], 1e-9):,.0f}× más). "
    f"Cada persona extra agrega ~{costo_por_persona * 1e9:,.0f} ns, así que el tiempo de 1:N crece en línea "
    f"recta con N: a partir de **N ≈ {n_corto(N_doble)}** la búsqueda ya tarda tanto como todo el resto "
    f"y desde ahí el reconocimiento se vuelve claramente más lento; la verificación nunca cambia.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Pasos compartidos (1-3)", f"{compartido:.2f} s", help="detección + alineación + embedding")
c2.metric("Comparación 1:1", ms(res["t1"]))
c3.metric(f"Comparación 1:N (N={res['N']:,})", ms(res["tN"]),
          f"{res['tN'] / max(res['t1'], 1e-9):,.0f}× más lento", delta_color="inverse")
c4.metric(f"Costo oculto: inscribir N={res['N']:,}", duracion_humana(t_insc_med * res["N"]),
          help=f"Para buscar entre N personas, antes hay que calcular N embeddings "
               f"(mediana medida aquí: {ms(t_insc_med)} por foto). En 1:1 basta 1 plantilla.")

with st.expander("Más detalles (opcional): barrido real de N y falsos positivos"):
    cA, cB = st.columns(2)
    with cA:
        if st.button("Medir barrido de N (1 → 1 000 000)"):
            filas = []
            for nn in [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000]:
                tt = min(buscar_1aN(res["q"], G, etq, nn, S)[0] for _ in range(3)) if nn > 1 \
                    else tiempo_1a1(res["q"], G[0])[0]
                filas.append({"N": nn, "comparacion_ms": tt * 1000})
            st.session_state.barrido = pd.DataFrame(filas)
            st.session_state.barrido.to_csv(os.path.join(RESULTADOS, "p3_demo_barrido.csv"), index=False)
        if "barrido" in st.session_state:
            df = st.session_state.barrido
            fig, ax = plt.subplots(figsize=(6, 3.2))
            ax.loglog(df.N, df.comparacion_ms, "o-", color=COLOR_1AN, label="medido en esta PC")
            ax.axhline(compartido * 1000, color=COLOR_COMP, ls=":", label="pasos compartidos")
            ax.set_xlabel("N")
            ax.set_ylabel("comparación (ms)")
            ax.grid(True, which="both", alpha=.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            st.caption("Comprueba que el crecimiento es lineal: ×10 personas ≈ ×10 tiempo de comparación.")
    with cB:
        p_fp = 1 - (1 - far) ** res["N"]
        st.metric(f"P(≥1 falso positivo) con N={res['N']:,} y FAR={far:g}", f"{p_fp:.1%}")
        nn = np.logspace(0, 6, 200)
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.semilogx(nn, 1 - (1 - far) ** nn, color=COLOR_1AN)
        ax.axvline(res["N"], color="k", ls=":")
        ax.set_xlabel("N")
        ax.set_ylabel("P(≥1 falso positivo)")
        ax.grid(True, which="both", alpha=.3)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        st.caption("En 1:1 el riesgo es FAR (una sola comparación). En 1:N cada comparación es una "
                   "oportunidad de error: 1 − (1 − FAR)^N.")

st.subheader("4 · Respuesta: ¿qué comparten y qué los diferencia?")
st.markdown(f"""
| Paso | Verificación 1:1 | Reconocimiento 1:N | ¿Igual? |
|---|---|---|---|
| Entrada | foto **+ identidad declarada** (DNI, usuario) | solo la foto | ❌ |
| 1. Detección | {ms(res['t_det'])} | mismo cálculo | ✅ compartido |
| 2. Alineación | {ms(res['t_ali'])} | mismo cálculo | ✅ compartido |
| 3. Embedding | {ms(res['t_emb'])} | mismo vector de 512-D | ✅ compartido |
| 4. Comparación | **1** distancia → {ms(res['t1'])} | **N = {res['N']:,}** distancias → {ms(res['tN'])} | ❌ O(1) vs O(N) |
| 5. Decisión | umbral sobre 1 distancia (sí/no) | ranking top-k + umbral (¿quién? o desconocido) | ❌ |
| Base de datos | 1 plantilla del declarado | galería con N plantillas ({duracion_humana(t_insc_med * res['N'])} para inscribirla) | ❌ |
| Falsos positivos | FAR = {far:g} | 1−(1−FAR)^N = {p_fp:.1%} | ❌ |

**Ejemplos:** *1:1* → desbloquear el celular con Face ID, validar el DNI en una agencia bancaria,
control de acceso a un aula con código de estudiante. *1:N* → buscar a una persona en las cámaras
de un aeropuerto, etiquetar a los amigos en una foto, asistencia automática sin decir quién eres.
""")

# --- inscripción opcional desde la cámara (one-shot)
if fuente != "Foto del dataset":
    with st.expander("➕ Inscribir esta cara en la galería (one-shot) y volver a probar"):
        st.caption("Se guarda solo en la memoria de esta sesión. Usa únicamente caras con consentimiento.")
        nombre_nuevo = st.text_input("Nombre", "Yo")
        if st.button("Inscribir"):
            th = cv2.resize(res["recorte"], (80, 80))[:, :, ::-1]
            st.session_state.extra.append((nombre_nuevo, res["q"], th))
            st.success(f"{nombre_nuevo} inscrito. Toma otra foto y ejecuta de nuevo.")
            st.rerun()
