"""
Pregunta 3 - ¿Por qué el reconocimiento (1:N) es más lento que la verificación (1:1)?

Mide por separado:
  A) Pasos compartidos: detección + alineación + embedding (una vez por consulta).
  B) Paso que difiere: comparación contra 1 plantilla vs. contra N plantillas.

Para galerías grandes (hasta 1 millón) se completan las plantillas reales con
vectores aleatorios normalizados: solo sirven para medir el costo de búsqueda,
no la exactitud.

Uso:
    python p3_verificacion_vs_reconocimiento.py --dataset RUTA/dataset
Salida: resultados/p3_tiempos.csv, resultados/p3_tiempos.png, resultados/p3_falsos_positivos.png
"""
import argparse
import glob
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from deepface import DeepFace

MODELO, DETECTOR = "Facenet512", "retinaface"


def emb(ruta):
    r = DeepFace.represent(ruta, model_name=MODELO, detector_backend=DETECTOR,
                           enforce_detection=False)
    v = np.array(r[0]["embedding"], dtype=np.float32)
    return v / np.linalg.norm(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--salida", default="resultados")
    a = ap.parse_args()
    os.makedirs(a.salida, exist_ok=True)

    imgs = sorted(glob.glob(os.path.join(a.dataset, "img*.jpg")))
    emb(imgs[0])  # calentamiento: carga de pesos, no se mide

    # A) pasos compartidos
    t_pipeline = []
    galeria_real = []
    for ruta in imgs[:40]:
        t = time.perf_counter()
        galeria_real.append(emb(ruta))
        t_pipeline.append(time.perf_counter() - t)
    galeria_real = np.stack(galeria_real)
    consulta = galeria_real[0]
    t_shared = float(np.median(t_pipeline))
    print(f"Pasos compartidos (detectar+alinear+embedding): {t_shared*1000:.1f} ms por imagen (mediana)")

    # B) comparación
    rng = np.random.default_rng(0)
    filas = []
    for n in [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000]:
        if n <= len(galeria_real):
            g = galeria_real[:n]
        else:
            g = np.empty((n, galeria_real.shape[1]), dtype=np.float32)  # sin copias extra de memoria
            g[:len(galeria_real)] = galeria_real
            g[len(galeria_real):] = rng.standard_normal((n - len(galeria_real), g.shape[1]),
                                                        dtype=np.float32)
            g[len(galeria_real):] /= np.linalg.norm(g[len(galeria_real):], axis=1, keepdims=True)
        reps = 50 if n <= 10_000 else 5
        t = time.perf_counter()
        for _ in range(reps):
            d = 1 - g @ consulta          # N distancias coseno
            k = int(np.argmin(d))         # el más cercano (k-NN, k=1)
        t_cmp = (time.perf_counter() - t) / reps
        filas.append({"N_galeria": n, "tipo": "verificación 1:1" if n == 1 else "reconocimiento 1:N",
                      "comparacion_ms": t_cmp * 1000,
                      "total_ms": (t_shared + t_cmp) * 1000})
        print(f"N={n:>9,}  comparación={t_cmp*1000:9.3f} ms   total={(t_shared+t_cmp)*1000:9.1f} ms")

    df = pd.DataFrame(filas)
    df["pasos_compartidos_ms"] = t_shared * 1000
    df.to_csv(os.path.join(a.salida, "p3_tiempos.csv"), index=False)

    # DeepFace.find real sobre la carpeta (incluye la creación del índice la 1ra vez)
    for viejo in glob.glob(os.path.join(a.dataset, "ds_model_*")):
        os.remove(viejo)  # borra el índice previo para medir su construcción
    for intento in ["1ra llamada (crea índice)", "2da llamada (índice en caché)"]:
        t = time.perf_counter()
        DeepFace.find(imgs[0], db_path=a.dataset, model_name=MODELO,
                      detector_backend=DETECTOR, enforce_detection=False, silent=True)
        print(f"DeepFace.find {intento}: {time.perf_counter()-t:.2f} s")
    t = time.perf_counter()
    DeepFace.verify(imgs[0], imgs[1], model_name=MODELO, detector_backend=DETECTOR,
                    enforce_detection=False)
    print(f"DeepFace.verify (2 imágenes): {time.perf_counter()-t:.2f} s")

    plt.figure(figsize=(7, 4))
    plt.loglog(df.N_galeria, df.comparacion_ms, "o-")
    plt.xlabel("Personas en la galería (N)")
    plt.ylabel("Tiempo de comparación (ms)")
    plt.grid(True, which="both", alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(a.salida, "p3_tiempos.png"), dpi=150)

    # probabilidad de al menos un falso positivo en 1:N
    n = np.logspace(0, 6, 200)
    plt.figure(figsize=(7, 4))
    for far in [1e-2, 1e-3, 1e-4, 1e-6]:
        plt.semilogx(n, 1 - (1 - far) ** n, label=f"FAR = {far:g}")
    plt.xlabel("Personas en la galería (N)")
    plt.ylabel("P(al menos un falso positivo)")
    plt.legend()
    plt.grid(True, which="both", alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(a.salida, "p3_falsos_positivos.png"), dpi=150)


if __name__ == "__main__":
    main()
