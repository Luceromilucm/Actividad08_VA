"""
Actividad 08 - Ítem 4 | Comparador de detectores de rostros (todo en un solo archivo)
MTCNN (cascada de 3 etapas) vs YOLO, RetinaFace y MediaPipe (una pasada).

Instalación:
    pip install customtkinter facenet-pytorch ultralytics huggingface_hub retina-face \
                mediapipe opencv-python pillow

Ejecutar:
    python comparador_rostros.py
"""
import time

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Cada detector devuelve: lista de dicts {box:(x1,y1,x2,y2), score:float, pts:[(x,y),...]}
# Entrada común: imagen BGR (OpenCV).
# ----------------------------------------------------------------------------


def build_mtcnn():
    import torch
    from facenet_pytorch import MTCNN
    from PIL import Image

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = MTCNN(keep_all=True, device=dev)

    def run(bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes, probs, pts = m.detect(Image.fromarray(rgb), landmarks=True)
        out = []
        if boxes is not None:
            for b, p, l in zip(boxes, probs, pts):
                out.append({"box": tuple(map(int, b)), "score": float(p),
                            "pts": [tuple(map(int, q)) for q in l]})
        return out

    return run


def build_yolo():
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO

    # YOLOv8 entrenado solo con la clase "face" (los pesos COCO oficiales no detectan rostros)
    path = hf_hub_download("arnabdhar/YOLOv8-face-detection", "model.pt")
    m = YOLO(path)

    def run(bgr):
        r = m(bgr, verbose=False)[0]
        out = []
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            out.append({"box": tuple(map(int, b)), "score": float(c), "pts": []})
        return out

    return run


def build_retinaface():
    from retinaface import RetinaFace

    def run(bgr):
        resp = RetinaFace.detect_faces(bgr)
        out = []
        if isinstance(resp, dict):
            for f in resp.values():
                lm = f["landmarks"]
                pts = [tuple(map(int, lm[k])) for k in
                       ("right_eye", "left_eye", "nose", "mouth_right", "mouth_left")]
                out.append({"box": tuple(map(int, f["facial_area"])),
                            "score": float(f["score"]), "pts": pts})
        return out

    return run


def build_mediapipe():
    import mediapipe as mp

    # Versiones antiguas de MediaPipe: API "solutions"
    if hasattr(mp, "solutions"):
        det = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.5)

        def run(bgr):
            h, w = bgr.shape[:2]
            res = det.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            out = []
            for d in (res.detections or []):
                bb = d.location_data.relative_bounding_box
                x1, y1 = int(bb.xmin * w), int(bb.ymin * h)
                x2, y2 = x1 + int(bb.width * w), y1 + int(bb.height * h)
                pts = [(int(k.x * w), int(k.y * h)) for k in d.location_data.relative_keypoints]
                out.append({"box": (x1, y1, x2, y2), "score": float(d.score[0]), "pts": pts})
            return out

        return run

    # Versiones nuevas de MediaPipe: API "Tasks" (BlazeFace en un archivo .tflite)
    import urllib.request
    from pathlib import Path
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    url = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
           "blaze_face_short_range/float16/1/blaze_face_short_range.tflite")
    cache = Path.home() / ".cache" / "face_detectors" / "blaze_face_short_range.tflite"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, str(cache))
    # model_asset_buffer evita problemas con rutas con tildes en Windows
    opts = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=cache.read_bytes()),
        min_detection_confidence=0.5)
    det = vision.FaceDetector.create_from_options(opts)

    def run(bgr):
        h, w = bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        out = []
        for d in res.detections:
            bb = d.bounding_box
            x1, y1 = int(bb.origin_x), int(bb.origin_y)
            pts = [(int(k.x * w), int(k.y * h)) for k in (d.keypoints or [])]
            out.append({"box": (x1, y1, x1 + int(bb.width), y1 + int(bb.height)),
                        "score": float(d.categories[0].score), "pts": pts})
        return out

    return run


BUILDERS = {
    "MTCNN": build_mtcnn,
    "YOLO": build_yolo,
    "RetinaFace": build_retinaface,
    "MediaPipe": build_mediapipe,
}

# Características conceptuales para la tabla comparativa
INFO = {
    "MTCNN":      ("Cascada P-Net -> R-Net -> O-Net", "3 redes, 3 pasadas", "5 puntos", "Sí (+NMS en cada etapa)"),
    "YOLO":       ("Una sola CNN (grid/anchors)", "1 pasada", "No (salvo YOLO-pose)", "Sí (1 NMS final)"),
    "RetinaFace": ("Una CNN + FPN + cabezas múltiples", "1 pasada", "5 puntos (+3D opc.)", "Sí (1 NMS final)"),
    "MediaPipe":  ("BlazeFace (SSD ligero)", "1 pasada", "6 puntos", "Sí (1 NMS final)"),
}

COLORS = {"MTCNN": (0, 0, 255), "YOLO": (0, 200, 0), "RetinaFace": (255, 128, 0), "MediaPipe": (200, 0, 200)}


def draw(img, dets, name):
    out = img.copy()
    col = COLORS[name]
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, f"{d['score']:.2f}", (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        for p in d["pts"]:
            cv2.circle(out, p, 3, (0, 255, 255), -1)
    return out


def benchmark(fn, img, runs):
    fn(img)  # calentamiento (carga de pesos, caché de GPU, etc.)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        dets = fn(img)
        times.append((time.perf_counter() - t) * 1000)
    return dets, float(np.mean(times)), float(np.std(times))


import queue
import threading
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BG, CARD, CARD2, TXT, MUTED = "#0f1117", "#181b24", "#1f2330", "#e8eaf0", "#8b91a3"


def hexcol(bgr):
    return "#%02x%02x%02x" % (bgr[2], bgr[1], bgr[0])


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Detectores de rostros · MTCNN vs YOLO vs RetinaFace vs MediaPipe")
        self.geometry("1380x860")
        self.minsize(1100, 700)
        self.configure(fg_color=BG)

        self.img = None
        self.path = None
        self.q = queue.Queue()
        self.results, self.annotated, self.imgrefs = {}, {}, {}
        self.vars = {n: ctk.BooleanVar(value=True) for n in BUILDERS}

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._sidebar()
        self._main()

    # ------------------------------------------------------------ UI ---
    def _sidebar(self):
        sb = ctk.CTkFrame(self, width=290, corner_radius=0, fg_color=CARD)
        sb.grid(row=0, column=0, sticky="nsew")
        sb.grid_propagate(False)

        ctk.CTkLabel(sb, text="Face Detectors", font=("Segoe UI", 24, "bold"),
                     text_color=TXT).pack(anchor="w", padx=22, pady=(26, 0))
        ctk.CTkLabel(sb, text="Cascada vs. una pasada", font=("Segoe UI", 13),
                     text_color=MUTED).pack(anchor="w", padx=22, pady=(0, 18))

        ctk.CTkButton(sb, text="📂  Seleccionar imagen", height=44, corner_radius=10,
                      font=("Segoe UI", 14, "bold"), command=self.pick).pack(fill="x", padx=22)
        self.lbl_file = ctk.CTkLabel(sb, text="Ninguna imagen seleccionada", text_color=MUTED,
                                     font=("Segoe UI", 12), wraplength=240, justify="left")
        self.lbl_file.pack(anchor="w", padx=22, pady=(8, 8))

        self.preview = ctk.CTkLabel(sb, text="", fg_color=CARD2, corner_radius=10, height=150)
        self.preview.pack(fill="x", padx=22)

        ctk.CTkLabel(sb, text="DETECTORES", font=("Segoe UI", 11, "bold"),
                     text_color=MUTED).pack(anchor="w", padx=22, pady=(20, 4))
        for n in BUILDERS:
            ctk.CTkCheckBox(sb, text=n, variable=self.vars[n], font=("Segoe UI", 13),
                            fg_color=hexcol(COLORS[n]), hover_color=hexcol(COLORS[n]),
                            text_color=TXT).pack(anchor="w", padx=26, pady=4)

        ctk.CTkLabel(sb, text="REPETICIONES (promedio de tiempo)", font=("Segoe UI", 11, "bold"),
                     text_color=MUTED).pack(anchor="w", padx=22, pady=(18, 0))
        self.runs_lbl = ctk.CTkLabel(sb, text="10", text_color=TXT, font=("Segoe UI", 13, "bold"))
        self.runs_lbl.pack(anchor="w", padx=22)
        self.runs = ctk.CTkSlider(sb, from_=3, to=30, number_of_steps=27,
                                  command=lambda v: self.runs_lbl.configure(text=str(int(v))))
        self.runs.set(10)
        self.runs.pack(fill="x", padx=22, pady=(2, 16))

        self.btn_go = ctk.CTkButton(sb, text="▶  Comparar", height=46, corner_radius=10,
                                    font=("Segoe UI", 15, "bold"), fg_color="#22a06b",
                                    hover_color="#1b8458", command=self.run)
        self.btn_go.pack(fill="x", padx=22)
        self.btn_save = ctk.CTkButton(sb, text="💾  Guardar resultado", height=38, corner_radius=10,
                                      fg_color=CARD2, hover_color="#2a3042", state="disabled",
                                      command=self.save)
        self.btn_save.pack(fill="x", padx=22, pady=(10, 0))

        self.bar = ctk.CTkProgressBar(sb, height=8)
        self.bar.set(0)
        self.bar.pack(fill="x", padx=22, pady=(20, 4))
        self.status = ctk.CTkLabel(sb, text="Listo.", text_color=MUTED, font=("Segoe UI", 12),
                                   wraplength=240, justify="left")
        self.status.pack(anchor="w", padx=22)

    def _main(self):
        main = ctk.CTkScrollableFrame(self, fg_color=BG, corner_radius=0)
        main.grid(row=0, column=1, sticky="nsew", padx=(14, 14), pady=10)
        main.grid_columnconfigure((0, 1), weight=1, uniform="c")

        self.cards = {}
        for i, n in enumerate(BUILDERS):
            f = ctk.CTkFrame(main, fg_color=CARD, corner_radius=14)
            f.grid(row=i // 2, column=i % 2, sticky="nsew", padx=7, pady=7)
            head = ctk.CTkFrame(f, fg_color="transparent")
            head.pack(fill="x", padx=16, pady=(14, 4))
            ctk.CTkLabel(head, text="●", text_color=hexcol(COLORS[n]),
                         font=("Segoe UI", 18)).pack(side="left")
            ctk.CTkLabel(head, text=n, font=("Segoe UI", 17, "bold"),
                         text_color=TXT).pack(side="left", padx=6)
            tag = ctk.CTkLabel(head, text=INFO[n][1], font=("Segoe UI", 11, "bold"),
                               text_color=hexcol(COLORS[n]), fg_color=CARD2, corner_radius=8)
            tag.pack(side="right")
            im = ctk.CTkLabel(f, text="Sin resultados", text_color=MUTED, fg_color=CARD2,
                              corner_radius=10, height=280)
            im.pack(fill="x", padx=16, pady=6)
            st = ctk.CTkLabel(f, text="—", font=("Segoe UI", 14, "bold"), text_color=TXT)
            st.pack(anchor="w", padx=18, pady=(2, 14))
            self.cards[n] = (im, st)

        # Gráfico de latencia
        gf = ctk.CTkFrame(main, fg_color=CARD, corner_radius=14)
        gf.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=7, pady=7)
        ctk.CTkLabel(gf, text="Latencia por detector (ms · menor es mejor)",
                     font=("Segoe UI", 15, "bold"), text_color=TXT).pack(anchor="w", padx=18, pady=(14, 0))
        self.canvas = ctk.CTkCanvas(gf, height=190, bg=CARD, highlightthickness=0)
        self.canvas.pack(fill="x", padx=18, pady=10)

        # Tabla comparativa
        tf = ctk.CTkFrame(main, fg_color=CARD, corner_radius=14)
        tf.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=7, pady=7)
        ctk.CTkLabel(tf, text="Tabla comparativa", font=("Segoe UI", 15, "bold"),
                     text_color=TXT).grid(row=0, column=0, columnspan=7, sticky="w", padx=18, pady=(14, 6))
        self.table = tf
        self._table_rows({})

    def _table_rows(self, res):
        for w in self.table.grid_slaves():
            if int(w.grid_info()["row"]) > 0:
                w.destroy()
        cols = ["Detector", "Arquitectura", "Pasadas", "Landmarks", "Rostros", "Tiempo", "vs MTCNN"]
        for c, h in enumerate(cols):
            ctk.CTkLabel(self.table, text=h, font=("Segoe UI", 11, "bold"), text_color=MUTED
                         ).grid(row=1, column=c, sticky="w", padx=14, pady=4)
        base = res.get("MTCNN", (0, 0, 0))[1]
        for r, n in enumerate(BUILDERS, start=2):
            a, p, l, _ = INFO[n]
            k, m, _s = res.get(n, (None, None, None))
            sp = "—" if not (m and base) else ("referencia" if n == "MTCNN" else f"{base / m:.1f}×")
            vals = [n, a, p, l, "—" if k is None else k, "—" if m is None else f"{m:.0f} ms", sp]
            for c, v in enumerate(vals):
                ctk.CTkLabel(self.table, text=str(v), font=("Segoe UI", 12, "bold" if c == 0 else "normal"),
                             text_color=hexcol(COLORS[n]) if c == 0 else TXT, wraplength=230,
                             justify="left").grid(row=r, column=c, sticky="w", padx=14, pady=5)
        ctk.CTkLabel(self.table, text="").grid(row=7, column=0, pady=4)

    # ------------------------------------------------------ acciones ---
    def pick(self):
        p = filedialog.askopenfilename(title="Selecciona una imagen con rostros",
                                       filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not p:
            return
        img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)  # soporta tildes
        if img is None:
            messagebox.showerror("Error", "No se pudo leer la imagen.")
            return
        self.img, self.path = img, p
        self.lbl_file.configure(text=p.replace("\\", "/").split("/")[-1])
        self._show(self.preview, img, 250, 150)
        self.status.configure(text="Imagen cargada. Pulsa Comparar.")

    def _show(self, label, bgr, w, h):
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        pil.thumbnail((w, h))
        ci = ctk.CTkImage(pil, size=pil.size)
        self.imgrefs[label] = ci
        label.configure(image=ci, text="")

    def run(self):
        if self.img is None:
            messagebox.showinfo("Falta imagen", "Primero selecciona una imagen.")
            return
        names = [n for n in BUILDERS if self.vars[n].get()]
        if not names:
            return
        self.btn_go.configure(state="disabled", text="Procesando…")
        self.btn_save.configure(state="disabled")
        self.bar.set(0)
        self.results.clear()
        self.annotated.clear()
        for n in BUILDERS:
            self.cards[n][1].configure(text="—")
        threading.Thread(target=self._work, args=(names, int(self.runs.get())), daemon=True).start()
        self.after(100, self._poll)

    def _work(self, names, runs):
        for i, n in enumerate(names):
            self.q.put(("status", f"Cargando y ejecutando {n}…", i / len(names)))
            try:
                fn = BUILDERS[n]()
                dets, m, s = benchmark(fn, self.img, runs)
                self.q.put(("ok", n, dets, m, s))
            except Exception as e:
                self.q.put(("err", n, f"{type(e).__name__}: {e}"))
        self.q.put(("done",))

    def _poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "status":
                    self.status.configure(text=msg[1])
                    self.bar.set(msg[2])
                elif msg[0] == "ok":
                    _, n, dets, m, s = msg
                    out = draw(self.img, dets, n)
                    self.annotated[n] = out
                    self.results[n] = (len(dets), m, s)
                    im, st = self.cards[n]
                    self._show(im, out, 560, 280)
                    st.configure(text=f"{len(dets)} rostro(s)   ·   {m:.0f} ms ± {s:.0f}")
                    self._chart()
                elif msg[0] == "err":
                    im, st = self.cards[msg[1]]
                    im.configure(image=None, text="No disponible")
                    st.configure(text=msg[2][:70])
                elif msg[0] == "done":
                    self.bar.set(1)
                    self.status.configure(text="Comparación terminada ✔")
                    self.btn_go.configure(state="normal", text="▶  Comparar")
                    self.btn_save.configure(state="normal" if self.results else "disabled")
                    self._table_rows(self.results)
                    return
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _chart(self):
        c = self.canvas
        c.delete("all")
        w = max(c.winfo_width(), 600)
        mx = max(m for _, m, _ in self.results.values()) or 1
        for i, (n, (_, m, _s)) in enumerate(self.results.items()):
            y = 12 + i * 42
            c.create_text(8, y + 14, text=n, anchor="w", fill=TXT, font=("Segoe UI", 11, "bold"))
            bw = (w - 260) * m / mx
            c.create_rectangle(120, y, 120 + bw, y + 28, fill=hexcol(COLORS[n]), outline="")
            c.create_text(130 + bw, y + 14, text=f"{m:.0f} ms", anchor="w", fill=TXT, font=("Segoe UI", 11))

    def save(self):
        p = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")],
                                         initialfile="comparacion_detectores.png")
        if not p:
            return
        tiles = []
        for n, im in self.annotated.items():
            t = cv2.resize(im, (640, int(640 * im.shape[0] / im.shape[1])))
            t = cv2.copyMakeBorder(t, 40, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
            cv2.putText(t, f"{n}: {self.results[n][0]} rostros, {self.results[n][1]:.0f} ms",
                        (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            tiles.append(t)
        h = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
        rows = [np.hstack(tiles[i:i + 2] + ([np.zeros_like(tiles[0])] if len(tiles[i:i + 2]) == 1 else []))
                for i in range(0, len(tiles), 2)]
        Image.fromarray(cv2.cvtColor(np.vstack(rows), cv2.COLOR_BGR2RGB)).save(p)
        self.status.configure(text="Resultado guardado ✔")


if __name__ == "__main__":
    App().mainloop()