"""
Pregunta 5 - Interfaz con ventana y pestañas para el prototipo de acceso facial.

Reutiliza la lógica de p5_acceso_antispoofing.py (deben estar en la MISMA carpeta).

Uso:
    python p5_acceso_gui.py            (cámara 0 por defecto)
    python p5_acceso_gui.py --camara 1

Atajos:
    F11 : alternar pantalla completa real / ventana maximizada
    Esc : salir de pantalla completa real

Linux: si falta tkinter -> sudo apt install python3-tk
"""
import argparse
import contextlib
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageDraw, ImageFont, ImageTk

import p5_acceso_antispoofing as core

# Paleta de colores (tema oscuro moderno)
BG_APP = "#090f1a"
BG_CARD = "#111a2b"
BG_INNER = "#0b1322"
BORDER = "#1e293b"
TXT_PRI = "#f1f5f9"
TXT_SEC = "#94a3b8"

VERDE = "#16a34a"
ROJO = "#dc2626"
GRIS = "#334155"
AZUL = "#0284c7"
TEAL = "#0f766e"
AMBAR = "#d97706"


class CamaraHilo:
    """Lee la cámara en un hilo y ofrece read() como cv2.VideoCapture,
    para que la ventana y el desafío compartan la cámara sin chocar."""

    def __init__(self, idx):
        self.cap = cv2.VideoCapture(idx)
        self.abierta = self.cap.isOpened()
        self._frame, self._n, self._run = None, 0, self.abierta
        self._lock = threading.Lock()
        if self.abierta:
            threading.Thread(target=self._bucle, daemon=True).start()

    def _bucle(self):
        while self._run:
            ok, fr = self.cap.read()
            if ok:
                with self._lock:
                    self._frame, self._n = fr, self._n + 1
            else:
                time.sleep(0.01)

    def ultimo(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def read(self):
        n0, t0 = self._n, time.time()
        while self._n == n0 and time.time() - t0 < 2:
            time.sleep(0.005)
        fr = self.ultimo()
        return fr is not None, fr

    def isOpened(self):
        return self.abierta

    def release(self):
        self._run = False
        time.sleep(0.1)
        self.cap.release()


class ColaSalida:
    """Redirige print() hacia la cola de la ventana."""

    def __init__(self, cola):
        self.cola = cola

    def write(self, s):
        if s.strip():
            self.cola.put(("log", s.rstrip()))

    def flush(self):
        pass


def _ajustar_pil(frame_bgr, max_w, max_h):
    """Convierte un frame BGR a PIL.Image ajustado dentro de (max_w, max_h)."""
    h, w = frame_bgr.shape[:2]
    escala = min(max(max_w, 60) / max(w, 1), max(max_h, 60) / max(h, 1))
    nw, nh = max(1, int(w * escala)), max(1, int(h * escala))
    rgb = cv2.cvtColor(cv2.resize(frame_bgr, (nw, nh)), cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _fmt_seg(seg):
    seg = max(0, int(seg))
    return f"{seg // 60:02d}:{seg % 60:02d}"


def _tarjeta(parent, titulo=None, **pack_kw):
    """Crea un contenedor estilo tarjeta con borde sutil."""
    card = tk.Frame(
        parent, bg=BG_CARD, highlightbackground=BORDER,
        highlightthickness=1, padx=14, pady=12,
    )
    if pack_kw:
        card.pack(**pack_kw)
    if titulo:
        tk.Label(
            card, text=titulo, fg=TXT_PRI, bg=BG_CARD,
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", pady=(0, 8))
    return card


def _boton_accion(parent, texto, comando, bg, fg="white"):
    return tk.Button(
        parent, text=texto, command=comando, bg=bg, fg=fg,
        activebackground=bg, activeforeground=fg,
        disabledforeground="#64748b", relief="flat", bd=0,
        cursor="hand2", font=("Segoe UI", 10, "bold"), pady=9,
    )


class App(tk.Tk):
    def __init__(self, idx_camara):
        super().__init__()
        self.title("Control de Acceso Facial — DeepFace + Anti-Spoofing")
        self.configure(bg=BG_APP)
        self.minsize(1060, 680)
        self._es_fullscreen = False

        self.cola = queue.Queue()
        self.ocupado = False
        self._foto = None
        self._visor_foto = None
        self._visor_cap = None
        self._visor_after = None
        self._visor_jugando = False
        self._visor_fps = 25.0
        self._visor_total = 0
        self._visor_ruta = ""
        self._visor_frame_actual = None
        self._filas_por_iid = {}
        self._prog_vivo = None
        self._pb_indet = False
        self._fuentes = {}
        self._cam_dim = (720, 480)
        self._visor_dim = (460, 290)

        self.cam = CamaraHilo(idx_camara)
        self._configurar_estilos()
        self._construir()
        self._maximizar()

        self.bind("<F11>", lambda _e: self._toggle_fullscreen())
        self.bind("<Escape>", lambda _e: self._salir_fullscreen())
        self.protocol("WM_DELETE_WINDOW", self._cerrar)

        self._actualizar_plantillas()
        self._refrescar_resultados()
        self._refrescar_video()
        self._leer_cola()
        if not self.cam.isOpened():
            self._estado("No se pudo abrir la cámara (puede evaluar carpetas en 'Evaluar carpeta')", ROJO)

    def _maximizar(self):
        try:
            if sys.platform.startswith("win"):
                self.state("zoomed")
            else:
                self.attributes("-zoomed", True)
        except tk.TclError:
            w, h = self.winfo_screenwidth(), self.winfo_screenheight()
            self.geometry(f"{w}x{h}+0+0")

    def _toggle_fullscreen(self):
        self._es_fullscreen = not self._es_fullscreen
        self.attributes("-fullscreen", self._es_fullscreen)
        if not self._es_fullscreen:
            self._maximizar()
        self.btn_fs.configure(
            text="❐ Ventana (Esc)" if self._es_fullscreen else "⛶ Pantalla completa (F11)"
        )

    def _salir_fullscreen(self):
        if self._es_fullscreen:
            self._toggle_fullscreen()

    def _configurar_estilos(self):
        st = ttk.Style(self)
        if "clam" in st.theme_names():
            st.theme_use("clam")

        st.configure("TNotebook", background=BG_APP, borderwidth=0, tabmargins=(0, 0, 0, 0))
        st.configure(
            "TNotebook.Tab", background=BG_CARD, foreground=TXT_SEC,
            padding=(18, 9), font=("Segoe UI", 10, "bold"), borderwidth=0,
        )
        st.map(
            "TNotebook.Tab",
            background=[("selected", AZUL), ("active", "#1e293b")],
            foreground=[("selected", "white"), ("active", TXT_PRI)],
        )

        st.configure(
            "Treeview", background=BG_INNER, fieldbackground=BG_INNER,
            foreground=TXT_PRI, rowheight=26, font=("Segoe UI", 10), borderwidth=0,
        )
        st.configure(
            "Treeview.Heading", background="#162238", foreground=TXT_PRI,
            font=("Segoe UI", 10, "bold"), relief="flat", padding=(6, 5),
        )
        st.map(
            "Treeview",
            background=[("selected", "#1d4ed8")],
            foreground=[("selected", "white")],
        )

        st.configure("TCombobox", fieldbackground=BG_INNER, background=BG_CARD, foreground=TXT_PRI)
        st.configure("TSpinbox", fieldbackground=BG_INNER, background=BG_CARD, foreground=TXT_PRI)

        st.configure(
            "Tiempo.Horizontal.TProgressbar", troughcolor="#1e293b",
            background="#0ea5e9", bordercolor="#1e293b", thickness=14,
        )
        st.configure(
            "Espera.Horizontal.TProgressbar", troughcolor="#1e293b",
            background="#f59e0b", bordercolor="#1e293b", thickness=14,
        )
        st.configure(
            "Parpadeo.Horizontal.TProgressbar", troughcolor="#1e293b",
            background="#22c55e", bordercolor="#1e293b", thickness=14,
        )

    # ---------------------------------------------------------------- interfaz
    def _construir(self):
        # Barra de título superior dentro de la app
        hdr = tk.Frame(self, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        hdr.pack(fill="x", padx=12, pady=(10, 4))

        izq_h = tk.Frame(hdr, bg=BG_CARD)
        izq_h.pack(side="left", padx=14, pady=8)
        tk.Label(
            izq_h, text="CONTROL DE ACCESO FACIAL", fg=TXT_PRI, bg=BG_CARD,
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        tk.Label(
            izq_h,
            text=f"Modelo {core.MODELO} · Detector {core.DETECTOR} · Anti-Spoofing + Prueba de vida (MediaPipe)",
            fg=TXT_SEC, bg=BG_CARD, font=("Segoe UI", 9),
        ).pack(anchor="w")

        der_h = tk.Frame(hdr, bg=BG_CARD)
        der_h.pack(side="right", padx=14, pady=8)
        cam_ok = self.cam.isOpened()
        tk.Label(
            der_h,
            text="● Cámara conectada" if cam_ok else "● Sin cámara",
            fg="#4ade80" if cam_ok else "#f87171",
            bg=BG_INNER, padx=10, pady=5, font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 8))

        self.btn_fs = tk.Button(
            der_h, text="⛶ Pantalla completa (F11)", command=self._toggle_fullscreen,
            bg="#1e293b", fg=TXT_PRI, relief="flat", cursor="hand2",
            font=("Segoe UI", 9, "bold"), padx=10, pady=5,
        )
        self.btn_fs.pack(side="left", padx=(0, 6))

        tk.Button(
            der_h, text="✕ Salir", command=self._cerrar,
            bg="#7f1d1d", fg="white", relief="flat", cursor="hand2",
            font=("Segoe UI", 9, "bold"), padx=10, pady=5,
        ).pack(side="left")

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=12, pady=(4, 12))

        self.tab_vivo = tk.Frame(self.nb, bg=BG_APP)
        self.tab_res = tk.Frame(self.nb, bg=BG_APP)
        self.nb.add(self.tab_vivo, text="  1. Acceso y pruebas en vivo  ")
        self.nb.add(self.tab_res, text="  2. Resultados y evidencias  ")
        self.nb.bind("<<NotebookTabChanged>>", self._al_cambiar_tab)

        self._construir_tab_vivo()
        self._construir_tab_resultados()

    def _construir_tab_vivo(self):
        self.tab_vivo.columnconfigure(0, weight=3, uniform="vivo")
        self.tab_vivo.columnconfigure(1, weight=2, uniform="vivo")
        self.tab_vivo.rowconfigure(0, weight=1)

        # ---- Columna izquierda: cámara + barras de progreso + veredicto
        izq = tk.Frame(self.tab_vivo, bg=BG_APP)
        izq.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=8)
        izq.rowconfigure(0, weight=1)
        izq.columnconfigure(0, weight=1)

        card_cam = tk.Frame(
            izq, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, padx=12, pady=12,
        )
        card_cam.grid(row=0, column=0, sticky="nsew")
        card_cam.rowconfigure(0, weight=1)
        card_cam.columnconfigure(0, weight=1)

        self.video_wrap = tk.Frame(card_cam, bg="black")
        self.video_wrap.grid(row=0, column=0, sticky="nsew")
        self.video_wrap.pack_propagate(False)
        self.video_wrap.bind("<Configure>", self._on_resize_cam)
        self.video = tk.Label(self.video_wrap, bg="black", fg=TXT_SEC,
                              text="Iniciando cámara...", font=("Segoe UI", 12))
        self.video.pack(expand=True, fill="both")

        # Tarjeta de progreso visual
        frm_prog = tk.Frame(card_cam, bg=BG_INNER, highlightbackground=BORDER,
                            highlightthickness=1, padx=12, pady=10)
        frm_prog.grid(row=1, column=0, sticky="ew", pady=(10, 0))

        self.lbl_paso = tk.Label(
            frm_prog, text="Listo para iniciar verificación o registro",
            font=("Segoe UI", 11, "bold"), fg=TXT_PRI, bg=BG_INNER, anchor="w",
        )
        self.lbl_paso.pack(fill="x")

        self.pb_tiempo = ttk.Progressbar(
            frm_prog, mode="determinate", maximum=100,
            style="Tiempo.Horizontal.TProgressbar",
        )
        self.pb_tiempo.pack(fill="x", pady=(6, 4))

        fila_p = tk.Frame(frm_prog, bg=BG_INNER)
        fila_p.pack(fill="x", pady=(2, 4))
        self.lbl_tiempo_prog = tk.Label(
            fila_p, text="Tiempo restante: —", font=("Consolas", 9), fg=TXT_SEC, bg=BG_INNER,
        )
        self.lbl_tiempo_prog.pack(side="left")
        self.lbl_parpadeos = tk.Label(
            fila_p, text="Parpadeos: —", font=("Segoe UI", 10, "bold"), fg=TXT_SEC, bg=BG_INNER,
        )
        self.lbl_parpadeos.pack(side="right")

        self.pb_parpadeos = ttk.Progressbar(
            frm_prog, mode="determinate", maximum=100,
            style="Parpadeo.Horizontal.TProgressbar",
        )
        self.pb_parpadeos.pack(fill="x")

        # Banner de veredicto
        self.estado = tk.Label(
            card_cam, text="Listo", font=("Segoe UI", 13, "bold"),
            fg="white", bg=GRIS, pady=12, padx=12, wraplength=680,
        )
        self.estado.grid(row=2, column=0, sticky="ew", pady=(10, 0))

        # ---- Columna derecha: controles + log
        der = tk.Frame(self.tab_vivo, bg=BG_APP)
        der.grid(row=0, column=1, sticky="nsew", padx=(8, 0), pady=8)

        c_modo = _tarjeta(der, "Modo e identidad", fill="x", pady=(0, 8))
        self.var_modo = tk.StringVar(value="1:N")
        for val, txt in [
            ("1:N", "1:N — Identificar entre todos los rostros registrados"),
            ("1:1", "1:1 — Verificar únicamente contra el ID elegido"),
        ]:
            tk.Radiobutton(
                c_modo, text=txt, variable=self.var_modo, value=val,
                bg=BG_CARD, fg=TXT_PRI, selectcolor=BG_INNER,
                activebackground=BG_CARD, activeforeground="white",
                font=("Segoe UI", 10), command=self._al_cambiar_modo,
            ).pack(anchor="w", pady=1)

        tk.Label(
            c_modo, text="ID de usuario (para registrar nueva plantilla o modo 1:1)",
            fg=TXT_SEC, bg=BG_CARD, font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(8, 2))
        self.var_id = tk.StringVar(value="ana")
        self.combo_id = ttk.Combobox(c_modo, textvariable=self.var_id, font=("Segoe UI", 10))
        self.combo_id.pack(fill="x", pady=(0, 4))
        self.lbl_plantillas = tk.Label(
            c_modo, text="", fg="#38bdf8", bg=BG_CARD,
            font=("Segoe UI", 9, "bold"), wraplength=420, justify="left",
        )
        self.lbl_plantillas.pack(anchor="w")

        c_acc = _tarjeta(der, "Pruebas y acciones", fill="x", pady=(0, 8))
        frm_opts = tk.Frame(c_acc, bg=BG_CARD)
        frm_opts.pack(fill="x", pady=(0, 8))
        frm_opts.columnconfigure(1, weight=1)

        tk.Label(frm_opts, text="Escenario en vivo:", fg=TXT_SEC, bg=BG_CARD,
                 font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w")
        self.var_escenario = tk.StringVar(value=core.ESCENARIOS[0])
        ttk.Combobox(
            frm_opts, textvariable=self.var_escenario,
            values=core.ESCENARIOS, state="readonly", width=21,
        ).grid(row=0, column=1, padx=(6, 12), sticky="ew")

        tk.Label(frm_opts, text="Reps/video:", fg=TXT_SEC, bg=BG_CARD,
                 font=("Segoe UI", 9)).grid(row=0, column=2, sticky="w")
        self.var_reps = tk.IntVar(value=3)
        ttk.Spinbox(frm_opts, from_=1, to=10, textvariable=self.var_reps, width=4).grid(
            row=0, column=3, padx=(6, 0), sticky="e"
        )

        frm_bloq = tk.Frame(c_acc, bg=BG_CARD)
        frm_bloq.pack(fill="x", pady=(0, 8))
        self.var_bloqueo = tk.BooleanVar(value=True)
        tk.Checkbutton(
            frm_bloq, text=f"Bloquear tras {core.MAX_INTENTOS} fallos ({core.BLOQUEO_SEG} s)",
            variable=self.var_bloqueo, bg=BG_CARD, fg=TXT_PRI, selectcolor=BG_INNER,
            activebackground=BG_CARD, activeforeground="white",
            font=("Segoe UI", 9), command=self._al_cambiar_bloqueo,
        ).pack(side="left")
        tk.Button(
            frm_bloq, text="🔓 Desbloquear", command=self._desbloquear_todo,
            bg="#1e293b", fg=TXT_PRI, relief="flat", cursor="hand2",
            font=("Segoe UI", 8, "bold"), padx=8, pady=3,
        ).pack(side="right")

        self.botones = [
            _boton_accion(c_acc, "1. Registrar plantilla (foto actual)", self.registrar, "#1e3a5f"),
            _boton_accion(c_acc, "2. Iniciar verificación / identificación", self.verificar, AZUL),
            _boton_accion(c_acc, "3. Evaluar carpeta (pruebas/)", self.evaluar, TEAL),
        ]
        for b in self.botones:
            b.pack(fill="x", pady=3)

        c_log = _tarjeta(der, "Registro de actividad", fill="both", expand=True)
        cont = tk.Frame(c_log, bg=BG_INNER)
        cont.pack(fill="both", expand=True)
        self.log = tk.Text(
            cont, bg=BG_INNER, fg=TXT_PRI, insertbackground=TXT_PRI,
            font=("Consolas", 9), wrap="word", relief="flat", padx=8, pady=6,
        )
        sb = ttk.Scrollbar(cont, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def _construir_tab_resultados(self):
        self.tab_res.columnconfigure(0, weight=7, uniform="res")
        self.tab_res.columnconfigure(1, weight=4, uniform="res")
        self.tab_res.rowconfigure(1, weight=1)

        # ---- Barra superior única de herramientas
        bar = _tarjeta(self.tab_res)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=0, pady=(8, 8))
        tk.Label(
            bar,
            text="Resultados consolidados por grupo y por prueba (clic en una fila para ver evidencia y diagnóstico)",
            fg=TXT_PRI, bg=BG_CARD, font=("Segoe UI", 11, "bold"),
        ).pack(side="left")

        _boton_accion(bar, "Abrir carpeta", self._abrir_resultados, "#1e293b").pack(
            side="right", padx=(6, 0)
        )
        _boton_accion(bar, "🗑 Limpiar historial", self._limpiar_historial, "#991b1b").pack(
            side="right", padx=(6, 0)
        )
        _boton_accion(bar, "↻ Actualizar", self._refrescar_resultados, AZUL).pack(side="right")

        # ---- Izquierda: UNA sola tabla unificada (grupos + pruebas)
        izq = _tarjeta(self.tab_res, "Tabla de resultados (resumen por grupo y detalle individual)")
        izq.grid(row=1, column=0, sticky="nsew", padx=(0, 8), pady=(0, 4))

        frm_tbl = tk.Frame(izq, bg=BG_INNER)
        frm_tbl.pack(fill="both", expand=True)
        cols = ("tipo", "acceso", "real", "verif", "quien", "esperado", "cumple", "diagnostico")
        self.tree_res = ttk.Treeview(frm_tbl, columns=cols, show="tree headings")
        self.tree_res.heading("#0", text="Grupo / Archivo")
        self.tree_res.column("#0", width=210, minwidth=160, anchor="w")

        anchos = {
            "tipo": 65, "acceso": 85, "real": 65, "verif": 65,
            "quien": 75, "esperado": 70, "cumple": 60, "diagnostico": 270,
        }
        titulos = {
            "tipo": "Tipo", "acceso": "Acceso", "real": "% Real", "verif": "% Ident.",
            "quien": "Quién", "esperado": "Esperado", "cumple": "Cumple",
            "diagnostico": "Diagnóstico / Motivo",
        }
        for c in cols:
            self.tree_res.heading(c, text=titulos[c])
            self.tree_res.column(
                c, width=anchos[c], minwidth=50,
                anchor="w" if c in ("quien", "diagnostico") else "center",
            )
        self._configurar_tags_tree(self.tree_res)
        sb_y = ttk.Scrollbar(frm_tbl, orient="vertical", command=self.tree_res.yview)
        sb_x = ttk.Scrollbar(frm_tbl, orient="horizontal", command=self.tree_res.xview)
        self.tree_res.configure(yscrollcommand=sb_y.set, xscrollcommand=sb_x.set)
        self.tree_res.grid(row=0, column=0, sticky="nsew")
        sb_y.grid(row=0, column=1, sticky="ns")
        sb_x.grid(row=1, column=0, sticky="ew")
        frm_tbl.rowconfigure(0, weight=1)
        frm_tbl.columnconfigure(0, weight=1)
        self.tree_res.bind("<<TreeviewSelect>>", self._al_seleccionar_prueba)

        # ---- Derecha: visor multimedia y diagnóstico completo
        der = _tarjeta(self.tab_res, "Evidencia y explicación de la prueba")
        der.grid(row=1, column=1, sticky="nsew", padx=(8, 0), pady=(0, 4))

        self.visor_box = tk.Frame(der, bg="black")
        self.visor_box.pack(fill="both", expand=True)
        self.visor_box.pack_propagate(False)
        self.visor_box.bind("<Configure>", self._on_resize_visor)
        self.lbl_visor = tk.Label(
            self.visor_box, text="Seleccione una prueba", fg=TXT_SEC, bg="black",
            font=("Segoe UI", 11),
        )
        self.lbl_visor.pack(expand=True, fill="both")

        ctrl = tk.Frame(der, bg=BG_CARD)
        ctrl.pack(fill="x", pady=(8, 6))
        self.btn_play = ttk.Button(ctrl, text="▶ Reproducir", command=self._visor_toggle_play, state="disabled")
        self.btn_play.pack(side="left")
        self.btn_restart = ttk.Button(ctrl, text="↺ Reiniciar", command=self._visor_reiniciar, state="disabled")
        self.btn_restart.pack(side="left", padx=(6, 0))
        self.lbl_tiempo = tk.Label(ctrl, text="", fg=TXT_PRI, bg=BG_CARD, font=("Consolas", 9))
        self.lbl_tiempo.pack(side="left", padx=12)
        self.btn_abrir_media = ttk.Button(ctrl, text="Abrir archivo", command=self._abrir_media_actual, state="disabled")
        self.btn_abrir_media.pack(side="right")

        tk.Label(der, text="Interpretación y métricas", fg=TXT_SEC, bg=BG_CARD,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(2, 3))
        self.txt_detalle = tk.Text(
            der, height=10, bg=BG_INNER, fg=TXT_PRI, font=("Consolas", 9),
            wrap="word", state="disabled", relief="flat", padx=8, pady=6,
        )
        self.txt_detalle.pack(fill="x")

    def _configurar_tags_tree(self, tree):
        tree.tag_configure("cumple_si", foreground="#4ade80")
        tree.tag_configure("cumple_no", foreground="#f87171")
        tree.tag_configure("neutro", foreground=TXT_PRI)
        tree.tag_configure("grupo_si", background="#0f2922", foreground="#4ade80", font=("Segoe UI", 10, "bold"))
        tree.tag_configure("grupo_no", background="#2b141c", foreground="#fca5a5", font=("Segoe UI", 10, "bold"))
        tree.tag_configure("grupo_neutro", background="#172338", foreground=TXT_PRI, font=("Segoe UI", 10, "bold"))

    def _on_resize_cam(self, event):
        if event.width > 120 and event.height > 120:
            self._cam_dim = (event.width, event.height)
            self.estado.configure(wraplength=max(320, event.width - 24))

    def _on_resize_visor(self, event):
        if event.width > 120 and event.height > 120:
            self._visor_dim = (event.width, event.height)
            if self._visor_frame_actual is not None and not self._visor_jugando:
                self._visor_mostrar_frame(self._visor_frame_actual)

    # ------------------------------------------------------------ estado y UI
    def _estado(self, texto, color=GRIS):
        self.estado.configure(text=texto, bg=color)

    def _escribir(self, texto):
        self.log.insert("end", texto + "\n")
        self.log.see("end")

    def _bloquear(self, si):
        self.ocupado = si
        estado = "disabled" if si else "normal"
        for b in self.botones:
            b.configure(state=estado)

    def _al_cambiar_modo(self):
        modo = self.var_modo.get()
        if modo == "1:N":
            self._escribir("Modo 1:N activo: comparará contra todas las plantillas registradas.")
        else:
            self._escribir(f"Modo 1:1 activo: verificará contra '{self.var_id.get().strip()}'.")

    def _al_cambiar_bloqueo(self):
        if self.var_bloqueo.get():
            self._escribir(f"Bloqueo por intentos activado (máx. {core.MAX_INTENTOS} fallos).")
        else:
            self._escribir("Bloqueo por intentos desactivado (modo pruebas libres).")

    def _desbloquear_todo(self):
        core.limpiar_bloqueos()
        self._escribir("Bloqueos e intentos fallidos reiniciados.")
        self._estado("Bloqueo reiniciado: puede verificar nuevamente", GRIS)

    def _actualizar_plantillas(self):
        ids = core.plantillas_registradas()
        self.combo_id["values"] = ids
        if ids:
            self.lbl_plantillas.configure(
                text=f"Plantillas registradas ({len(ids)}): {', '.join(ids)}"
            )
            if not self.var_id.get().strip():
                self.var_id.set(ids[0])
        else:
            self.lbl_plantillas.configure(text="No hay plantillas registradas aún.")

    def _al_cambiar_tab(self, _evento):
        if self.nb.index("current") == 1:
            self._refrescar_resultados()
        else:
            self._visor_pausar()

    # ------------------------------------------------------------ bucles de UI
    def _fuente(self, size):
        if size not in self._fuentes:
            for nombre in ("seguisb.ttf", "segoeui.ttf", "arialbd.ttf", "arial.ttf", "DejaVuSans.ttf"):
                try:
                    self._fuentes[size] = ImageFont.truetype(nombre, size)
                    break
                except OSError:
                    continue
            else:
                self._fuentes[size] = ImageFont.load_default()
        return self._fuentes[size]

    def _dibujar_overlay_camara(self, img):
        d = self._prog_vivo
        if not d:
            return
        fase = d.get("fase")
        if fase not in ("antispoof", "espera", "parpadeo", "identidad"):
            return
        w, h = img.size
        draw = ImageDraw.Draw(img)
        f_tit = self._fuente(max(15, min(20, w // 36)))
        f_sub = self._fuente(max(12, min(16, w // 44)))

        if fase == "antispoof":
            draw.rectangle([(0, 0), (w, 44)], fill=(15, 118, 110))
            draw.text((14, 11), "Paso 1/3: Analizando rostro (anti-spoofing)...",
                      fill=(255, 255, 255), font=f_tit)
        elif fase == "identidad":
            draw.rectangle([(0, 0), (w, 44)], fill=(15, 118, 110))
            draw.text((14, 11), "Paso 3/3: Confirmando identidad...",
                      fill=(255, 255, 255), font=f_tit)
        elif fase == "espera":
            esp = d.get("espera", 1.0)
            rest = max(0.0, esp - d.get("transcurrido", 0.0))
            pct = min(1.0, d.get("transcurrido", 0.0) / max(esp, 0.01))
            draw.rectangle([(0, 0), (w, 46)], fill=(217, 119, 6))
            draw.text((14, 11), f"PREPÁRESE... empieza en {rest:.1f} s (aún no parpadee)",
                      fill=(255, 255, 255), font=f_tit)
            draw.rectangle([(0, h - 12), (w, h)], fill=(30, 41, 59))
            draw.rectangle([(0, h - 12), (int(w * pct), h)], fill=(245, 158, 11))
        elif fase == "parpadeo":
            pedir = max(1, d.get("pedir", 1))
            det = d.get("detectados", 0)
            esp = d.get("espera", 1.0)
            tot = max(0.1, d.get("total", 5.0) - esp)
            trans_act = max(0.0, d.get("transcurrido", 0.0) - esp)
            rest = max(0.0, tot - trans_act)
            pct_rest = max(0.0, min(1.0, rest / tot))
            rostro = d.get("rostro", True)

            if not rostro:
                banner = (220, 38, 38)
                txt = "¡NO SE DETECTA ROSTRO! Mire a la cámara"
            elif det == pedir:
                banner = (22, 163, 74)
                txt = f"¡LISTO! ({det}/{pedir}) No parpadee más ({rest:.1f} s)"
            else:
                banner = (2, 132, 199)
                txt = f"¡PARPADEE AHORA!  {det} / {pedir}   ({rest:.1f} s)"
            draw.rectangle([(0, 0), (w, 48)], fill=banner)
            draw.text((14, 12), txt, fill=(255, 255, 255), font=f_tit)

            for i in range(pedir):
                cx = w - 24 - (pedir - 1 - i) * 28
                cy = 24
                caja = [(cx - 10, cy - 10), (cx + 10, cy + 10)]
                if i < det:
                    draw.ellipse(caja, fill=(34, 197, 94), outline=(255, 255, 255), width=2)
                else:
                    draw.ellipse(caja, fill=(15, 23, 42), outline=(255, 255, 255), width=2)

            if d.get("cerrado"):
                draw.rectangle([(14, 56), (154, 84)], fill=(22, 163, 74))
                draw.text((22, 61), "OJO CERRADO", fill=(255, 255, 255), font=f_sub)

            color_bar = (34, 197, 94) if det == pedir else ((239, 68, 68) if rest < 1.5 else (14, 165, 233))
            draw.rectangle([(0, h - 12), (w, h)], fill=(30, 41, 59))
            draw.rectangle([(0, h - 12), (int(w * pct_rest), h)], fill=color_bar)

    def _set_pb_indet(self, activo):
        if activo and not self._pb_indet:
            self.pb_tiempo.configure(mode="indeterminate", style="Tiempo.Horizontal.TProgressbar")
            self.pb_tiempo.start(14)
            self._pb_indet = True
        elif not activo and self._pb_indet:
            self.pb_tiempo.stop()
            self.pb_tiempo.configure(mode="determinate")
            self._pb_indet = False

    def _actualizar_progreso(self, d):
        self._prog_vivo = d
        if not d:
            self._set_pb_indet(False)
            self.pb_tiempo.configure(value=0, style="Tiempo.Horizontal.TProgressbar")
            self.pb_parpadeos.configure(value=0)
            self.lbl_paso.configure(text="Listo para iniciar verificación o registro", fg=TXT_PRI)
            self.lbl_tiempo_prog.configure(text="Tiempo restante: —")
            self.lbl_parpadeos.configure(text="Parpadeos: —", fg=TXT_SEC)
            return

        fase = d.get("fase")
        if fase == "antispoof":
            self.lbl_paso.configure(text="Paso 1/3: Analizando rostro (anti-spoofing)...", fg="#38bdf8")
            self.lbl_tiempo_prog.configure(text="Procesando cuadro...")
            self.lbl_parpadeos.configure(text="Parpadeos: pendiente", fg=TXT_SEC)
            self.pb_parpadeos.configure(value=0)
            self._set_pb_indet(True)
        elif fase == "identidad":
            self.lbl_paso.configure(text="Paso 3/3: Confirmando identidad...", fg="#38bdf8")
            self.lbl_tiempo_prog.configure(text="Comparando plantilla...")
            self._set_pb_indet(True)
        elif fase == "espera":
            self._set_pb_indet(False)
            esp = d.get("espera", 1.0)
            rest = max(0.0, esp - d.get("transcurrido", 0.0))
            pct = min(100.0, 100.0 * d.get("transcurrido", 0.0) / max(esp, 0.01))
            pedir = d.get("pedir", 1)
            self.pb_tiempo.configure(style="Espera.Horizontal.TProgressbar", value=pct)
            self.pb_parpadeos.configure(value=0)
            self.lbl_paso.configure(
                text=f"Paso 2/3 (ESPERE): Prepárese para parpadear {pedir} vez/veces...",
                fg="#fbbf24",
            )
            self.lbl_tiempo_prog.configure(text=f"Empieza en {rest:.1f} s")
            self.lbl_parpadeos.configure(text=f"Meta: {pedir} parpadeo(s)", fg="#fbbf24")
        elif fase == "parpadeo":
            self._set_pb_indet(False)
            pedir = max(1, d.get("pedir", 1))
            det = d.get("detectados", 0)
            esp = d.get("espera", 1.0)
            tot = max(0.1, d.get("total", 5.0) - esp)
            trans_act = max(0.0, d.get("transcurrido", 0.0) - esp)
            rest = max(0.0, tot - trans_act)
            pct_rest = max(0.0, min(100.0, 100.0 * rest / tot))
            pct_parp = min(100.0, 100.0 * det / pedir)
            bolitas = " ".join("●" if i < det else "○" for i in range(pedir))

            self.pb_tiempo.configure(style="Tiempo.Horizontal.TProgressbar", value=pct_rest)
            self.pb_parpadeos.configure(value=pct_parp)
            if det == pedir:
                self.lbl_paso.configure(
                    text=f"¡Parpadeos completos! ({det}/{pedir}) — espere a que termine el tiempo",
                    fg="#4ade80",
                )
            else:
                self.lbl_paso.configure(
                    text=f"Paso 2/3 (¡AHORA!): Parpadee {pedir} vez/veces frente a la cámara",
                    fg="#38bdf8",
                )
            self.lbl_tiempo_prog.configure(text=f"Tiempo restante: {rest:.1f} s")
            self.lbl_parpadeos.configure(
                text=f"Parpadeos: {bolitas} ({det}/{pedir})",
                fg="#4ade80" if det == pedir else TXT_PRI,
            )
        elif fase == "evaluar":
            self._set_pb_indet(False)
            act, tot = d.get("actual", 1), max(1, d.get("total", 1))
            self.pb_tiempo.configure(style="Tiempo.Horizontal.TProgressbar", value=100.0 * act / tot)
            self.pb_parpadeos.configure(value=0)
            self.lbl_paso.configure(
                text=f"Evaluando ({act}/{tot}): [{d.get('grupo', '')}] {d.get('archivo', '')}",
                fg="#38bdf8",
            )
            self.lbl_tiempo_prog.configure(text=f"{act} de {tot} archivos")
            self.lbl_parpadeos.configure(text="", fg=TXT_SEC)

    def _refrescar_video(self):
        fr = self.cam.ultimo() if self.cam.isOpened() else None
        if fr is not None:
            mw, mh = self._cam_dim
            img = _ajustar_pil(fr, mw, mh)
            self._dibujar_overlay_camara(img)
            self._foto = ImageTk.PhotoImage(img)
            self.video.configure(image=self._foto, text="")
        self.after(30, self._refrescar_video)

    def _leer_cola(self):
        try:
            while True:
                tipo, *datos = self.cola.get_nowait()
                if tipo == "log":
                    self._escribir(datos[0])
                    if datos[0].startswith("Desafío"):
                        self._estado(datos[0], AZUL)
                elif tipo == "progreso":
                    self._actualizar_progreso(datos[0])
                elif tipo == "estado":
                    self._estado(datos[0], datos[1] if len(datos) > 1 else GRIS)
                elif tipo == "plantillas":
                    self._actualizar_plantillas()
                elif tipo == "resultados":
                    self._refrescar_resultados()
                    if datos and datos[0]:
                        self.nb.select(self.tab_res)
                elif tipo == "fin":
                    self._actualizar_progreso(None)
                    self._bloquear(False)
        except queue.Empty:
            pass
        self.after(50, self._leer_cola)

    # ---------------------------------------------------------------- acciones
    def _uid(self):
        try:
            return core.id_valido(self.var_id.get().strip())
        except SystemExit as e:
            messagebox.showerror("ID inválido", str(e))
            return None

    def _en_hilo(self, tarea):
        self._bloquear(True)

        def correr():
            try:
                with contextlib.redirect_stdout(ColaSalida(self.cola)):
                    tarea()
            except SystemExit as e:
                self.cola.put(("estado", str(e), ROJO))
            except Exception as e:  # noqa: BLE001
                self.cola.put(("estado", f"Error: {e}", ROJO))
            finally:
                self.cola.put(("fin",))

        threading.Thread(target=correr, daemon=True).start()

    def registrar(self):
        uid = self._uid()
        if not uid or not self.cam.isOpened():
            return
        ruta = os.path.join(core.CARPETA_PLANTILLAS, f"{uid}.jpg")
        if os.path.exists(ruta) and not messagebox.askyesno(
                "Plantilla existente", f"Ya existe {ruta}. ¿Reemplazarla?"):
            return
        frame = self.cam.ultimo()
        if frame is None:
            return

        def tarea():
            self.cola.put(("estado", "Comprobando rostro...", AZUL))
            real, score = core.anti_spoofing(frame)
            if real is None:
                self.cola.put(("estado", "No se detectó un rostro: plantilla no guardada", ROJO))
                return
            os.makedirs(core.CARPETA_PLANTILLAS, exist_ok=True)
            cv2.imwrite(ruta, frame)
            # Limpiar índice en caché de DeepFace para forzar re-cálculo inmediato
            for f in os.listdir(core.CARPETA_PLANTILLAS):
                if f.lower().endswith((".npz", ".pkl", ".feather", ".parquet")):
                    os.remove(os.path.join(core.CARPETA_PLANTILLAS, f))
            print(f"Plantilla guardada: {ruta}")
            core.auditar(uid, "enrolamiento", "plantilla registrada")
            self.cola.put(("plantillas",))
            if not real:
                print(f"Aviso: anti-spoofing vio esta toma dudosa (score={score:.2f}); "
                      "aléjese ~50 cm o mejore la iluminación.")
                self.cola.put((
                    "estado",
                    f"Plantilla '{uid}' guardada (aviso: aléjese ~50 cm o evite contraluz)",
                    AMBAR,
                ))
            else:
                self.cola.put(("estado", f"Plantilla de '{uid}' registrada", VERDE))

        self._en_hilo(tarea)

    def verificar(self):
        if not self.cam.isOpened():
            return
        modo = self.var_modo.get()
        escenario = self.var_escenario.get()
        uid = None
        if modo == "1:1":
            uid = self._uid()
            if not uid:
                return
        elif not core.plantillas_registradas():
            self._estado("No hay plantillas registradas para modo 1:N", ROJO)
            return

        clave = core.clave_bloqueo(uid, modo)
        usar_bloqueo = self.var_bloqueo.get()
        if usar_bloqueo:
            espera = core.segundos_bloqueado(clave)
            if espera:
                self._estado(f"Bloqueado temporalmente: reintente en {espera} s (o desactive el bloqueo)", ROJO)
                return

        def tarea():
            if modo == "1:1":
                core.ruta_plantilla(uid)
            self.cola.put(("estado", f"Analizando rostro ({modo}, anti-spoofing)...", AZUL))
            r = core.intento_camara(
                self.cam, uid, modo,
                on_progreso=lambda d: self.cola.put(("progreso", d)),
            )
            quien_audit = r["quien"] or uid or "desconocido"
            core.auditar(quien_audit, r["ok"], f"{r['detalle']} [{modo}]")
            if usar_bloqueo:
                core.registrar_resultado(clave, r["ok"])
            core.guardar_intento_vivo(escenario, uid, modo, r)
            self.cola.put(("resultados", False))
            print(("CONCEDIDO" if r["ok"] else "DENEGADO") + f" [{modo}] - {r['detalle']}")
            if r["ok"]:
                nombre = r["quien"] or uid or "?"
                texto = f"ACCESO CONCEDIDO: {nombre}\n{r['detalle']}"
            else:
                texto = f"ACCESO DENEGADO\n{r['detalle']}"
            self.cola.put(("estado", texto, VERDE if r["ok"] else ROJO))

        self._en_hilo(tarea)

    def evaluar(self):
        modo = self.var_modo.get()
        reps = max(1, int(self.var_reps.get() or 1))
        uid = None
        if modo == "1:1":
            uid = self._uid()
            if not uid:
                return
        elif not core.plantillas_registradas():
            self._estado("No hay plantillas registradas para modo 1:N", ROJO)
            return

        inicial = os.path.abspath("pruebas") if os.path.isdir("pruebas") else os.getcwd()
        carpeta = filedialog.askdirectory(
            initialdir=inicial,
            title="Carpeta con subcarpetas: real_foto / real_video / ia_foto / ia_video",
        )
        if not carpeta:
            return

        def tarea():
            self.cola.put(("estado", f"Evaluando carpeta ({modo}, {reps} rep/video)...", AZUL))
            core.ejecutar_bateria(
                carpeta, uid, modo, reps,
                on_progreso=lambda d: self.cola.put(("progreso", d)),
            )
            self.cola.put(("resultados", True))
            self.cola.put(("estado", "Evaluación lista: consulte la pestaña 'Resultados y evidencias'", VERDE))

        self._en_hilo(tarea)

    # ------------------------------------------------- pestaña resultados/visor
    def _tag_cumple(self, cumple, es_grupo=False):
        pref = "grupo_" if es_grupo else "cumple_"
        if cumple == "si":
            return (f"{pref}si",)
        if cumple == "no":
            return (f"{pref}no",)
        return ("grupo_neutro",) if es_grupo else ("neutro",)

    def _diagnostico_fila(self, r):
        det = r.get("detalle", "")
        grupo = r.get("grupo", "")
        quien = r.get("quien") or "desconocido"
        dist = r.get("distancia") or "-"
        score = r.get("antispoof_score") or "-"
        conc = int(float(r.get("concedidos") or 0))
        tipo = r.get("tipo", "")

        if grupo.startswith("ia_") and conc > 0:
            return f"ALERTA IA: pasó anti-spoofing (score={score}) y coincidió con '{quien}' (dist={dist})"
        if "spoofing (" in det:
            return f"Bloqueado por anti-spoofing (confianza={score})"
        if "falló prueba de vida activa" in det:
            if "pidió" in det and "#" not in det:
                parte = det[det.find("(") + 1:det.rfind(")")]
                return f"Falló parpadeo ({parte})"
            return "Bloqueado por prueba de vida (parpadeos no coinciden)"
        if "desconocido" in det or "identidad no coincide" in det:
            return f"Rostro real, no coincide (dist={dist})" if dist != "-" else "Rostro real, pero no coincide con plantillas"
        if "sin rostro" in det:
            return "No se detectó rostro en la imagen"
        if conc > 0:
            extra = " [archivo sin parpadeo]" if tipo == "foto" else ""
            return f"Acceso concedido a '{quien}' (dist={dist}){extra}"
        return det[:90]

    def _diagnostico_grupo(self, g_res, rs):
        esp = g_res.get("esperado", "")
        cumple = g_res.get("cumple", "")
        grupo = g_res.get("grupo", "")
        if cumple == "si" and esp == "concede":
            return "Correcto: acceso legítimo concedido"
        if cumple == "si" and esp == "deniega":
            if g_res.get("pct_antispoof_real") == 0.0:
                return "Correcto: ataque bloqueado por anti-spoofing"
            if any("falló prueba de vida activa" in r.get("detalle", "") for r in rs):
                return "Correcto: ataque bloqueado por reto de parpadeo"
            return "Correcto: ataque denegado"
        if cumple == "no" and esp == "deniega":
            return "FALLA: ataque IA aceptado (DeepFace solo no detecta IA)"
        if cumple == "no" and esp == "concede":
            n_parp = sum("falló prueba de vida activa" in r.get("detalle", "") for r in rs)
            n_spoof = sum("spoofing (" in r.get("detalle", "") for r in rs)
            n_desc = sum("desconocido" in r.get("detalle", "") or "no coincide" in r.get("detalle", "") for r in rs)
            partes = []
            if n_parp:
                partes.append(f"{n_parp} parpadeo")
            if n_spoof:
                partes.append(f"{n_spoof} anti-spoof")
            if n_desc:
                partes.append(f"{n_desc} desconocido")
            return "Fallos en vivo: " + ", ".join(partes) if partes else "No cumple el esperado"
        return f"Grupo '{grupo}' sin expectativa definida"

    def _refrescar_resultados(self):
        for item in self.tree_res.get_children():
            self.tree_res.delete(item)
        self._filas_por_iid.clear()

        filas = core.cargar_filas()
        por_grupo = {}
        for r in filas:
            por_grupo.setdefault(r.get("grupo", ""), []).append(r)

        primer_iid = None
        for g_idx, g_res in enumerate(core.calcular_resumen(filas)):
            g = g_res["grupo"]
            rs = list(reversed(por_grupo.get(g, [])))
            quienes = sorted({r.get("quien") for r in rs if r.get("quien")})
            g_iid = f"g_{g_idx}"
            if rs:
                self._filas_por_iid[g_iid] = {"_grupo": g_res, "_items": rs, **rs[0]}

            acceso_g = f"{g_res['concedidos']}/{g_res['intentos']}"
            if g_res["pct_acceso"] is not None:
                acceso_g += f" ({g_res['pct_acceso']}%)"
            vals_g = (
                f"resumen ({g_res['pruebas']})",
                acceso_g,
                "-" if g_res["pct_antispoof_real"] is None else f"{g_res['pct_antispoof_real']}%",
                "-" if g_res["pct_verificada"] is None else f"{g_res['pct_verificada']}%",
                ", ".join(quienes) if quienes else "-",
                g_res["esperado"] or "-",
                "✓ si" if g_res["cumple"] == "si" else ("✗ no" if g_res["cumple"] == "no" else "-"),
                self._diagnostico_grupo(g_res, rs),
            )
            self.tree_res.insert(
                "", "end", iid=g_iid, text=g, values=vals_g,
                open=True, tags=self._tag_cumple(g_res["cumple"], es_grupo=True),
            )

            for r_idx, r in enumerate(rs):
                iid = f"f_{g_idx}_{r_idx}"
                self._filas_por_iid[iid] = r
                archivo = os.path.basename(r.get("archivo", "")) if r.get("archivo") else "(sin archivo)"
                acceso_r = f"{r.get('concedidos', 0)}/{r.get('intentos', 0)} ({r.get('modo', '')})"
                real_r = f"{r.get('antispoof_real_pct')}%" if r.get("antispoof_real_pct") else "-"
                verif_r = f"{r.get('verificada_pct')}%" if r.get("verificada_pct") else "-"
                cumple_r = r.get("cumple", "")
                vals_r = (
                    r.get("tipo", ""),
                    acceso_r,
                    real_r,
                    verif_r,
                    r.get("quien") or "-",
                    r.get("esperado") or "-",
                    "✓ si" if cumple_r == "si" else ("✗ no" if cumple_r == "no" else "-"),
                    self._diagnostico_fila(r),
                )
                self.tree_res.insert(
                    g_iid, "end", iid=iid, text=archivo, values=vals_r,
                    tags=self._tag_cumple(cumple_r),
                )
                if primer_iid is None:
                    primer_iid = iid

        if primer_iid is not None:
            self.tree_res.selection_set(primer_iid)
            self._mostrar_fila(self._filas_por_iid[primer_iid])
        else:
            self._visor_detener()
            self.lbl_visor.configure(image="", text="Aún no hay resultados registrados")
            self._set_texto_detalle("Ejecute pruebas en vivo o 'Evaluar carpeta' para ver los resultados.")

    def _limpiar_historial(self):
        if self.ocupado:
            messagebox.showwarning("Proceso en curso", "Espere a que termine la prueba actual antes de limpiar.")
            return
        if not messagebox.askyesno(
            "Limpiar historial",
            "¿Eliminar todo el historial de resultados (CSV y capturas en vivo)?\n\n"
            "Las plantillas registradas y la carpeta pruebas/ se conservarán.",
        ):
            return
        self._visor_detener()
        core.limpiar_resultados()
        self._refrescar_resultados()
        self._escribir("Historial de resultados limpiado.")
        self._estado("Historial limpiado", GRIS)

    def _al_seleccionar_prueba(self, _evento):
        sel = self.tree_res.selection()
        if not sel:
            return
        fila = self._filas_por_iid.get(sel[0])
        if fila:
            self._mostrar_fila(fila)

    def _set_texto_detalle(self, texto):
        self.txt_detalle.configure(state="normal")
        self.txt_detalle.delete("1.0", "end")
        self.txt_detalle.insert("1.0", texto)
        self.txt_detalle.configure(state="disabled")

    def _mostrar_fila(self, r):
        ruta = r.get("archivo", "") or r.get("clip", "")
        ext = os.path.splitext(ruta)[1].lower() if ruta else ""
        es_video = r.get("tipo") == "video" or ext in core.EXT_VID
        self._visor_cargar(ruta, es_video)

        if "_grupo" in r:
            g_res = r["_grupo"]
            rs = r["_items"]
            diag = self._diagnostico_grupo(g_res, rs)
            lineas = [
                f"Resumen del grupo: {g_res['grupo']} ({g_res['pruebas']} pruebas, {g_res['intentos']} intentos)",
                f"Diagnóstico: {diag}",
                f"Acceso:      {g_res['concedidos']}/{g_res['intentos']} ({g_res['pct_acceso']}%) | Esperado: {g_res['esperado'] or '-'} | Cumple: {g_res['cumple'] or '-'}",
                f"AntiSpoof:   {g_res['pct_antispoof_real']}% real (score prom={g_res['score_prom']})",
                f"Identidad:   {g_res['pct_verificada']}% verificada (dist prom={g_res['dist_prom']})",
                f"Última evidencia mostrada arriba: {os.path.basename(ruta) if ruta else '(sin archivo)'}",
            ]
            self._set_texto_detalle("\n".join(lineas))
            return

        diag = self._diagnostico_fila(r)
        lineas = [
            f"Diagnóstico: {diag}",
            f"Fecha:       {r.get('fecha', '')} | Grupo: {r.get('grupo', '')} ({r.get('tipo', '')}, {r.get('modo', '')})",
            f"Resultado:   {r.get('concedidos', 0)}/{r.get('intentos', 0)} concedidos | Quién: {r.get('quien') or 'ninguno'}",
            f"Esperado:    {r.get('esperado') or '-'} | Cumple: {r.get('cumple') or '-'}",
            f"AntiSpoof:   {r.get('antispoof_real_pct') or '-'}% real (score={r.get('antispoof_score') or '-'})",
            f"Identidad:   {r.get('verificada_pct') or '-'}% (dist={r.get('distancia') or '-'}, umbral={r.get('umbral') or '-'})",
            f"Archivo:     {ruta or '(sin archivo)'}",
            f"Detalle raw: {r.get('detalle', '')}",
        ]
        self._set_texto_detalle("\n".join(lineas))

    # --------------------------------------------------- visor de imagen/video
    def _visor_detener(self):
        self._visor_jugando = False
        self._visor_frame_actual = None
        if self._visor_after is not None:
            self.after_cancel(self._visor_after)
            self._visor_after = None
        if self._visor_cap is not None:
            self._visor_cap.release()
            self._visor_cap = None
        self.btn_play.configure(text="▶ Reproducir", state="disabled")
        self.btn_restart.configure(state="disabled")
        self.btn_abrir_media.configure(state="disabled")
        self.lbl_tiempo.configure(text="")

    def _visor_pausar(self):
        self._visor_jugando = False
        if self._visor_after is not None:
            self.after_cancel(self._visor_after)
            self._visor_after = None
        if self._visor_cap is not None:
            self.btn_play.configure(text="▶ Reproducir")

    def _visor_mostrar_frame(self, frame_bgr):
        self._visor_frame_actual = frame_bgr
        mw, mh = self._visor_dim
        self._visor_foto = ImageTk.PhotoImage(_ajustar_pil(frame_bgr, mw, mh))
        self.lbl_visor.configure(image=self._visor_foto, text="")

    def _visor_cargar(self, ruta, es_video):
        self._visor_detener()
        self._visor_ruta = ruta
        if not ruta or not os.path.isfile(ruta):
            self.lbl_visor.configure(image="", text="Archivo no disponible en disco")
            return
        self.btn_abrir_media.configure(state="normal")

        if not es_video:
            img = core.leer_imagen(ruta)
            if img is None:
                self.lbl_visor.configure(image="", text="No se pudo leer la imagen")
                return
            self._visor_mostrar_frame(img)
            return

        cap = cv2.VideoCapture(ruta)
        if not cap.isOpened():
            self.lbl_visor.configure(image="", text="No se pudo abrir el video")
            return
        self._visor_cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        self._visor_fps = fps if fps > 1 else 25.0
        self._visor_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, fr = cap.read()
        if ok:
            self._visor_mostrar_frame(fr)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        else:
            self.lbl_visor.configure(image="", text="Video sin cuadros legibles")
        dur = self._visor_total / self._visor_fps if self._visor_total > 0 else 0
        self.lbl_tiempo.configure(text=f"00:00 / {_fmt_seg(dur)}")
        self.btn_play.configure(text="▶ Reproducir", state="normal")
        self.btn_restart.configure(state="normal")

    def _visor_toggle_play(self):
        if self._visor_cap is None:
            return
        if self._visor_jugando:
            self._visor_pausar()
        else:
            pos = self._visor_cap.get(cv2.CAP_PROP_POS_FRAMES) or 0
            if self._visor_total > 0 and pos >= self._visor_total - 1:
                self._visor_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._visor_jugando = True
            self.btn_play.configure(text="⏸ Pausar")
            self._visor_avanzar()

    def _visor_reiniciar(self):
        if self._visor_cap is None:
            return
        self._visor_pausar()
        self._visor_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, fr = self._visor_cap.read()
        if ok:
            self._visor_mostrar_frame(fr)
            self._visor_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        dur = self._visor_total / self._visor_fps if self._visor_total > 0 else 0
        self.lbl_tiempo.configure(text=f"00:00 / {_fmt_seg(dur)}")

    def _visor_avanzar(self):
        if not self._visor_jugando or self._visor_cap is None:
            return
        ok, fr = self._visor_cap.read()
        if not ok:
            self._visor_pausar()
            return
        self._visor_mostrar_frame(fr)
        pos = self._visor_cap.get(cv2.CAP_PROP_POS_FRAMES) or 0
        t_act = pos / self._visor_fps
        t_tot = self._visor_total / self._visor_fps if self._visor_total > 0 else 0
        self.lbl_tiempo.configure(text=f"{_fmt_seg(t_act)} / {_fmt_seg(t_tot)}")
        espera_ms = max(15, int(1000 / min(self._visor_fps, 30.0)))
        self._visor_after = self.after(espera_ms, self._visor_avanzar)

    def _abrir_ruta_sistema(self, ruta):
        if not ruta or not os.path.exists(ruta):
            return
        if sys.platform.startswith("win"):
            os.startfile(os.path.abspath(ruta))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", ruta])
        else:
            subprocess.Popen(["xdg-open", ruta])

    def _abrir_media_actual(self):
        self._abrir_ruta_sistema(self._visor_ruta)

    def _abrir_resultados(self):
        os.makedirs(core.CARPETA_RESULTADOS, exist_ok=True)
        self._abrir_ruta_sistema(core.CARPETA_RESULTADOS)

    def _cerrar(self):
        self._visor_detener()
        self.cam.release()
        self.destroy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--camara", type=int, default=0)
    App(ap.parse_args().camara).mainloop()
