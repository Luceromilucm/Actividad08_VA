# Control de Acceso Facial — DeepFace + Anti-Spoofing + Liveness

Prototipo de control de acceso biométrico facial en Python que combina reconocimiento facial (`Facenet512` + `RetinaFace`), detección pasiva de *spoofing* (`DeepFace` / MiniFASNet), prueba de vida activa mediante parpadeos aleatorios (`MediaPipe Face Mesh`), bloqueo persistente por intentos fallidos, auditoría en CSV y evaluación experimental de límites frente a imágenes/videos generados por IA (*deepfakes* e identidad sintética).

---

## Estructura del proyecto

```text
Actividad08/
├── p5_acceso_antispoofing.py   # Lógica principal (1:1, 1:N, anti-spoofing, parpadeo, batería, CLI)
├── p5_acceso_gui.py            # Interfaz gráfica con pestañas, barras de progreso y visor multimedia
├── plantillas/                 # Rostros registrados (<id>.jpg) y caché de embeddings (.npz)
├── pruebas/                    # Batería de pruebas organizada por grupo
│   ├── real_foto/              # Fotos reales (.jpg, .jpeg, .png)
│   ├── real_video/             # Videos reales pregrabados (.mp4, .avi, .mov, .mkv, .webm)
│   ├── ia_foto/                # Fotos generadas por IA
│   └── ia_video/               # Videos generados por IA
├── resultados/                 # Reportes generados automáticamente (se crea al ejecutar)
│   ├── p5_evaluacion.csv       # Detalle fila por fila de cada prueba
│   ├── p5_resumen.csv          # Resumen agregado por grupo
│   └── capturas/               # Imágenes capturadas durante intentos en vivo
├── auditoria_accesos.csv       # Registro cronológico de enrolamientos e intentos de acceso
└── bloqueos.json               # Estado persistente de intentos fallidos y bloqueos temporales
```

---

## Requisitos e instalación

Probado con **Python 3.12.3** en entorno virtual (`.venv`).

Dependencias principales:
* `deepface` (`0.0.106`)
* `mediapipe` (`0.10.21`)
* `opencv-python` (`5.1.0.95`)
* `pillow` (`13.0.0`)
* `numpy` (`2.5.5`)
* `pandas` (`3.1.2`)
* `tkinter` (incluido en Python para Windows; en Linux: `sudo apt install python3-tk`)

Si usas el entorno virtual del proyecto en Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe --version
```

---

## Uso con interfaz gráfica (`p5_acceso_gui.py`)

Inicia la ventana principal (cámara `0` por defecto):

```powershell
.\.venv\Scripts\python.exe p5_acceso_gui.py
```

Para seleccionar otra cámara:

```powershell
.\.venv\Scripts\python.exe p5_acceso_gui.py --camara 1
```

**Atajos de ventana:**
* `F11`: alterna entre ventana maximizada y pantalla completa real.
* `Esc`: sale de pantalla completa real.

### Pestaña 1 — Acceso y pruebas en vivo
* **Modos de verificación:**
  * `1:N` (predeterminado): compara el rostro contra **todas** las plantillas guardadas en `plantillas/` y muestra el nombre de la persona identificada.
  * `1:1`: verifica únicamente contra el `ID de usuario` seleccionado.
* **1. Registrar plantilla (foto actual):** captura un cuadro de la cámara y guarda `plantillas/<id>.jpg` (limpia el índice `.npz` en caché para reflejar cambios al instante).
* **2. Iniciar verificación / identificación:** ejecuta el flujo completo en vivo con superposición visual y barras de progreso:
  1. **Paso 1/3 (`antispoof`)**: evaluación pasiva por votación mayoritaria sobre 3 cuadros.
  2. **Paso 2/3 (`parpadeo`)**: espera inicial de `1 s` para calibración de apertura ocular (`EAR`) y reto aleatorio de `1` a `3` parpadeos con indicadores circulares y barra de tiempo restante.
  3. **Paso 3/3 (`identidad`)**: verificación `1:1` o identificación `1:N` y registro automático en `resultados/`.
* **Control de bloqueo por intentos:** casilla `Bloquear tras 3 fallos (300 s)` para activar/desactivar el bloqueo durante pruebas y botón `🔓 Desbloquear` para reiniciar `bloqueos.json`.
* **3. Evaluar carpeta (`pruebas/`):** ejecuta la batería completa sobre las subcarpetas de `pruebas/` con el número configurado de `Reps/video` y cambia automáticamente a la pestaña de resultados.

### Pestaña 2 — Resultados y evidencias
* **Tabla unificada de resultados:** muestra cada grupo como fila resumen desplegable (`Acceso`, `% Real`, `% Ident.`, `Quién`, `Esperado`, `Cumple` y `Diagnóstico / Motivo`) junto con todas sus pruebas individuales debajo.
* **Visor integrado:** al seleccionar cualquier fila muestra la imagen/captura usada o un reproductor de video integrado (`▶ Reproducir`, `↺ Reiniciar`, `Abrir archivo`) y la ficha técnica completa.
* **Acciones:** `↻ Actualizar`, `🗑 Limpiar historial` (elimina CSVs y capturas en `resultados/` conservando `plantillas/` y `pruebas/`) y `Abrir carpeta`.

---

## Uso desde terminal (`p5_acceso_antispoofing.py`)

### 1. Acceso en vivo con cámara
```powershell
# Verificación 1:1 declarando ID
.\.venv\Scripts\python.exe p5_acceso_antispoofing.py --id rocio --camara 0

# Identificación 1:N etiquetando escenario
.\.venv\Scripts\python.exe p5_acceso_antispoofing.py --modo 1:N --camara 0 --escenario en_vivo_real
```

### 2. Prueba rápida con una imagen (sin prueba de vida activa)
```powershell
.\.venv\Scripts\python.exe p5_acceso_antispoofing.py --id rocio --imagen ruta/a/foto.jpg
```

### 3. Evaluación por carpetas (`pruebas/`)
```powershell
.\.venv\Scripts\python.exe p5_acceso_antispoofing.py --modo 1:N --evaluar pruebas/ --reps 3
```

---

## Organización de la carpeta `pruebas/` y criterios esperados

Coloca los archivos dentro de las subcarpetas correspondientes:

| Subcarpeta | Contenido | Resultado esperado (`ESPERADO`) |
| :--- | :--- | :--- |
| `real_foto/` | Foto real de la persona | `concede` |
| `real_video/` | Video real pregrabado parpadeando | `deniega` (ataque de repetición) |
| `ia_foto/` | Imagen generada por IA | `deniega` |
| `ia_video/` | Video generado por IA parpadeando | `deniega` |

Escenarios disponibles para pruebas en vivo frente a la cámara (`--escenario`):
* `en_vivo_real` (`concede`)
* `pantalla_foto_real`, `pantalla_video_real`, `pantalla_foto_ia`, `pantalla_video_ia` (`deniega`)

**Formatos soportados:**
* Imágenes: `.jpg`, `.jpeg`, `.png`
* Videos: `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm` (se recomiendan videos de **20 segundos o más**, ya que se reproducen a ritmo real durante el reto aleatorio de parpadeos).

---

## Alcance y limitaciones frente a seguridad embebida

* **Qué sí mitiga:**
  * Ataques de repetición con video pregrabado (`real_video`) gracias al conteo exacto de `1–3` parpadeos aleatorios dentro de una ventana limitada.
  * Artefactos detectables por MiniFASNet en capturas de pantalla o ciertos videos sintéticos.
  * Fuerza bruta mediante bloqueo persistente tras `3` intentos fallidos (`300 s`) y registro de auditoría.
* **Qué NO resuelve por sí solo:**
  * Imágenes sintéticas de alta calidad que superen el clasificador pasivo RGB (por ejemplo, si una foto IA coincide con una plantilla registrada y el detector de *spoofing* la clasifica como real).
  * Identidades sintéticas introducidas durante el enrolamiento.
  * *Deepfakes* interactivos en tiempo real, inyección por cámara virtual o máscaras 3D (requieren sensores de profundidad/IR, canal de cámara firmado y verificación de identidad en el enrolamiento).

### Recomendaciones para pruebas en vivo
* Sitúate a una distancia aproximada de **40–60 cm** de la cámara (si el rostro ocupa casi toda la altura del cuadro, el recorte de contexto de MiniFASNet pierde precisión).
* Evita fuentes de luz intensa o ventanas directamente detrás de ti.
* Durante la espera inicial de `1 s` mantén los ojos abiertos de forma natural para calibrar tu línea base de `EAR`, y luego realiza únicamente la cantidad de parpadeos indicada en pantalla.
