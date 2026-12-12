# Actividad 08 – Evolución del reconocimiento facial y desafíos actuales

**Visión Artificial – X ciclo, grupo B · Universidad Nacional del Altiplano · Segunda unidad**
**Docente:** Ing. Mayenka Fernández Chambi

**Integrantes:** Centeno Mamani, Mirian Lucero · Colquehuanca Colquehuanca, Jhosemy Brissett ·
Hancco Vilca, Yennybel Rocio · Mamani Apaza, Sadith Leidy

**Objetivo:** comprender la evolución de los modelos utilizados para el reconocimiento de rostros
(*face recognition*) y los desafíos de la actualidad.

Cada punto de la actividad tiene su propia carpeta con su código, sus resultados y su README. Todos los
experimentos usan la librería [deepface](https://github.com/serengil/deepface) y las fotos de prueba de su
repositorio (`tests/unit/dataset`).

---

## Índice

| Punto | Pregunta | Puntaje | Carpeta |
|---|---|---|---|
| 1 | Face verification, one-shot learning y redes siamesas: ¿están relacionados? | 2 | [`Punto1_2_Siamesas_OneShot/`](Punto1_2_Siamesas_OneShot/) |
| 2 | DeepFace y FaceNet usan los principios de las redes siamesas | 2 | [`Punto1_2_Siamesas_OneShot/`](Punto1_2_Siamesas_OneShot/) |
| 3 | Verificación 1:1 vs. reconocimiento 1:N: qué pasos comparten y cuáles los diferencian | 4 | [`Punto3_Verificacion_vs_Reconocimiento/`](Punto3_Verificacion_vs_Reconocimiento/) |
| 4 | MTCNN vs. YOLO; RetinaFace y MediaPipe como detectores de una pasada | 4 | `Punto4_...` *(la sube su autor/a)* |
| 5 | ¿Sirve deepface contra identidad sintética y deepfakes en un acceso facial embebido? | 4 | [`Punto5_Deepface/`](Punto5_Deepface/) |
| 6 | Informe de todos los ítems y URL del código fuente | 4 | este README + README de cada carpeta |

---

## Punto 1 · Face verification, one-shot learning y redes siamesas

📁 **Carpeta:** [`Punto1_2_Siamesas_OneShot/`](Punto1_2_Siamesas_OneShot/)

**Pregunta:** ¿Están relacionados? Explique cómo y ejemplifique.

**Respuesta.** Sí: son la **tarea**, la **restricción** y la **solución**.

- **Face verification** es la tarea: decidir si dos fotos son de la misma persona (*¿eres quien dices ser?*), una comparación 1:1.
- **One-shot learning** es la restricción: en la práctica solo hay **una foto** por persona (la del registro),
  así que no se puede entrenar un clasificador con muchas fotos por clase. Además, cada persona nueva
  obligaría a reentrenar.
- **La red siamesa** es la solución: en vez de clasificar, aprende a **comparar**. Dos ramas con los
  **mismos pesos** convierten cada foto en un embedding y se mide la distancia
  d = ‖f(x₁) − f(x₂)‖². Si d < τ es la misma persona. Para registrar a alguien nuevo basta guardar el
  embedding de su única foto, **sin reentrenar**.

**Ejemplo y resultados** (`demo_siamesa.py`: red entrenada con 500 personas sintéticas; verifica a dos
personas que nunca vio, registradas con **una sola foto**, umbral τ = 1,0):

| Dice ser | Persona real | d² | Decisión |
|---|---|---|---|
| Ana | Ana | 0,201 | Acepta |
| Ana | Luis | 1,659 | Rechaza |
| Luis | Luis | 0,167 | Acepta |

## Punto 2 · DeepFace y FaceNet como redes siamesas

📁 **Carpeta:** [`Punto1_2_Siamesas_OneShot/`](Punto1_2_Siamesas_OneShot/)

**Pregunta:** Demuestre que «DeepFace y FaceNet son arquitecturas que utilizan los principios de las redes
siamesas». Ejemplifique.

**Respuesta.** Una red siamesa se define por cuatro principios, y ambos modelos los cumplen:

| Principio | DeepFace (Taigman et al., 2014) | FaceNet (Schroff et al., 2015) |
|---|---|---|
| P1. Pesos compartidos | La red se replica para las dos imágenes | La misma red procesa ancla, positivo y negativo |
| P2. Embedding | Vector de 4096 valores | Vector de 128 valores, norma 1 |
| P3. Decisión por distancia | Σ αᵢ·\|f₁ − f₂\| y neurona logística | Distancia euclidiana al cuadrado con umbral |
| P4. Entrenamiento | Pares (etapa siamesa) | Tripletas (*triplet loss*, α = 0,2) |

La diferencia es de grado: en DeepFace la parte siamesa es una etapa añadida sobre un clasificador
(97,35 % en LFW); FaceNet es siamesa de principio a fin y nunca usa softmax (99,63 % en LFW).

**Ejemplo y resultados:**

- **`demo_siamesa.py`** implementa FaceNet a pequeña escala en PyTorch: una sola red `f` para ancla,
  positivo y negativo, entrenada con *triplet loss* (500 personas, 400 pasos, lotes de 128). La pérdida
  media bajó de 0,319 a 0,002. Con **1000 personas nunca vistas**, los aciertos subieron de **56,6 %**
  (sin entrenar) a **92,5 %** (rechaza al 1,7 % de los legítimos y deja pasar al 13,3 % de los impostores).
  `tripletas.png` muestra una tripleta antes, durante y después del entrenamiento.
- **`demo_webcam.py`** hace la verificación one-shot con caras reales desde la cámara web: YuNet detecta y
  alinea, SFace da un embedding de 128 valores y se aplica el umbral oficial de SFace (coseno 0,363,
  d² = 1,274). La misma red se aplica a las dos imágenes: ese es el uso siamés.

## Punto 3 · Verificación 1:1 vs. reconocimiento 1:N

📁 **Carpeta:** [`Punto3_Verificacion_vs_Reconocimiento/`](Punto3_Verificacion_vs_Reconocimiento/)
(incluye una **interfaz interactiva en Streamlit** que corre los dos flujos lado a lado)

**Pregunta:** El reconocimiento facial es más lento que la verificación aunque compartan casi todos los
pasos. ¿Qué pasos comparten y qué pasos los diferencian? Ejemplifique.

**Respuesta.**

- **Comparten** la detección, la alineación y el embedding. Son lo más caro, unos **2 022 ms** por foto en
  CPU, y se calculan una vez por consulta.
- **Los diferencian:**
  - la **comparación**: 1 plantilla (O(1)) contra N plantillas (O(N));
  - la **decisión**: un umbral (sí/no) contra un ranking top-k más umbral (¿quién es?);
  - la **galería**: en 1:N hay que inscribir antes a las N personas.
- Comparar contra 1 plantilla tarda **0.003 ms**; contra **1 millón**, **170.6 ms**.
- `DeepFace.find` tardó **134.7 s** la primera vez, porque construye el índice, y 1.8 s la segunda.
- Con FAR = 0.1 % y N = 1 000, la probabilidad de al menos un falso positivo es **63 %**.

**Ejemplos:**

- **1:1:** Face ID, validar el DNI en el banco.
- **1:N:** buscar a una persona en las cámaras de un aeropuerto, asistencia automática.

## Punto 4 · MTCNN vs. YOLO; RetinaFace y MediaPipe

**Pregunta:** ¿En qué se parecen y diferencian MTCNN y YOLO? ¿RetinaFace y MediaPipe son alternativas para
que la idea de MTCNN sea un detector de una pasada? Ejemplifique.

**Respuesta.**

- **Se parecen:** los dos son detectores con CNN que devuelven cajas con un puntaje de confianza.
  MTCNN y las variantes de YOLO para rostros también devuelven puntos clave (ojos, nariz, boca).
- **Se diferencian:**
  - **MTCNN** es una **cascada de tres redes** (P-Net → R-Net → O-Net) sobre una **pirámide de imágenes**.
    Hace varias pasadas, así que es más lento con muchos rostros, pero es preciso en caras pequeñas y
    alinea con 5 puntos.
  - **YOLO** es un detector de **una sola pasada**: una red predice todas las cajas a la vez sobre una
    rejilla. Es muy rápido y es de propósito general; necesita entrenarse con rostros para esta tarea.
- **¿RetinaFace y MediaPipe resuelven la idea de MTCNN en una pasada?** Sí.
  - **RetinaFace** es *single-shot*, con pirámide de características (FPN) y anclas. Predice en una sola
    pasada lo que MTCNN hacía en tres etapas: caja, 5 puntos faciales y, opcionalmente, una malla 3D.
  - **MediaPipe** (BlazeFace) es un detector de una pasada **ligero**, diseñado para móviles y tiempo real.
    Entrega la caja y 6 puntos clave.

**Resultados** sobre una misma foto grupal con 8 rostros:

| Detector | Rostros | Con ojos | Tiempo |
|---|---|---|---|
| YOLOv8n | **8 / 8** | 5 | **86 ms** |
| RetinaFace | 7 / 8 | 5 | 1 301 ms |
| MTCNN | 5 / 8 | 4 | 386 ms |
| OpenCV (Haar) | 5 / 8 | 2 | 162 ms |

MediaPipe y YuNet no corrieron en este entorno: las versiones recientes de `mediapipe` ya no traen
`mp.solutions`, y la descarga del modelo de YuNet falló.

## Punto 5 · deepface contra identidad sintética y deepfakes

📁 **Carpeta:** [`Punto5_Deepface/`](Punto5_Deepface/)

**Pregunta:** ¿Podrá usarse deepface para resolver los problemas de identidad sintética y deepfakes en un
sistema embebido de seguridad que usa rostros como llave de ingreso? Ejemplifique.

**Respuesta.** **Solo en parte.**

- **Lo que sí aporta deepface:**
  - verificación 1:1 contra la plantilla registrada;
  - un módulo **anti-spoofing** (`anti_spoofing=True`, basado en MiniFASNet) que detecta ataques de
    presentación sencillos, como una foto o una pantalla frente a la cámara.
- **Lo que no resuelve:**
  - **Deepfakes inyectados:** si el atacante entrega la imagen directamente al software (cámara virtual o
    flujo manipulado), el anti-spoofing no los detecta bien.
  - **Identidad sintética:** si el registro se hizo con un rostro generado (GAN), el sistema verifica
    «correctamente» a una persona que no existe. El problema está en el **enrolamiento**, no en la
    comparación.
- **En un sistema embebido** pesan además la RAM, la CPU y la latencia.

Por eso deepface tiene que ser **una capa más**, junto con:

- un desafío de vida aleatorio (parpadeo, girar la cabeza);
- un límite de intentos y un registro de auditoría;
- hardware con profundidad o infrarrojo;
- un enrolamiento presencial con un documento verificado.

**Ejemplo y resultados:**

- **Prototipo de acceso:** anti-spoofing + parpadeo aleatorio + verificación 1:1 + límite de intentos +
  auditoría. La persona registrada obtuvo **acceso concedido** (d = 0.266 < 0.30) y otra persona
  **acceso denegado** (d = 1.005).
- **Inyección simulada:** se entregaron 20 fotos digitales directo al anti-spoofing y **18 de 20 pasaron
  como "reales"**. Esto demuestra que el anti-spoofing de deepface no basta contra una inyección.

## Punto 6 · Informe y código fuente

- Este README resume las respuestas y los resultados de todos los puntos.
- El README de cada carpeta tiene el detalle, el código y cómo ejecutarlo.
- **Código fuente:** https://github.com/Luceromilucm/Actividad08_VA
- **Librería deepface:** https://github.com/serengil/deepface

### Entorno de pruebas

CPU, deepface 0.0.105, TensorFlow 2.22 y Python 3.11.

### Referencias

- Taigman et al. (2014). *DeepFace: Closing the Gap to Human-Level Performance in Face Verification.* CVPR.
- Schroff, Kalenichenko y Philbin (2015). *FaceNet: A Unified Embedding for Face Recognition and Clustering.* CVPR.
- Koch, Zemel y Salakhutdinov (2015). *Siamese Neural Networks for One-shot Image Recognition.* ICML Workshop.
- Zhang et al. (2016). *Joint Face Detection and Alignment using Multi-task Cascaded Convolutional Networks (MTCNN).* IEEE SPL.
- Redmon et al. (2016). *You Only Look Once: Unified, Real-Time Object Detection.* CVPR.
- Deng et al. (2020). *RetinaFace: Single-shot Multi-level Face Localisation in the Wild.* CVPR.
- Bazarevsky et al. (2019). *BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs.*
- Serengil y Özpınar (2024). *A Benchmark of Facial Recognition Pipelines and Co-Usability Performances of Modules.* (deepface)
