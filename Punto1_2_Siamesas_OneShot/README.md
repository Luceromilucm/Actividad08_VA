# Actividad 08 · Puntos 1 y 2: verificación facial, one-shot learning y redes siamesas

**Visión Artificial – X ciclo, grupo B · Universidad Nacional del Altiplano**
**Segunda unidad · Actividad 08: evolución de los modelos de reconocimiento facial y desafíos actuales**

**Autor de esta parte:** Colquehuanca Colquehuanca, Jhosemy Brissett

> Esta carpeta contiene solo **mi parte del trabajo en equipo: los puntos 1 y 2**.
> Las demás preguntas (3, 4 y 5) las resolvieron otros integrantes del equipo.

## Contenido

| Archivo | Qué hace |
|---|---|
| `demo_siamesa.py` | Cómo **aprende** una red siamesa: entrena con *triplet loss* (FaceNet) sobre caras sintéticas y verifica personas nuevas con una sola foto (one-shot). Corre en segundos y no descarga nada. |
| `demo_webcam.py` | Cómo se **usa** una red ya entrenada con caras reales: detección y alineación con YuNet, embedding con SFace (OpenCV), registro con una foto y verificación 1:1 con la webcam o con dos fotos. |
| `tripletas.png` | Figura que genera `demo_siamesa.py`: una tripleta (ancla, positivo, negativo) antes, durante y después del entrenamiento. |
| `modelos/` | Aquí `demo_webcam.py` descarga los modelos ONNX de YuNet y SFace la primera vez (no se suben al repositorio). |

## Cómo ejecutar

```bash
pip install -r requirements.txt

python demo_siamesa.py           # imprime los resultados y guarda tripletas.png
python demo_siamesa.py --ver     # además anima la tripleta en una ventana

python demo_webcam.py                        # webcam (teclas: R registrar, N cambiar "dice ser", B borrar, Q salir)
python demo_webcam.py --camara 1             # otra cámara
python demo_webcam.py --fotos a.jpg b.jpg    # compara dos fotos, sin cámara
```

Privacidad: en `demo_webcam.py` los rostros y embeddings viven solo en memoria y se borran al cerrar.

---

---

## Ítem 1. ¿Face verification, one-shot learning y siamese network están relacionados? (2 pts)

**Sí.** Los tres se relacionan así:

| Concepto | Qué es | Papel |
|---|---|---|
| **Face verification** | Responder *"¿esta persona es quien dice ser?"*. Compara **1 a 1** dos rostros y responde sí o no. | La **tarea** |
| **One-shot learning** | Aprender a reconocer a alguien con **una sola foto**. | La **restricción** del problema real |
| **Siamese network** | Dos redes **idénticas con los mismos pesos** que convierten cada rostro en un vector (*embedding*) y luego miden la **distancia** entre los dos vectores. | La **solución** (arquitectura) |

### ¿Por qué un clasificador normal no sirve?
Un clasificador CNN con softmax tendría una salida por persona. Eso tiene dos problemas:
1. En una empresa hay **1 foto por empleado**. No alcanza para entrenar un clasificador.
2. Si entra un empleado nuevo, cambia el número de clases y hay que **reentrenar** la red.

### La idea clave: aprender una función de **similitud** en vez de una clase
Se aprende una función `d(img1, img2)`:

```
d(img1, img2) = || f(img1) − f(img2) ||²
si d ≤ τ  → misma persona
si d > τ  → personas distintas
```

`f` es la red siamesa (cada rama aplica la misma `f`). La red **no aprende quién es Ana**. Aprende **a comparar rostros**, así que funciona con personas que nunca vio. Con eso se cumple el *one-shot*: para registrar a alguien basta con **una foto** y no hay que reentrenar.

### Ejemplo
Control de acceso de una empresa:
1. **Registro (one-shot):** Ana se toma 1 foto → `f(foto) = e_Ana` (vector de 128 números) → se guarda.
2. **En la puerta:** Ana dice "soy Ana", la cámara toma otra foto → `e_nueva`.
3. **Verificación:** `d(e_nueva, e_Ana) = 0.20 < τ = 1.0` → **acceso permitido**.
   Si Luis dice "soy Ana": `d = 1.66 > τ` → **rechazado**.

Esto es lo que imprime `demo_siamesa.py`. La red se entrena con 500 personas sintéticas y luego verifica a **Ana y Luis, que nunca vio**, con **una sola foto de registro** de cada uno:
```
dice ser Ana  | es Ana  | d² = 0.201 -> ACEPTA
dice ser Ana  | es Luis | d² = 1.659 -> RECHAZA
dice ser Luis | es Luis | d² = 0.167 -> ACEPTA
```

### Cómo se entrena una siamesa
Con **pares** de imágenes y la *contrastive loss*: si el par es de la misma persona, se acercan sus embeddings; si es de personas distintas, se alejan hasta un margen *m*:
```
L = y·d²  +  (1−y)·max(0, m − d)²        (y = 1 si es la misma persona)
```

**Origen histórico:** Bromley y LeCun (1993) usaron redes siamesas para **verificar firmas**. Koch et al. (2015) las usaron para *one-shot* con caracteres (Omniglot). En rostros, la idea pasa a DeepFace y FaceNet (ítem 2).

---

## Ítem 2. "DeepFace y FaceNet usan los principios de las redes siamesas". Demostrar (2 pts)

### Paso 1: ¿cuáles son los principios de una red siamesa?
- **P1.** Varias ramas **idénticas con pesos compartidos** (la misma función `f` se aplica a cada entrada).
- **P2.** Cada entrada se convierte en un **vector de características (embedding)**.
- **P3.** La decisión se toma con una **distancia o similitud** entre esos vectores, no con una clase fija.
- **P4.** Se entrena con **pares (o tripletas)** de ejemplos "igual / distinto".

Si DeepFace y FaceNet cumplen P1 a P4, la afirmación es verdadera.

### Paso 2: DeepFace (Taigman et al., Facebook, CVPR 2014)
- Pipeline: detección → **alineación 3D** (frontalización) → red de 9 capas (con capas *locally connected*, ~120 M de parámetros) → vector de **4096** características.
- Primero se entrena como clasificador de 4 030 identidades (4,4 M de fotos). Luego **se quita la capa softmax** y la red queda como extractor de características (**P2**).
- En el artículo, los autores dicen explícitamente que probaron una **"Siamese network"**: la red ya entrenada **se replica dos veces, una por cada imagen, con los mismos pesos** (**P1**). La salida es la diferencia absoluta ponderada entre los dos vectores:
  ```
  d(f1, f2) = Σ αᵢ · | f1[i] − f2[i] |
  ```
  Después viene una neurona logística que dice "misma persona / distinta" (**P3**). Esa capa final se entrena con **pares** de rostros (**P4**).
- Resultado: **97,35 %** en LFW, cerca del nivel humano (97,53 %).

→ DeepFace **usa literalmente una red siamesa** en su etapa de verificación.

### Paso 3: FaceNet (Schroff, Kalenichenko y Philbin, Google, CVPR 2015)
- Aprende **directamente** un embedding `f(x) ∈ ℝ¹²⁸` normalizado (`||f(x)|| = 1`) (**P2**). La **distancia euclidiana** entre embeddings mide la similitud entre rostros (**P3**).
- Se entrena con **tripletas** (**P4**): ancla *a*, positivo *p* (la misma persona) y negativo *n* (otra persona). La **misma red** se aplica a las tres imágenes (**P1**): es una **red siamesa de 3 ramas** (*triplet network*).
- **Triplet loss:**
  ```
  L = max(0,  ||f(a) − f(p)||²  −  ||f(a) − f(n)||²  +  α),   α = 0.2
  ```
  La loss busca que la persona correcta esté **más cerca** que la incorrecta, por lo menos con un margen α.
- Ejemplo numérico:
  - `d(a,p) = 0.3`, `d(a,n) = 0.4` → `L = 0.3 − 0.4 + 0.2 = 0.1 > 0`. Todavía hay error y la red ajusta sus pesos.
  - `d(a,p) = 0.3`, `d(a,n) = 0.9` → `L = 0`. La tripleta ya está bien separada.
- Con el mismo embedding se puede hacer **verificación** (umbral de distancia), **reconocimiento** (vecino más cercano) y **clustering**.
- Resultado: **99,63 %** en LFW y 95,12 % en YouTube Faces.

### Paso 4: tabla de demostración

| Principio siamés | DeepFace | FaceNet |
|---|---|---|
| P1. Ramas con pesos compartidos | Red replicada 2 veces | Misma red para *a*, *p*, *n* |
| P2. Embedding | Vector de 4096 | Vector de 128 (normalizado) |
| P3. Decisión por distancia | Σ αᵢ·\|f1−f2\| + logística | Distancia L2² con umbral |
| P4. Entrenamiento por pares o tripletas | Pares (capa siamesa) | Tripletas (triplet loss) |

Las dos cumplen los 4 principios, así que **la afirmación es verdadera**. La diferencia es de grado:
- **DeepFace** usa la siamesa como una **etapa añadida** sobre un clasificador.
- **FaceNet** es siamesa **desde el inicio**: se entrena de punta a punta solo con distancias, sin softmax.

### Ejemplo práctico
- **Demo propia** (`demo_siamesa.py`): una sola red `f` se aplica a ancla, positivo y negativo (pesos compartidos) y se entrena con la triplet loss de FaceNet. Después verifica a personas nuevas con un umbral. Con 1000 personas que nunca vio, los aciertos suben de 56,6 % (sin entrenar) a 92,5 %; aún rechaza al 1,7 % de los legítimos y deja pasar al 13,3 % de los impostores. El gráfico `tripletas.png` muestra una tripleta antes, durante y después del entrenamiento.
- **Con la librería `deepface`**, las dos arquitecturas están disponibles. Al verificar, la librería pasa las dos fotos por **el mismo modelo** y compara sus embeddings, es decir, aplica una red siamesa:
  ```python
  from deepface import DeepFace
  r = DeepFace.verify("ana_registro.jpg", "ana_puerta.jpg", model_name="Facenet")
  print(r["verified"], r["distance"], r["threshold"])
  ```

---

## Referencias
- Bromley, J., et al. (1993). *Signature Verification using a "Siamese" Time Delay Neural Network*. NIPS.
- Koch, G., Zemel, R., Salakhutdinov, R. (2015). *Siamese Neural Networks for One-shot Image Recognition*. ICML Deep Learning Workshop.
- Taigman, Y., Yang, M., Ranzato, M., Wolf, L. (2014). *DeepFace: Closing the Gap to Human-Level Performance in Face Verification*. CVPR.
- Schroff, F., Kalenichenko, D., Philbin, J. (2015). *FaceNet: A Unified Embedding for Face Recognition and Clustering*. CVPR. https://arxiv.org/abs/1503.03832
- Librería deepface: https://github.com/serengil/deepface
