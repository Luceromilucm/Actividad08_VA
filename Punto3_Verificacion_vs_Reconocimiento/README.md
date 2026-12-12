# Actividad 08 · Pregunta 3 — Verificación facial (1:1) vs. Reconocimiento facial (1:N)

**Visión Artificial – X ciclo, grupo B · Universidad Nacional del Altiplano**
**Segunda unidad · Actividad 08: evolución de los modelos de reconocimiento facial y desafíos actuales**

**Autora de esta parte:** Centeno Mamani, Mirian Lucero

> Esta carpeta contiene solo **mi parte del trabajo en equipo: la pregunta 3 y su interfaz interactiva**.
> Las demás preguntas (1, 2, 4 y 5) las resolvieron otros integrantes del equipo.

---

## 1. La pregunta

> *El reconocimiento facial es más lento que la verificación facial aunque compartan casi todos los pasos
> del flujo de trabajo. ¿Qué pasos comparten y qué pasos los diferencian? Ejemplifique.* (4 puntos)

## 2. Respuesta corta

| Paso | Verificación 1:1 — *«¿eres X?»* | Reconocimiento 1:N — *«¿quién eres?»* | ¿Igual? |
|---|---|---|---|
| Entrada | foto **+ identidad declarada** (DNI, usuario, código) | solo la foto | ❌ |
| 1. Detección del rostro | RetinaFace | mismo cálculo | ✅ compartido |
| 2. Alineación (por los ojos) | rotación + recorte | mismo cálculo | ✅ compartido |
| 3. Embedding (Facenet512, 512-D) | vector normalizado | mismo vector | ✅ compartido |
| 4. Comparación | **1** distancia coseno → O(1) | **N** distancias coseno → O(N) | ❌ |
| 5. Decisión | umbral sobre 1 distancia → sí / no | ranking top-k + umbral → nombre o «desconocido» | ❌ |
| Base de datos | 1 plantilla (la del declarado) | galería de N plantillas, que hay que inscribir antes | ❌ |
| Falsos positivos | FAR | 1 − (1 − FAR)<sup>N</sup> | ❌ |

**Comparten** los pasos 1 a 3, que son lo más caro (unos 2 s por foto en CPU en mi PC) y se calculan **una
sola vez** por consulta. **Los diferencian** los pasos 4 y 5: la verificación compara contra 1 plantilla y el
reconocimiento contra N plantillas, de modo que su costo crece en línea recta con el tamaño de la galería.
Además el reconocimiento tiene dos costos que la verificación no tiene: **inscribir** las N personas
(calcular N embeddings) y una **probabilidad de falso positivo** que sube con N.

**Ejemplos**

- **1:1:** desbloquear el celular con Face ID, validar el DNI en una agencia bancaria, entrar a un aula
  diciendo el código de estudiante y mostrando la cara.
- **1:N:** buscar a una persona en las cámaras de un aeropuerto, etiquetar a los amigos en una foto, tomar
  asistencia automática sin que nadie diga quién es.

## 3. Resultados medidos

Modelo **Facenet512**, detector **RetinaFace**, distancia coseno, CPU. Fotos del dataset de prueba de
[deepface](https://github.com/serengil/deepface) (`tests/unit/dataset`). Para llegar a galerías grandes
se completan las plantillas reales con vectores aleatorios normalizados: sirven para medir el **costo de
buscar**, no la exactitud. Salida completa en [`logs/p3.txt`](logs/p3.txt) y
[`resultados/p3_tiempos.csv`](resultados/p3_tiempos.csv).

| N (personas en la galería) | Comparación | Total por consulta |
|---:|---:|---:|
| 1 (verificación) | 0.003 ms | 2 022.1 ms |
| 10 | 0.003 ms | 2 022.1 ms |
| 100 | 0.004 ms | 2 022.1 ms |
| 1 000 | 0.032 ms | 2 022.1 ms |
| 10 000 | 0.750 ms | 2 022.9 ms |
| 100 000 | 13.5 ms | 2 035.6 ms |
| 1 000 000 | 170.6 ms | 2 192.7 ms |

Pasos compartidos (detectar + alinear + embedding): **2 022 ms por imagen** (mediana).

Lo que se ve en los números:

1. **Con N pequeño los dos tardan lo mismo:** casi todo el tiempo está en los pasos compartidos.
2. **Con N grande la comparación crece en línea recta con N** (×10 personas ≈ ×10 tiempo). Con 1 millón de
   personas ya cuesta 170 ms, unas **64 000 veces** lo que cuesta la comparación 1:1. Cada persona extra suma
   unos 170 ns, así que alrededor de **N ≈ 12 millones** (del orden de la población de un país) la búsqueda
   sola cuesta lo mismo que todo el resto del flujo.
3. **El costo oculto es la inscripción:** `DeepFace.find` tardó **134.7 s** la primera vez (calcula el
   embedding de cada foto de la carpeta) y **1.8 s** la segunda (índice en caché). `DeepFace.verify` con
   dos fotos tardó **3.6 s**.
4. **Más N, más falsos positivos:** con FAR = 0.1 % por comparación y N = 1 000, la probabilidad de que
   **al menos una** persona de la galería se confunda con la consulta es **63 %**. En 1:1 esa probabilidad
   sigue siendo 0.1 %.

![Tiempo de comparación según N y probabilidad de falsos positivos](resultados/p3_figura.png)

## 4. La interfaz interactiva (`p3_demo_interfaz.py`)

Una app en **Streamlit** que pasa **la misma foto** por los dos flujos y los muestra **lado a lado, paso a
paso**, con los tiempos reales medidos en la PC:

- **Entrada:** una foto del dataset (agrupado en 13 personas según `master.csv` y
  `face-recognition-pivot.csv`), una foto tomada con la **cámara** o un archivo subido.
- **Columna izquierda, verificación 1:1:** eliges a quién *dice ser* la persona. Si eliges a otra, simulas a
  un impostor.
- **Columna derecha, reconocimiento 1:N:** busca en una galería de N = 13 a 1 000 000 personas, con barra
  de progreso, y muestra el **top-5** con miniaturas y distancias.
- Los pasos 1 a 3 se marcan como 🔗 **compartidos**: se calculan una vez y se dibujan en ambas columnas
  (rostro con caja y ojos, recorte alineado con el ángulo de rotación, mapa de color del embedding).
- **Gráficos:**
  - una consulta descompuesta paso a paso, que marca dónde se separan los dos flujos;
  - el tiempo total según N en escala log, con el punto donde el reconocimiento **empieza a demorar** y
    referencias de escala (una empresa, Perú, India).
- **Métricas:** pasos compartidos, comparación 1:1, comparación 1:N (cuántas veces más lenta) y costo
  estimado de inscribir N personas.
- **Detalles opcionales:** un barrido real de N (1 → 1 000 000) y la curva de falsos positivos según el FAR
  elegido.
- **Inscripción one-shot:** con la cámara puedes inscribir tu cara con **una sola foto** y volver a probar.
  Se guarda solo en la memoria de la sesión.
- **Barra lateral:** detector (`retinaface`, `yunet`, `mtcnn`, `opencv`), N, umbral de distancia, FAR y una
  «cámara lenta» que solo agrega pausas visuales; los tiempos mostrados son siempre los medidos.
- Al final, la **tabla de respuesta** a la pregunta se llena con los tiempos de esa ejecución.

## 5. Archivos

| Archivo | Qué es |
|---|---|
| `p3_demo_interfaz.py` | Interfaz interactiva en Streamlit (ver sección 4) |
| `p3_verificacion_vs_reconocimiento.py` | Script de medición: pasos compartidos, comparación para N = 1…10⁶, `DeepFace.find` vs. `DeepFace.verify` y gráficos |
| `ejecutar_demo_p3.bat` | Abre la interfaz con doble clic en Windows (usa `.venv`) |
| `requirements.txt` | Dependencias |
| `logs/p3.txt` | Salida de consola del script de medición |
| `resultados/p3_tiempos.csv`, `p3_tiempos.png` | Tiempo de comparación según N |
| `resultados/p3_falsos_positivos.png` | P(≥1 falso positivo) según N y FAR |
| `resultados/p3_figura.png` | Figura para el informe (las dos anteriores juntas) |
| `resultados/p3_demo_barrido.csv` | Barrido de N hecho desde la interfaz |
| `resultados/p3_galeria_Facenet512_retinaface.npz` | Embeddings de la galería ya calculados (caché de la interfaz; si se borra, se regenera) |

## 6. Instalación y ejecución

Probado en Windows 11 con Python 3.11 y CPU. Todos los comandos se ejecutan **dentro de esta carpeta**.

```bash
# 0. Entrar a la carpeta del punto 3
git clone https://github.com/Luceromilucm/Actividad08_VA.git
cd Actividad08_VA/Punto3_Verificacion_vs_Reconocimiento

# 1. Entorno e instalación
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

# 2. Fotos de prueba de deepface. La interfaz las busca en ./deepface_repo (dentro de esta carpeta)
git clone --depth 1 https://github.com/serengil/deepface.git deepface_repo
```

**Interfaz** (se abre en el navegador, en http://localhost:8501):

```bash
python p3_demo_interfaz.py
# o:  streamlit run p3_demo_interfaz.py
# o:  doble clic en ejecutar_demo_p3.bat
```

**Script de medición:**

```bash
python p3_verificacion_vs_reconocimiento.py --dataset deepface_repo/tests/unit/dataset
```

La primera ejecución descarga los pesos de Facenet512 y RetinaFace en `./.deepface/weights`.

## 7. Código fuente y referencias

- Código de esta parte: https://github.com/Luceromilucm/Actividad08_VA/tree/main/Punto3_Verificacion_vs_Reconocimiento
- Librería deepface (S. Serengil): https://github.com/serengil/deepface
- Schroff, Kalenichenko y Philbin (2015). *FaceNet: A Unified Embedding for Face Recognition and Clustering.* CVPR.
- Deng et al. (2020). *RetinaFace: Single-shot Multi-level Face Localisation in the Wild.* CVPR.
- ISO/IEC 19795-1, rendimiento de sistemas biométricos: FAR/FRR y la diferencia entre verificación e identificación.
