"""
Demo para los ítems 1 y 2 (Actividad 08).

Muestra, con una red pequeña en PyTorch y sin descargar modelos:
  1. Una red siamesa = UNA sola red aplicada a varias fotos (pesos compartidos).
  2. Qué le hace la triplet loss (FaceNet) a UNA tripleta: antes y después de entrenar.
  3. Verificación facial = comparar la distancia entre embeddings con un umbral.
  4. One-shot = registrar a una persona con UNA foto, sin reentrenar.

Las "caras" son vectores sintéticos, para que corra en segundos:
    foto = rasgos de la persona + condiciones (luz, pose...) + ruido
Las condiciones cambian mucho el vector, así que dos fotos de la misma persona
NO se parecen al inicio. La red tiene que aprender a ignorarlas.

Ejecutar:  python demo_siamesa.py          (imprime resultados y guarda tripletas.png)
           python demo_siamesa.py --ver    (además anima la tripleta en una ventana)
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
torch.manual_seed(0)

DIM_IMG, DIM_EMB = 64, 16
N_PERSONAS, PASOS, LOTE = 500, 400, 128
MARGEN = 0.2     # alfa de FaceNet
SEMILLA_EJEMPLO = 1     # distinta de la semilla general, para no repetir sus números
UMBRAL = 1.0     # d² máxima para decir "es la misma persona"


# ---------------- Datos sintéticos ----------------
CONDICIONES = torch.randn(6, DIM_IMG)     # 6 efectos (luz, pose...) iguales para todo el mundo


def foto(persona, ruido=0.3):
    """Una foto NUEVA de la persona: mismos rasgos, otras condiciones al azar."""
    intensidad = torch.randn(*persona.shape[:-1], len(CONDICIONES))
    return persona + intensidad @ CONDICIONES + ruido * torch.randn_like(persona)


# ---------------- La red y la loss ----------------
class Encoder(nn.Module):
    """La 'rama' de la siamesa: foto -> embedding normalizado (como FaceNet, ||f(x)||=1)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(DIM_IMG, 64), nn.ReLU(), nn.Linear(64, DIM_EMB))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def dist2(u, v):
    """Distancia euclidiana al cuadrado entre embeddings."""
    return (u - v).pow(2).sum(-1)


def triplet_loss(a, p, n):
    """FaceNet: max(0, d²(a,p) - d²(a,n) + margen)."""
    return F.relu(dist2(a, p) - dist2(a, n) + MARGEN)


f = Encoder()                                       # UNA sola red -> pesos compartidos
personas = torch.randn(N_PERSONAS, DIM_IMG)         # identidades de entrenamiento

# Una tripleta fija que vamos a seguir durante todo el entrenamiento. Se elige a propósito
# una que empieza MAL: la primera en que el negativo está más cerca del ancla que el positivo.
with torch.no_grad():
    for k in range(N_PERSONAS - 1):
        tripleta = foto(personas[k]), foto(personas[k]), foto(personas[k + 1])
        a, p, n = (f(x) for x in tripleta)
        if dist2(a, p) > dist2(a, n):
            break

# 1000 personas que la red NUNCA ve al entrenar: sirven para medir
nuevas = torch.randn(1000, DIM_IMG)
registro, puerta = foto(nuevas), foto(nuevas)       # 2 fotos distintas de cada una


@torch.no_grad()
def medir_tripleta():
    """Las 3 distancias² de la tripleta seguida: (a,p), (a,n), (p,n)."""
    a, p, n = (f(x) for x in tripleta)
    return dist2(a, p).item(), dist2(a, n).item(), dist2(p, n).item()


@torch.no_grad()
def verificar_nuevas():
    """1000 intentos legítimos y 1000 impostores (la persona k dice ser la k+1)."""
    reg, pta = f(registro), f(puerta)
    return dist2(pta, reg), dist2(pta, reg.roll(-1, 0))


def aciertos(misma, otra):
    """Promedio entre legítimos aceptados e impostores rechazados (0.5 = azar)."""
    return ((misma < UMBRAL).float().mean() + (otra >= UMBRAL).float().mean()).item() / 2


# ---------------- Entrenamiento ----------------
antes = verificar_nuevas()
historia = [medir_tripleta()]      # historia[k] = tripleta seguida tras k pasos
losses = []
opt = torch.optim.Adam(f.parameters(), lr=1e-2)

print(f"Entrenando con {N_PERSONAS} personas, {LOTE} tripletas por paso:")
for paso in range(PASOS):
    i = torch.randint(0, N_PERSONAS, (LOTE,))                        # 128 personas al azar
    j = (i + torch.randint(1, N_PERSONAS, (LOTE,))) % N_PERSONAS     # para cada una, OTRA persona
    ancla, positivo, negativo = foto(personas[i]), foto(personas[i]), foto(personas[j])

    # Las TRES ramas son la MISMA red f: esto es lo que hace "siamesa" a FaceNet
    por_tripleta = triplet_loss(f(ancla), f(positivo), f(negativo))
    loss = por_tripleta.mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

    losses.append(loss.item())
    historia.append(medir_tripleta())
    if paso in (0, 100, 200, PASOS - 1):
        pendientes = (por_tripleta > 0).sum().item()
        print(f"  paso {paso:3d}  triplet loss = {loss.item():.4f}  "
              f"tripletas que aún enseñan algo: {pendientes:3d} de {LOTE}")
despues = verificar_nuevas()

# ---------------- 1) Una tripleta, antes y después ----------------
print(f"\nUna tripleta que empieza mal (a y p = dos fotos de la persona {k}, n = foto de la persona {k + 1}):")
for nombre, (d_ap, d_an, _) in [("antes  ", historia[0]), ("después", historia[-1])]:
    cuenta = d_ap - d_an + MARGEN
    print(f"  {nombre}  d²(a,p) = {d_ap:.2f}  d²(a,n) = {d_an:.2f}  ->  "
          f"loss = max(0, {d_ap:.2f} - {d_an:.2f} + {MARGEN}) = {max(0, cuenta):.2f}")

# ---------------- 2) One-shot: Ana y Luis, una sola foto de registro ----------------
print("\nVerificación 1:1 con personas que la red nunca vio (ya no hay tripletas, solo 2 fotos):")
# Caso ilustrativo: la semilla se eligió para mostrar un caso típico. La red también se
# equivoca (ver los porcentajes de abajo); con otras semillas Luis a veces logra pasar por Ana.
torch.manual_seed(SEMILLA_EJEMPLO)
gente = {"Ana": torch.randn(DIM_IMG), "Luis": torch.randn(DIM_IMG)}
with torch.no_grad():
    base_datos = {nombre: f(foto(p)) for nombre, p in gente.items()}     # 1 foto, sin reentrenar
    for dice_ser, real in [("Ana", "Ana"), ("Ana", "Luis"), ("Luis", "Luis")]:
        d = dist2(f(foto(gente[real])), base_datos[dice_ser]).item()     # foto nueva en la puerta
        decision = "ACEPTA" if d < UMBRAL else "RECHAZA"
        print(f"  dice ser {dice_ser:4s} | es {real:4s} | d² = {d:.3f} -> {decision}")

# ---------------- 3) ¿De verdad aprendió? ----------------
print("\nAciertos con 1000 personas nuevas (50 % = adivinar al azar):")
print(f"  red sin entrenar: {aciertos(*antes):.1%}")
print(f"  red entrenada:    {aciertos(*despues):.1%}")
misma, otra = despues
print(f"  errores de la entrenada: rechaza al {(misma >= UMBRAL).float().mean().item():.1%} de los legítimos "
      f"y deja pasar al {(otra < UMBRAL).float().mean().item():.1%} de los impostores")


# ---------------- Gráficos ----------------
import matplotlib  # noqa: E402

VER = "--ver" in sys.argv
if not VER:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NARANJA, AZUL, TINTA, GRIS = "#C8611E", "#2F6FA8", "#1B2333", "#4A5568"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "text.color": TINTA, "axes.labelcolor": GRIS,
    "xtick.color": GRIS, "ytick.color": GRIS, "axes.edgecolor": "#CFC8B8",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "figure.facecolor": "#FAFAF7", "axes.facecolor": "#FAFAF7",
})


def dibujar_tripleta(ax, paso):
    """Tres puntos siempre forman un triángulo: con sus 3 distancias se dibuja EXACTO en 2D."""
    ap2, an2, pn2 = historia[paso]
    ap, an = ap2 ** 0.5, an2 ** 0.5
    p = (ap, 0.0)
    nx = (ap2 + an2 - pn2) / (2 * ap)                       # ley de cosenos
    n = (nx, max(an2 - nx ** 2, 0) ** 0.5)
    ax.clear()
    ax.add_patch(plt.Circle((0, 0), (ap2 + MARGEN) ** 0.5, fill=False, ls="--", lw=1.2, ec=GRIS))
    for q, color in ((p, NARANJA), (n, AZUL)):
        ax.plot([0, q[0]], [0, q[1]], color=color, lw=2, zorder=1)
    for q, color, txt, dx, dy, lado in (((0, 0), TINTA, "ancla", -0.12, 0, "right"),
                                        (p, NARANJA, "positivo", 0.12, 0, "left"),
                                        (n, AZUL, "negativo", 0, 0.17, "center")):
        ax.scatter(*q, s=130, color=color, edgecolors="#FAFAF7", linewidths=2, zorder=3)
        ax.text(q[0] + dx, q[1] + dy, txt, ha=lado, va="center", fontsize=11, zorder=2,
                bbox={"fc": "#FAFAF7", "ec": "none", "pad": 1})
    perdida = max(0, ap2 - an2 + MARGEN)
    ax.set_title(f"Tras {paso} pasos · loss = {perdida:.2f}\n"
                 f"d²(a,p) = {ap2:.2f}   d²(a,n) = {an2:.2f}", fontsize=12)
    ax.set(xlim=(-1.7, 2.1), ylim=(-1.6, 1.9), aspect="equal", xticks=[], yticks=[])
    for lado in ax.spines.values():
        lado.set_visible(False)


fig, ejes = plt.subplots(2, 3, figsize=(14, 9), height_ratios=[1.25, 1])
fig.suptitle("La triplet loss acerca el positivo y saca al negativo del círculo punteado",
             fontsize=17, fontweight="bold", x=0.03, ha="left")
for ax, paso in zip(ejes[0], (0, 20, PASOS)):
    dibujar_tripleta(ax, paso)

ejes[1, 0].plot(range(1, PASOS + 1), losses, color=TINTA, lw=2)
ejes[1, 0].set(xlabel="paso", ylim=(0, None))
ejes[1, 0].set_title("Triplet loss media del lote", fontsize=12)

cajas = torch.linspace(0, 4, 41).tolist()
tope = 0
for ax, (misma, otra), nombre in ((ejes[1, 1], antes, "Sin entrenar"), (ejes[1, 2], despues, "Entrenada")):
    for datos, color, etiqueta in ((misma, NARANJA, "misma persona"), (otra, AZUL, "otra persona")):
        ax.hist(datos.tolist(), cajas, color=color, alpha=0.25)
        ax.hist(datos.tolist(), cajas, color=color, histtype="step", lw=2, label=etiqueta)
    tope = max(tope, ax.get_ylim()[1])
    ax.axvline(UMBRAL, color=TINTA, lw=1.5, ls="--", label="umbral")
    ax.set(xlabel="d² entre registro y puerta", ylabel="intentos")
    ax.set_title(f"{nombre}: {aciertos(misma, otra):.1%} de aciertos (personas nuevas)", fontsize=12)
    ax.legend(frameon=False, fontsize=10)
for ax in ejes[1, 1:]:
    ax.set_ylim(0, tope)

fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2)
salida = Path(__file__).with_name("tripletas.png")
fig.savefig(salida, dpi=130)
print(f"\nGráfico guardado en {salida.name}")

if VER:
    from matplotlib.animation import FuncAnimation
    plt.close(fig)
    ventana, eje = plt.subplots(figsize=(7, 7.5))
    # Más lento al principio, que es cuando casi todo cambia
    cuadros = [0] * 15 + list(range(1, 60)) + list(range(60, PASOS + 1, 10)) + [PASOS] * 20
    animacion = FuncAnimation(ventana, lambda k: dibujar_tripleta(eje, k), frames=cuadros, interval=90)
    plt.show()
