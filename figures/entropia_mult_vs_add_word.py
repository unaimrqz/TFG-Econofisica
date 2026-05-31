# entropia_mult_vs_add_word.py
# Versión Word con estilo estándar

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import os

# --- ESTILO WORD ---
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times'],
    'text.usetex': False,
    'mathtext.fontset': 'stix',
    'font.size': 20,
    'axes.labelsize': 21,
    'legend.fontsize': 19,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'figure.figsize': (6.0, 4.0),
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'svg.fonttype': 'path',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.5,
})

COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

# --- Parámetros ---
N = 500           # Número de agentes
M = 5e5           # Dinero total
tmax = 2000       # Transacciones totales
puntos = 500      # Puntos de muestreo
ALPHA = 1.0/3.0   # Parámetro multiplicativo


@njit
def entropy_evolution(N, M, tmax, puntos, rule, alpha):
    """
    Simula evolución de entropía.
    rule=3: aditivo (regla 3)
    rule=4: multiplicativo (fracción alpha del pagador)
    """
    pasos = tmax // puntos
    dinero = np.full(N, M / N, dtype=np.float64)
    
    # Bins para histograma
    dinero_max = (M / N) * 6
    n_bins = 200
    bordes = np.linspace(0, dinero_max, n_bins + 1)
    
    entropia = np.zeros(puntos, dtype=np.float64)
    muestra = 0
    
    for i in range(tmax):
        # Seleccionar par de agentes
        idx1 = np.random.randint(0, N)
        idx2 = np.random.randint(0, N)
        while idx1 == idx2:
            idx2 = np.random.randint(0, N)
        
        # Calcular transacción según regla
        if rule == 3:  # Aditivo regla 3
            v = np.random.rand()
            delta = v * M / N
        else:  # rule == 4: Multiplicativo
            delta = alpha * dinero[idx1]
        
        # Ejecutar transacción si hay fondos
        if dinero[idx1] >= delta:
            dinero[idx1] -= delta
            dinero[idx2] += delta
        
        # Muestrear entropía
        if (i + 1) % pasos == 0 and muestra < puntos:
            hist, _ = np.histogram(dinero, bins=bordes)
            P = hist / N
            P_valid = P[P > 0]
            S = -np.sum(P_valid * np.log(P_valid))
            entropia[muestra] = S
            muestra += 1
    
    return entropia


# --- EJECUCIÓN ---
print("Simulando evolución de entropía...")

# Eje temporal
t = np.linspace(0, tmax, puntos)

# Simular ambos modelos
print("  Modelo aditivo (regla 3)...")
S_aditivo = entropy_evolution(N, M, tmax, puntos, 3, ALPHA)

print("  Modelo multiplicativo...")
S_mult = entropy_evolution(N, M, tmax, puntos, 4, ALPHA)

# --- Crear figura ---
fig, ax = plt.subplots()

# Graficar curvas
ax.plot(t, S_aditivo, color=COLORS[0], linewidth=1.8,
        label=r'Aditivo')
ax.plot(t, S_mult, color=COLORS[1], linewidth=1.8, linestyle='--',
        label=rf'Multiplicativo')

# Etiquetas y formato
ax.set_xlabel(r'Tiempo (transacciones)')
ax.set_ylabel(r'Entropía $S$')
ax.set_xlim(0, tmax)
ax.set_ylim(0, None)

# Grid suave
ax.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)

# Leyenda sin marco, posición inferior derecha
ax.legend(loc='lower right', frameon=False)

fig.tight_layout()

# GUARDAR
output_dir = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(output_dir, "entropia_mult_vs_add.png"), dpi=300)
fig.savefig(os.path.join(output_dir, "entropia_mult_vs_add.svg"))
print("Guardado: entropia_mult_vs_add.png y .svg")
plt.close(fig)
