# entropia_mult_vs_add_scientific.py
# Comparación evolución entropía: modelo aditivo vs multiplicativo
# Figura científica para TFG - Capítulo 4

import numpy as np
import matplotlib.pyplot as plt
from numba import njit

# --- Estilo científico ---
plt.rc('font', family='serif', size=12)
plt.rc('mathtext', fontset='cm')
plt.rc('axes', labelsize=14, titlesize=14)
plt.rc('legend', fontsize=11)
plt.rc('xtick', labelsize=11)
plt.rc('ytick', labelsize=11)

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


def main():
    print("Simulando evolución de entropía...")
    
    # Eje temporal
    t = np.linspace(0, tmax, puntos)
    
    # Simular ambos modelos
    print("  Modelo aditivo (regla 3)...")
    S_aditivo = entropy_evolution(N, M, tmax, puntos, 3, ALPHA)
    
    print("  Modelo multiplicativo...")
    S_mult = entropy_evolution(N, M, tmax, puntos, 4, ALPHA)
    
    # --- Crear figura ---
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Graficar curvas
    ax.plot(t, S_aditivo, color=COLORS[0], linewidth=1.8,
            label=r'Aditivo (regla 3)')
    ax.plot(t, S_mult, color=COLORS[1], linewidth=1.8, linestyle='--',
            label=rf'Multiplicativo ($\alpha = {ALPHA:.2f}$)')
    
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
    plt.show()
    
    print("\n" + "="*60)
    print("GUARDAR COMO: entropia_mult_vs_add.pdf")
    print("UBICACIÓN: results/plots/modelos_multiplicativos/entropy_comparacion/")
    print("COPIAR A: docs/Memoria_TFG_v2/figures/")
    print("="*60)


if __name__ == "__main__":
    main()
