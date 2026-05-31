# multiplicative_alpha_scientific.py
# Comparación de distribuciones para diferentes valores de alpha
# ESTILO CIENTÍFICO - Solo muestra, NO guarda automáticamente

import numpy as np
import matplotlib.pyplot as plt
from numba import njit

# --- ESTILO GRÁFICO CIENTÍFICO ---
import matplotlib
matplotlib.rcParams['text.usetex'] = False
plt.rc('font', family='serif', size=12)
plt.rc('mathtext', fontset='cm')

# --- PARÁMETROS ---
numero_agentes = 5000
dinero_total = 5e6
temperatura = dinero_total / numero_agentes  # T = 1000

# Valores de alpha a comparar
alphas = [0.1, 0.33, 0.5, 0.7]

# Simulación
transacciones_equilibrio = 5_000_000
n_muestras = 1000
pasos_entre_muestras = 1000
transacciones_totales = transacciones_equilibrio + (n_muestras * pasos_entre_muestras)

# --- FUNCIÓN TEÓRICA ---
def boltzmann(m, T):
    """Distribución de Boltzmann-Gibbs (referencia)"""
    return (1/T) * np.exp(-m/T)

# --- SIMULACIÓN ---
@njit
def simular_multiplicativo(n_agentes, dinero_total, trans_totales, trans_eq, 
                           pasos_muestreo, n_muestras, alpha):
    """Modelo multiplicativo: delta_m = alpha * m_pagador"""
    dinero = np.full(n_agentes, dinero_total / n_agentes, dtype=np.float64)
    
    dinero_max = (dinero_total / n_agentes) * 10
    n_bins = 300
    bordes = np.linspace(0, dinero_max, n_bins + 1)
    histograma = np.zeros(n_bins, dtype=np.float64)
    muestras = 0
    
    for i in range(trans_totales):
        # Elegir par de agentes
        idx1 = np.random.randint(0, n_agentes)
        idx2 = np.random.randint(0, n_agentes)
        while idx1 == idx2:
            idx2 = np.random.randint(0, n_agentes)
        
        # Regla multiplicativa
        delta = alpha * dinero[idx1]
        dinero[idx1] -= delta
        dinero[idx2] += delta
        
        # Muestreo
        if i >= trans_eq and (i - trans_eq) % pasos_muestreo == 0:
            h, _ = np.histogram(dinero, bins=bordes)
            histograma += h
            muestras += 1
    
    return histograma, bordes, muestras

# --- EJECUCIÓN ---
print("="*60)
print("MODELO MULTIPLICATIVO - Comparación de α")
print("="*60)

# Colores del estilo científico
colors = ['#2ca02c', '#1f77b4', '#ff7f0e', '#d62728']

resultados = []
for idx, alpha in enumerate(alphas):
    print(f"  Simulando α = {alpha}...")
    hist, bordes, n_m = simular_multiplicativo(
        numero_agentes, dinero_total, transacciones_totales,
        transacciones_equilibrio, pasos_entre_muestras, n_muestras, alpha
    )
    
    # Normalizar
    centros = (bordes[:-1] + bordes[1:]) / 2
    ancho = bordes[1] - bordes[0]
    prob = hist / (numero_agentes * n_m * ancho)
    
    resultados.append({
        'alpha': alpha,
        'centros': centros,
        'prob': prob,
        'color': colors[idx]
    })

print("\nGenerando figura...")

# --- FIGURA ---
fig, ax = plt.subplots(figsize=(8, 6))

# Datos de simulación (histogramas tipo escalera con relleno)
for r in resultados:
    ax.step(r['centros'], r['prob'], where='mid', linewidth=1.8, 
            color=r['color'], label=rf"Simulación $\alpha={r['alpha']}$")
    ax.fill_between(r['centros'], r['prob'], step='mid', 
                    color=r['color'], alpha=0.15)

# Referencia de Boltzmann (línea discontinua negra)
x_teo = np.linspace(0, 6000, 500)
ax.plot(x_teo, boltzmann(x_teo, temperatura), 'k--', lw=1.8, 
        label=r'Boltzmann ($\alpha \to 0$)', zorder=10)

# Configuración
ax.set_xlim(0, 6000)
ax.set_ylim(0, 0.0015)
ax.set_xlabel(r'Dinero ($m$)', fontsize=14)
ax.set_ylabel(r'Densidad de Probabilidad $P(m)$', fontsize=14)
ax.set_title(r'Modelo Multiplicativo: Efecto de $\alpha$', fontsize=16, fontweight='bold')
ax.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
ax.legend(fontsize=10, frameon=False, loc='upper right')

fig.tight_layout()
plt.show()

print("\n" + "="*60)
print("GUARDAR COMO: multiplicative_alpha.pdf")
print("UBICACIÓN: results/plots/modelos_multiplicativos/distribucion_alpha/")
print("COPIAR A: docs/Memoria_TFG_v2/figures/")
print("="*60)
