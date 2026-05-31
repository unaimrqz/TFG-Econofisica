# chakraborti_homogeneo_word.py
# Versión Word con estilo estándar

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy.stats import gamma
import os

# --- ESTILO WORD ---
FONT_SCALE = 1.5

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times'],
    'text.usetex': False,
    'mathtext.fontset': 'stix',
    'font.size': 10 * FONT_SCALE,
    'axes.labelsize': 11 * FONT_SCALE,
    'legend.fontsize': 9 * FONT_SCALE,
    'xtick.labelsize': 9 * FONT_SCALE,
    'ytick.labelsize': 9 * FONT_SCALE,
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

# --- PARÁMETROS ---
numero_agentes = 2000
dinero_total = 2e6
temperatura = dinero_total / numero_agentes  # T = 1000

# Valores de λ a comparar
lambdas = [0.0, 0.3, 0.6, 0.9]

# Simulación
transacciones_equilibrio = 3_000_000
n_muestras = 1000
pasos_entre_muestras = 1000
transacciones_totales = transacciones_equilibrio + (n_muestras * pasos_entre_muestras)

# --- DISTRIBUCIÓN TEÓRICA ---
def gamma_chakraborti(m, lam, T):
    """
    Distribución Gamma para el modelo de Chakraborti homogéneo.
    k = (1 + 2λ)/(1 - λ), θ = T/k
    """
    if lam >= 1.0:
        return np.zeros_like(m)
    k = (1 + 2*lam) / (1 - lam)
    theta = T / k
    return gamma.pdf(m, a=k, scale=theta)

# --- SIMULACIÓN ---
@njit
def simular_chakraborti_homo(n_agentes, dinero_total, trans_totales, trans_eq, 
                              pasos_muestreo, n_muestras, lam):
    """Modelo de Chakraborti con λ homogéneo"""
    dinero = np.full(n_agentes, dinero_total / n_agentes, dtype=np.float64)
    
    dinero_max = (dinero_total / n_agentes) * 8
    n_bins = 200
    bordes = np.linspace(0, dinero_max, n_bins + 1)
    histograma = np.zeros(n_bins, dtype=np.float64)
    muestras = 0
    
    for t in range(trans_totales):
        # Elegir par de agentes
        i = np.random.randint(0, n_agentes)
        j = np.random.randint(0, n_agentes)
        while i == j:
            j = np.random.randint(0, n_agentes)
        
        # Regla de Chakraborti
        m_i, m_j = dinero[i], dinero[j]
        bote = (1 - lam) * m_i + (1 - lam) * m_j
        epsilon = np.random.rand()
        
        dinero[i] = lam * m_i + epsilon * bote
        dinero[j] = lam * m_j + (1 - epsilon) * bote
        
        # Muestreo
        if t >= trans_eq and (t - trans_eq) % pasos_muestreo == 0:
            h, _ = np.histogram(dinero, bins=bordes)
            histograma += h
            muestras += 1
    
    return histograma, bordes, muestras

# --- EJECUCIÓN ---
print("="*60)
print("MODELO CHAKRABORTI HOMOGÉNEO - Comparación de λ")
print("="*60)

# Colores del estilo científico
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

resultados = []
for idx, lam in enumerate(lambdas):
    print(f"  Simulando λ = {lam}...")
    hist, bordes, n_m = simular_chakraborti_homo(
        numero_agentes, dinero_total, transacciones_totales,
        transacciones_equilibrio, pasos_entre_muestras, n_muestras, lam
    )
    
    # Normalizar
    centros = (bordes[:-1] + bordes[1:]) / 2
    ancho = bordes[1] - bordes[0]
    prob = hist / (numero_agentes * n_m * ancho)
    
    resultados.append({
        'lambda': lam,
        'centros': centros,
        'prob': prob,
        'color': colors[idx]
    })

print("\nGenerando figura...")

# --- FIGURA ---
fig, ax = plt.subplots()

# Datos de simulación (histogramas tipo escalera con relleno)
for r in resultados:
    ax.step(r['centros'], r['prob'], where='mid', linewidth=1.8, 
            color=r['color'], label=rf"Simulación $\lambda={r['lambda']}$")
    ax.fill_between(r['centros'], r['prob'], step='mid', 
                    color=r['color'], alpha=0.15)

# Curvas teóricas (Gamma)
x_teo = np.linspace(0.01, 6000, 500)
for r in resultados:
    y_teo = gamma_chakraborti(x_teo, r['lambda'], temperatura)
    ax.plot(x_teo, y_teo, '--', lw=1.6, color='black', alpha=0.9)

# Configuración
ax.set_xlim(0, 5000)
ax.set_ylim(0, 0.0025)
ax.set_xlabel(r'Dinero ($m$)')
ax.set_ylabel(r'Densidad de Probabilidad $P(m)$')
ax.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)

# Leyenda personalizada (solo simulaciones, teoría implícita por guiones)
ax.legend(frameon=False, loc='upper right')

# Nota sobre la convención
ax.text(0.98, 0.56, 'Líneas discontinuas:\nDistribución Gamma teórica', 
    transform=ax.transAxes, fontsize=8 * FONT_SCALE, ha='right', va='top',
        style='italic', color='gray')

fig.tight_layout()

# GUARDAR
output_dir = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(output_dir, "chakraborti_homogeneo.png"), dpi=300)
fig.savefig(os.path.join(output_dir, "chakraborti_homogeneo.svg"))
print("Guardado: chakraborti_homogeneo.png y .svg")
plt.close(fig)

# --- FIGURAS INDIVIDUALES (para compatibilidad con memoria v2) ---
print("Generando figuras individuales...")
for r in resultados:
    fig_ind, ax_ind = plt.subplots()
    
    # Simulación
    ax_ind.step(r['centros'], r['prob'], where='mid', linewidth=1.8, 
                color=r['color'], label='Simulación MC')
    ax_ind.fill_between(r['centros'], r['prob'], step='mid', 
                        color=r['color'], alpha=0.15)
    
    # Teoría Gamma
    y_teo = gamma_chakraborti(x_teo, r['lambda'], temperatura)
    ax_ind.plot(x_teo, y_teo, '--', lw=2, color='#333333', 
                label='Distribución Gamma')
    
    ax_ind.set_xlim(0, 5000)
    ax_ind.set_ylim(0, 0.0025)
    ax_ind.set_xlabel(r'Dinero ($m$)')
    ax_ind.set_ylabel(r'$P(m)$')
    ax_ind.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
    ax_ind.legend(frameon=False, loc='upper right')
    
    fig_ind.tight_layout()
    fname = f"chakraborti_lambda_{r['lambda']}"
    fig_ind.savefig(os.path.join(output_dir, f"{fname}.png"), dpi=300)
    fig_ind.savefig(os.path.join(output_dir, f"{fname}.svg"))
    plt.close(fig_ind)
    print(f"  Guardado: {fname}.png y .svg")

print("¡Listo!")
