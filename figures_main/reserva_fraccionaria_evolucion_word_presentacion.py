# reserva_fraccionaria_evolucion_word.py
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
    'font.size': 28, # Aumentado para presentación
    'axes.labelsize': 34, # Ejes más grandes
    'legend.fontsize': 24,
    'xtick.labelsize': 26,
    'ytick.labelsize': 26,
    'figure.figsize': (8.5, 5.5), # Lienzo expandido para dar respiro
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'svg.fonttype': 'path',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.5,
})

# --- PARÁMETROS (como en Xi et al.) ---
numero_agentes = 5000
dinero_base = 50000  # M0, promedio = 10 por agente (bajo para que la convergencia sea gradual)

# Diferentes coeficientes de reserva
coeficientes_R = [0.2, 0.5, 0.8]

# Parámetros temporales - MUCHOS más rounds para ver convergencia completa
rounds_tracking = 10000  # Suficiente para que TODAS converjan
intervalo_tracking = 10  # Cada 10 rounds para no tener demasiados puntos

# --- SIMULACIÓN ---
@njit
def simular_evolucion_M(n_agentes, M0, r, rounds_max, intervalo):
    """Simula modelo de reserva fraccionaria y trackea M(t)"""
    dinero = np.full(n_agentes, M0 / n_agentes, dtype=np.float64)
    deuda_maxima = M0 * (1.0/r - 1.0)
    deuda_total = 0.0
    
    n_puntos = rounds_max // intervalo
    historial_M = np.zeros(n_puntos)
    historial_rounds = np.zeros(n_puntos)
    idx = 0
    
    trans_totales = rounds_max * n_agentes
    
    for i in range(trans_totales):
        # Elegir par
        pagador = np.random.randint(0, n_agentes)
        receptor = np.random.randint(0, n_agentes)
        while pagador == receptor:
            receptor = np.random.randint(0, n_agentes)
        
        delta = 1.0
        
        # Calcular cambio de deuda
        deuda_antes = 0.0
        if dinero[pagador] < 0:
            deuda_antes -= dinero[pagador]
        if dinero[receptor] < 0:
            deuda_antes -= dinero[receptor]
        
        m_pag_nuevo = dinero[pagador] - delta
        m_rec_nuevo = dinero[receptor] + delta
        
        deuda_despues = 0.0
        if m_pag_nuevo < 0:
            deuda_despues -= m_pag_nuevo
        if m_rec_nuevo < 0:
            deuda_despues -= m_rec_nuevo
        
        cambio = deuda_despues - deuda_antes
        
        # Restricción de reserva fraccionaria
        if (deuda_total + cambio) <= deuda_maxima:
            dinero[pagador] = m_pag_nuevo
            dinero[receptor] = m_rec_nuevo
            deuda_total += cambio
        
        # Tracking
        if (i + 1) % n_agentes == 0:
            round_actual = (i + 1) // n_agentes
            if round_actual % intervalo == 0 and idx < n_puntos:
                historial_M[idx] = M0 + deuda_total
                historial_rounds[idx] = round_actual
                idx += 1
    
    return historial_rounds[:idx], historial_M[:idx]

# --- EJECUCIÓN ---
print("="*60)
print("RESERVA FRACCIONARIA - Evolución M(t)")
print("="*60)

# Colores científicos
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

fig, ax = plt.subplots()

for i, r in enumerate(coeficientes_R):
    M_teorico = dinero_base / r
    print(f"\n  R = {r}: M_max teórico = {M_teorico:,.0f}")
    print(f"    Simulando...")
    
    rounds, M_t = simular_evolucion_M(
        numero_agentes, dinero_base, r, rounds_tracking, intervalo_tracking
    )
    
    # Normalizar M(t) por M0 para comparar mejor
    M_normalizado = M_t / dinero_base
    M_teorico_norm = 1.0 / r
    
    # Curva de evolución
    ax.plot(rounds, M_normalizado, '-', lw=1.8, color=colors[i], 
            label=f'$R = {r}$  $(M_{{max}}/M_0 = {M_teorico_norm:.1f})$')
    
    # Línea horizontal del límite teórico
    ax.axhline(M_teorico_norm, ls='--', lw=1.2, color=colors[i], alpha=0.5)

# Línea de referencia M = M0
ax.axhline(1.0, ls=':', lw=1, color='gray', alpha=0.7)

# Configuración
ax.set_xlabel(r'Rondas de intercambio', labelpad=12)
ax.set_ylabel(r'$M(t) / M_0$', labelpad=12)
ax.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
# Subimos la leyenda de tamaño y la ajustamos verticalmente para evitar que monte en la curva azul o naranja
ax.legend(frameon=False, loc='center right', bbox_to_anchor=(0.95, 0.62), fontsize=24)
ax.set_xlim(0, rounds_tracking)

plt.tight_layout()

# GUARDAR
output_dir = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(output_dir, "reserva_fraccionaria_evolucion_presentacion.png"), dpi=300)
fig.savefig(os.path.join(output_dir, "reserva_fraccionaria_evolucion_presentacion.svg"))
print("Guardado: reserva_fraccionaria_evolucion_presentacion.png y .svg")
plt.close(fig)
