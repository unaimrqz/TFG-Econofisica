# reserva_fraccionaria_evolucion_scientific.py
# Evolución del dinero total M(t) para diferentes coeficientes de reserva R
# ESTILO CIENTÍFICO - Solo muestra, NO guarda automáticamente
# Basado en Xi et al. (2005)

import numpy as np
import matplotlib.pyplot as plt
from numba import njit

# --- ESTILO GRÁFICO CIENTÍFICO ---
import matplotlib
matplotlib.rcParams['text.usetex'] = False
plt.rc('font', family='serif', size=12)
plt.rc('mathtext', fontset='cm')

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

fig, ax = plt.subplots(figsize=(8, 6))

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
ax.set_xlabel(r'Rondas de intercambio', fontsize=14)
ax.set_ylabel(r'$M(t) / M_0$', fontsize=14)
ax.set_title(r'Convergencia del Modelo de Reserva Fraccionaria', 
             fontsize=14, fontweight='bold')
ax.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
ax.legend(fontsize=10, frameon=False, loc='upper left', bbox_to_anchor=(0.02, 0.98))
ax.set_xlim(0, rounds_tracking)

plt.tight_layout()

print("\n" + "="*60)
print("GUARDAR COMO: reserva_fraccionaria_evolucion.pdf")
print("UBICACIÓN: results/plots/modelos_deuda/")
print("COPIAR A: docs/Memoria_TFG_v2/figures/")
print("="*60)

plt.show()
