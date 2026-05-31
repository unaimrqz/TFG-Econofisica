# reserva_fraccionaria_distribucion_word.py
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
    'font.size': 24, # Reducido a 24 para que no corte los ejes
    'axes.labelsize': 26,
    'legend.fontsize': 18, # Rediseñado para que no se meta en la curva
    'xtick.labelsize': 22,
    'ytick.labelsize': 22,
    'figure.figsize': (8.5, 5.5), # Lienzo expandido para dar respiro al eje Y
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
numero_agentes = 5000
dinero_base = 50000  # M0
coeficiente_reserva = 0.2  # R bajo para permitir mucha deuda

deuda_maxima = dinero_base * (1.0/coeficiente_reserva - 1.0)

# Parámetros temporales
rounds_equilibrio = 50000  # Suficiente para llegar al equilibrio
rounds_muestreo = 10000
n_muestras = 2000
pasos_entre_muestras = (rounds_muestreo * numero_agentes) // n_muestras

# --- SIMULACIÓN ---
@njit
def simular_distribucion(n_agentes, M0, r, rounds_eq, rounds_muestreo, 
                         pasos_muestreo, n_muestras):
    """Simula y muestrea la distribución en equilibrio"""
    dinero = np.full(n_agentes, M0 / n_agentes, dtype=np.float64)
    deuda_max = M0 * (1.0/r - 1.0)
    deuda_total = 0.0
    
    # Bins para histograma
    promedio = M0 / n_agentes
    m_min = int(-promedio * 8)
    m_max = int(promedio * 15)
    bordes = np.arange(m_min - 0.5, m_max + 1.5, 1.0)
    n_bins = len(bordes) - 1
    histograma_acum = np.zeros(n_bins, dtype=np.float64)
    
    trans_eq = rounds_eq * n_agentes
    trans_total = trans_eq + rounds_muestreo * n_agentes
    muestras = 0
    
    for i in range(trans_total):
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
        
        if (deuda_total + cambio) <= deuda_max:
            dinero[pagador] = m_pag_nuevo
            dinero[receptor] = m_rec_nuevo
            deuda_total += cambio
        
        # Muestreo después del equilibrio
        if i >= trans_eq and (i - trans_eq) % pasos_muestreo == 0 and muestras < n_muestras:
            h, _ = np.histogram(dinero, bins=bordes)
            histograma_acum += h
            muestras += 1
    
    return histograma_acum, bordes, muestras

# --- EJECUCIÓN ---
print("="*60)
print("RESERVA FRACCIONARIA - Distribución en Equilibrio")
print("="*60)
print(f"  N = {numero_agentes}, M0 = {dinero_base}, R = {coeficiente_reserva}")
print(f"  Deuda máxima = {deuda_maxima:,.0f}")
print(f"  Simulando...")

hist, bordes, n_m = simular_distribucion(
    numero_agentes, dinero_base, coeficiente_reserva,
    rounds_equilibrio, rounds_muestreo, pasos_entre_muestras, n_muestras
)

# Normalizar
centros = (bordes[:-1] + bordes[1:]) / 2
ancho = bordes[1] - bordes[0]
prob = hist / (numero_agentes * n_m * ancho)

print(f"  Muestras tomadas: {n_m}")
print("\nGenerando figura...")

# --- FIGURA ---
fig, ax = plt.subplots()

color_sim = '#1f77b4'
# Paleta similar para ambas teóricas (tonos cálidos)
color_teo_pos = '#d62728'  # Rojo
color_teo_neg = '#e377c2'  # Rosa/magenta (mismo estilo, distinto tono)

# Datos de simulación (step histogram) - más sutil para que teoría destaque
mask = prob > 0
ax.step(centros[mask], prob[mask], where='mid', lw=1.2, color=color_sim, 
        alpha=0.7, label='Simulación')
ax.fill_between(centros[mask], prob[mask], step='mid', color=color_sim, alpha=0.1)

# Curvas teóricas exponenciales (asimétricas)
# Para m > 0: P(m) ~ exp(-m/T+)
# Para m < 0: P(m) ~ exp(+m/T-)
mask_pos = (centros > 0) & (prob > 0)
mask_neg = (centros < 0) & (prob > 0)

if np.sum(mask_pos) > 5:
    # Ajustar T+ de la cola positiva
    x_pos = centros[mask_pos]
    y_pos = prob[mask_pos]
    # Usar regresión lineal en log
    log_y = np.log(y_pos[y_pos > 0])
    x_fit = x_pos[:len(log_y)]
    if len(x_fit) > 10:
        coef = np.polyfit(x_fit, log_y, 1)
        T_pos = -1.0 / coef[0]
        A_pos = np.exp(coef[1])
        x_teo = np.linspace(0, np.max(x_pos), 100)
        y_teo = A_pos * np.exp(-x_teo / T_pos)
        ax.plot(x_teo, y_teo, '--', lw=2.5, color=color_teo_pos, 
                label=f'Exponencial $T_+ = {T_pos:.1f}$')

if np.sum(mask_neg) > 5:
    # Ajustar T- de la cola negativa
    x_neg = centros[mask_neg]
    y_neg = prob[mask_neg]
    log_y = np.log(y_neg[y_neg > 0])
    x_fit = x_neg[:len(log_y)]
    if len(x_fit) > 5:
        coef = np.polyfit(x_fit, log_y, 1)
        T_neg = 1.0 / coef[0]  # Signo positivo porque m < 0
        A_neg = np.exp(coef[1])
        x_teo_neg = np.linspace(np.min(x_neg), 0, 100)
        y_teo_neg = A_neg * np.exp(x_teo_neg / T_neg)
        ax.plot(x_teo_neg, y_teo_neg, '--', lw=2.5, color=color_teo_neg,
                label=f'Exponencial $T_- = {T_neg:.1f}$')

# Línea vertical en m=0
ax.axvline(0, ls='--', lw=1, color='gray', alpha=0.5)

# Configuración
ax.set_xlabel(r'Dinero ($m$)')
ax.set_ylabel(r'$P(m)$')
ax.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
ax.legend(frameon=False, loc='upper right')
ax.set_xlim(centros[mask][0] - 5, centros[mask][-1] + 5)

plt.tight_layout()

# GUARDAR
output_dir = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(output_dir, "reserva_fraccionaria_distribucion_presentacion.png"), dpi=300)
fig.savefig(os.path.join(output_dir, "reserva_fraccionaria_distribucion_presentacion.svg"))
print("Guardado: reserva_fraccionaria_distribucion_presentacion.png y .svg")
plt.close(fig)
