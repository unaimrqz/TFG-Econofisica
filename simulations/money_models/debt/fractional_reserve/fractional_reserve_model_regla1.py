# fractional_reserve_model_regla1.py
# Modelo de Reserva Fraccionaria basado en Xi et al. (2005)
# Versión con REGLA 1: Δm = 1 (transferencia unitaria, como en el paper original)

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import time  # para medir tiempos de ejecución


# --- PARÁMETROS DE LA SIMULACIÓN (Paper Xi et al. 2005) ---
numero_agentes = 25000      # N = 2.5 × 10^4
dinero_base = 250000        # M0 = 2.5 × 10^5 (promedio = 10 por agente)
coeficiente_reserva = 0.8   # R=0.8 significa que el banco guarda el 80%

deuda_maxima_sistema = dinero_base * ((1.0/coeficiente_reserva) - 1.0)  # Límite de deuda total
# Para R=0.8: deuda_max = 5e5 * (1.25 - 1) = 5e5 * 0.25 = 1.25e5

# --- PARÁMETROS DE TIEMPO ---
# Con la regla 1 (Δm=1) necesitamos MUCHAS más transacciones porque cada una mueve muy poco
rounds=8e3 # 8e5 rounds de N transacciones cada uno en el paper, le he bajado a 8e3 para que no tarde tanto
transacciones_totales = int(rounds * numero_agentes)  # Salen 200 millones de transacciones con 2e5 rounds


# --- FUNCIÓN DE SIMULACIÓN ---
@njit
def ejecutar_simulacion_reserva_fraccionaria(numero_agentes, dinero_base, deuda_maxima, n_pasos):
    """
    Simula el modelo de reserva fraccionaria con REGLA 1 (Δm = 1).
    
    La diferencia con regla3 es que aquí siempre se transfiere 1 unidad,
    independientemente del dinero de los agentes. Esto es lo que usa el paper.
    """
    # --- Inicialización ---
    dinero = np.full(numero_agentes, dinero_base / numero_agentes, dtype=np.float64)
    
    # Registramos la deuda total del sistema
    deuda_total_actual = 0.0
    
    # --- Bucle principal ---
    for i in range(n_pasos):
        # Elegimos pareja aleatoria
        pagador = np.random.randint(0, numero_agentes)
        receptor = np.random.randint(0, numero_agentes)
        while pagador == receptor:
            receptor = np.random.randint(0, numero_agentes)
        
        # --- REGLA 1: Δm = 1 (transferencia unitaria) ---
        delta_dinero = 1.0
        
        # --- LÓGICA DEL BANCO ---
        # Calculamos si esta transacción crearía más deuda de la permitida
        
        # ¿Cuánta deuda tiene cada uno ANTES?
        deuda_pagador_antes = 0.0
        if dinero[pagador] < 0:
            deuda_pagador_antes = -dinero[pagador]
            
        deuda_receptor_antes = 0.0
        if dinero[receptor] < 0:
            deuda_receptor_antes = -dinero[receptor]
        
        # como quedarían DESPUÉS?
        m_pagador_despues = dinero[pagador] - delta_dinero
        m_receptor_despues = dinero[receptor] + delta_dinero
        
        deuda_pagador_despues = 0.0
        if m_pagador_despues < 0:
            deuda_pagador_despues = -m_pagador_despues
            
        deuda_receptor_despues = 0.0
        if m_receptor_despues < 0:
            deuda_receptor_despues = -m_receptor_despues
        
        # cuánto cambia la deuda total?
        cambio_deuda = (deuda_pagador_despues + deuda_receptor_despues) - (deuda_pagador_antes + deuda_receptor_antes)
        
        # --- RESTRICCIÓN DE RESERVA FRACCIONARIA ---
        if (deuda_total_actual + cambio_deuda) <= deuda_maxima:
            dinero[pagador] = m_pagador_despues
            dinero[receptor] = m_receptor_despues
            deuda_total_actual += cambio_deuda
            
    return dinero


# --- EJECUCIÓN ---
print("--- Simulación de Reserva Fraccionaria (REGLA 1: Δm=1) ---")
print(f"Agentes: {numero_agentes}")
print(f"Dinero Base M0: {dinero_base:,.0f}")
print(f"Coeficiente de Reserva R: {coeficiente_reserva}")
print(f"Deuda Máxima del Sistema: {deuda_maxima_sistema:,.0f}")
print(f"Transacciones: {transacciones_totales:,}")

tiempo_inicio = time.time()

dinero_final = ejecutar_simulacion_reserva_fraccionaria(
    numero_agentes, dinero_base, deuda_maxima_sistema, transacciones_totales
)

tiempo_fin = time.time()
print(f"Simulación completada en {tiempo_fin - tiempo_inicio:.2f} segundos.")


# --- ANÁLISIS DE RESULTADOS ---
agentes_positivos = dinero_final[dinero_final > 0]
agentes_negativos = dinero_final[dinero_final < 0]

T_positiva = np.mean(agentes_positivos) if len(agentes_positivos) > 0 else 0
T_negativa = np.mean(np.abs(agentes_negativos)) if len(agentes_negativos) > 0 else 0

print(f"\n--- Resultados ---")
print(f"Agentes con dinero positivo: {len(agentes_positivos)} ({100*len(agentes_positivos)/numero_agentes:.1f}%)")
print(f"Agentes con deuda: {len(agentes_negativos)} ({100*len(agentes_negativos)/numero_agentes:.1f}%)")
print(f"Temperatura T+ : {T_positiva:.2f}")
print(f"Temperatura T- (deudores): {T_negativa:.2f}")


# --- GRÁFICO 1: ESCALA LINEAL ---
plt.figure(1, figsize=(12, 7))

alturas, bordes, _ = plt.hist(dinero_final, bins=150, density=True, 
                              color='royalblue', edgecolor='blue', alpha=0.7, 
                              label='Simulación')

A = np.max(alturas)

m_positivo = np.linspace(0, np.max(dinero_final), 200)
teoria_positiva = A * np.exp(-m_positivo / T_positiva)
plt.plot(m_positivo, teoria_positiva, 'r-', linewidth=2.5, 
         label=f'Teoría T+ = {T_positiva:.0f}')

m_negativo = np.linspace(np.min(dinero_final), 0, 200)
teoria_negativa = A * np.exp(m_negativo / T_negativa)
plt.plot(m_negativo, teoria_negativa, 'r--', linewidth=2.5, 
         label=f'Teoría T- = {T_negativa:.0f}')

plt.axvline(0, color='gray', linestyle=':', alpha=0.5)  # línea vertical en m=0
plt.title(f'Distribución con Reserva Fraccionaria REGLA 1 (R={coeficiente_reserva}) - Escala Lineal')
plt.xlabel('Dinero (m)')
plt.ylabel('Densidad de Probabilidad P(m)')
plt.legend()
plt.grid(True, alpha=0.3)

texto_parametros = (
    f"Parámetros de Simulación\n"
    f"Nº agentes: {numero_agentes:,}\n"
    f"Dinero Base M0: {dinero_base:,.0f}\n"
    f"Coef. Reserva R: {coeficiente_reserva}\n"
    f"Deuda Máx. Sistema: {deuda_maxima_sistema:,.0f}\n"
    f"Transacciones: {transacciones_totales:,}\n"
    f"Regla: Δm = 1"
)
plt.text(0.98, 0.98, texto_parametros,
         transform=plt.gca().transAxes,
         fontsize=9,
         verticalalignment='top',
         horizontalalignment='right',
         bbox=dict(boxstyle='square,pad=0.5', facecolor='lightgrey', alpha=0.5, edgecolor='black'))

plt.tight_layout()
#plt.savefig('../../../results/plots/fractional_reserve_model/fractional_reserve_regla1_lineal.pdf')
plt.show()


# --- GRÁFICO 2: ESCALA SEMI-LOGARÍTMICA ---
plt.figure(2, figsize=(12, 7))

centros_bins = (bordes[:-1] + bordes[1:]) / 2
indices_validos = alturas > 0  # para evitar log(0)

plt.plot(centros_bins[indices_validos], alturas[indices_validos], 'bo', markersize=3, 
         label='Datos Simulación')
plt.plot(m_positivo, teoria_positiva, 'r-', linewidth=2.5, label=f'Ajuste T+ = {T_positiva:.0f}')
plt.plot(m_negativo, teoria_negativa, 'r--', linewidth=2.5, label=f'Ajuste T- = {T_negativa:.0f}')

plt.yscale('log')
plt.axvline(0, color='gray', linestyle=':', alpha=0.5)
plt.title(f'Comprobación Exponencial (Semi-Log) REGLA 1 - R={coeficiente_reserva}')
plt.xlabel('Dinero (m)')
plt.ylabel('Log P(m)')
plt.legend()
plt.grid(True, which="both", linestyle='--', alpha=0.3)
plt.ylim(bottom=1e-5)  # cortar el ruido de abajo

plt.tight_layout()
#plt.savefig('../../../results/plots/fractional_reserve_model/fractional_reserve_regla1_log.pdf')
plt.show()
