# fractional_reserve_model_regla3.py
# Modelo de Reserva Fraccionaria basado en Xi et al. (2005)
# Versión con REGLA 3: Δm = v × promedio (converge más rápido que la Regla 1 del paper)

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import time  # para medir tiempos de ejecución


# --- PARÁMETROS DE LA SIMULACIÓN (Paper Xi et al. 2005) ---
numero_agentes = 5000
dinero_base = 5e5      # M0: La base monetaria (dinero "real" del banco central)
coeficiente_reserva = 0.8   # R=0.8 significa que el banco guarda el 80% (20% de reserva fraccionaria)
# Con R=0.8, la deuda máxima total que puede haber es M0 * (1/R - 1) = M0 * 0.25

deuda_maxima_sistema = dinero_base * ((1.0/coeficiente_reserva) - 1.0)  # Límite de deuda total
# Para R=0.8: deuda_max = 5e5 * (1.25 - 1) = 5e5 * 0.25 = 1.25e5

# --- PARÁMETROS DE TIEMPO ---
# Usamos bastantes transacciones porque la convergencia es más lenta
transacciones_totales = 50_000_000  # 50 millones de transacciones


# --- FUNCIÓN DE SIMULACIÓN ---
@njit
def ejecutar_simulacion_reserva_fraccionaria(numero_agentes, dinero_base, deuda_maxima, n_pasos):
    """
    Simula el modelo de reserva fraccionaria.
    
    La clave de este modelo es que la deuda TOTAL del sistema está limitada,
    no la deuda individual de cada agente. Esto es lo que hace el banco
    solo puede prestar hasta que la deuda total alcance el límite.
    """
    # --- Inicialización ---
    # Empezamos con el dinero base repartido equitativamente (como en los modelos anteriores)
    dinero = np.full(numero_agentes, dinero_base / numero_agentes, dtype=np.float64)
    
    # Registramos la deuda total del sistema
    deuda_total_actual = 0.0
    
    # --- Bucle principal ---
    for i in range(n_pasos):
        # Elegimos pareja aleatoria (como siempre)
        pagador = np.random.randint(0, numero_agentes)
        receptor = np.random.randint(0, numero_agentes)
        while pagador == receptor:  # No pueden ser el mismo
            receptor = np.random.randint(0, numero_agentes)
        
        # --- Regla de intercambio (Regla 3: fracción del promedio del sistema) ---
        # Ojo! El dinero "circulante" es M0 + Deuda (la deuda crea dinero)
        dinero_total_circulante = dinero_base + deuda_total_actual
        promedio_sistema = dinero_total_circulante / numero_agentes
        
        v = np.random.rand()  # número aleatorio [0,1)
        delta_dinero = v * promedio_sistema  # cantidad a transferir
        
        # --- LÓGICA DEL BANCO (La parte nueva respecto al modelo de deuda fija) ---
        # Tenemos que calcular si esta transacción crearía más deuda de la permitida
        
        # Primero: ¿Cuánta deuda tiene cada uno ANTES de la transacción?
        deuda_pagador_antes = 0.0
        if dinero[pagador] < 0:
            deuda_pagador_antes = -dinero[pagador]  # deuda es valor positivo
            
        deuda_receptor_antes = 0.0
        if dinero[receptor] < 0:
            deuda_receptor_antes = -dinero[receptor]
        
        # Segundo: ¿Cómo quedarían DESPUÉS de la transacción?
        m_pagador_despues = dinero[pagador] - delta_dinero
        m_receptor_despues = dinero[receptor] + delta_dinero
        
        deuda_pagador_despues = 0.0
        if m_pagador_despues < 0:
            deuda_pagador_despues = -m_pagador_despues
            
        deuda_receptor_despues = 0.0
        if m_receptor_despues < 0:
            deuda_receptor_despues = -m_receptor_despues
        
        # Tercero: ¿Cuánto cambia la deuda total del sistema?
        cambio_deuda = (deuda_pagador_despues + deuda_receptor_despues) - (deuda_pagador_antes + deuda_receptor_antes)
        
        # --- RESTRICCIÓN DE RESERVA FRACCIONARIA ---
        # Solo aprobamos la transacción si la deuda total no supera el límite
        if (deuda_total_actual + cambio_deuda) <= deuda_maxima:
            dinero[pagador] = m_pagador_despues
            dinero[receptor] = m_receptor_despues
            deuda_total_actual += cambio_deuda
            # Si cambio_deuda > 0, el sistema se endeudó más (el banco "creó" dinero)
            # Si cambio_deuda < 0, el sistema pagó deuda (el dinero se "destruyó")
            
    return dinero


# --- EJECUCIÓN ---
print("--- Simulación de Reserva Fraccionaria (Xi et al. 2005) ---")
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
# Según la teoría, deberíamos obtener una distribución de Laplace asimétrica
# Es decir, dos exponenciales con temperaturas diferentes para m>0 y m<0

# Separamos los que tienen dinero positivo de los que tienen deuda
agentes_positivos = dinero_final[dinero_final > 0]
agentes_negativos = dinero_final[dinero_final < 0]

# La "temperatura" de cada grupo es su media (en valor absoluto para los negativos)
T_positiva = np.mean(agentes_positivos) if len(agentes_positivos) > 0 else 0
T_negativa = np.mean(np.abs(agentes_negativos)) if len(agentes_negativos) > 0 else 0

print(f"\n--- Resultados ---")
print(f"Agentes con dinero positivo: {len(agentes_positivos)} ({100*len(agentes_positivos)/numero_agentes:.1f}%)")
print(f"Agentes con deuda: {len(agentes_negativos)} ({100*len(agentes_negativos)/numero_agentes:.1f}%)")
print(f"Temperatura T+ (acreedores): {T_positiva:.2f}")
print(f"Temperatura T- (deudores): {T_negativa:.2f}")


# --- GRÁFICO 1: ESCALA LINEAL ---
plt.figure(1, figsize=(12, 7))

# Histograma de la simulación
alturas, bordes, _ = plt.hist(dinero_final, bins=150, density=True, 
                              color='royalblue', edgecolor='blue', alpha=0.7, 
                              label='Simulación')

# Curvas Teóricas (exponenciales con las T calculadas)
# Usamos la altura máxima para escalar las curvas teóricas (ajuste visual)
A = np.max(alturas)

# Para m > 0: P(m) = A * exp(-m/T+)
m_positivo = np.linspace(0, np.max(dinero_final), 200)
teoria_positiva = A * np.exp(-m_positivo / T_positiva)
plt.plot(m_positivo, teoria_positiva, 'r-', linewidth=2.5, 
         label=f'Teoría T+ = {T_positiva:.0f}')

# Para m < 0: P(m) = A * exp(+m/T-)  
m_negativo = np.linspace(np.min(dinero_final), 0, 200)
teoria_negativa = A * np.exp(m_negativo / T_negativa)
plt.plot(m_negativo, teoria_negativa, 'r--', linewidth=2.5, 
         label=f'Teoría T- = {T_negativa:.0f}')

plt.axvline(0, color='gray', linestyle=':', alpha=0.5)  # línea vertical en m=0
plt.title(f'Distribución con Reserva Fraccionaria (R={coeficiente_reserva}) - Escala Lineal - Regla 3 de intercambio')
plt.xlabel('Dinero (m)')
plt.ylabel('Densidad de Probabilidad P(m)')
plt.legend()
plt.grid(True, alpha=0.3)

# Cuadro de parámetros
texto_parametros = (
    f"Parámetros de Simulación\n"
    f"Nº agentes: {numero_agentes:,}\n"
    f"Dinero Base M0: {dinero_base:,.0f}\n"
    f"Coef. Reserva R: {coeficiente_reserva}\n"
    f"Deuda Máx. Sistema: {deuda_maxima_sistema:,.0f}\n"
    f"Transacciones: {transacciones_totales:,}"
)
plt.text(0.98, 0.98, texto_parametros,
         transform=plt.gca().transAxes,
         fontsize=9,
         verticalalignment='top',
         horizontalalignment='right',
         bbox=dict(boxstyle='square,pad=0.5', facecolor='lightgrey', alpha=0.5, edgecolor='black'))

plt.tight_layout()
#plt.savefig('../../../results/plots/fractional_reserve_model/fractional_reserve_lineal.pdf')
plt.show()


# --- GRÁFICO 2: ESCALA SEMI-LOGARÍTMICA 
# Este gráfico es muy importante porque si es una Laplace, debería verse como una V invertida
plt.figure(2, figsize=(12, 7))

# Centros de los bins para plotear puntos, como haciamos en los scripts anteriores
centros_bins = (bordes[:-1] + bordes[1:]) / 2
indices_validos = alturas > 0  # Solo ploteamos donde hay datos (para evitar log(0))

plt.plot(centros_bins[indices_validos], alturas[indices_validos], 'bo', markersize=3, 
         label='Datos Simulación')
plt.plot(m_positivo, teoria_positiva, 'r-', linewidth=2.5, label=f'Ajuste T+ = {T_positiva:.0f}')
plt.plot(m_negativo, teoria_negativa, 'r--', linewidth=2.5, label=f'Ajuste T- = {T_negativa:.0f}')

plt.yscale('log')
plt.axvline(0, color='gray', linestyle=':', alpha=0.5)
plt.title(f'Comprobación Exponencial (Semi-Log) - R={coeficiente_reserva}')
plt.xlabel('Dinero (m)')
plt.ylabel('Log P(m)')
plt.legend()
plt.grid(True, which="both", linestyle='--', alpha=0.3)
plt.ylim(bottom=1e-5)  # cortar el ruido de abajo

plt.tight_layout()
#plt.savefig('../../../results/plots/fractional_reserve_model/fractional_reserve_log.pdf')
plt.show()

#print("\n--- Gráficos guardados en results/plots/fractional_reserve_model/ ---")
