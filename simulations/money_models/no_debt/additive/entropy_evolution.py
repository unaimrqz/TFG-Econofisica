# entropy_evolution.py
# Simulación de la evolución de la entropía en un modelo simple de distribución de dinero

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import time

# --- PARÁMETROS DE LA SIMULACIÓN ---
N = 500
M = 5e5
tmax = 2000
puntos = 1000

# --- FUNCIÓN DE SIMULACIÓN ---
@njit
def entropia_evol(N, M, tmax, puntos, rule):
    
    # Variables internas:
    transacciones = tmax   # EN EL PAPER DEFINIERON EL TIEMPO DE LA FORMA MÁS SIMPLE POSIBLE (tmax = número de transacciones)
                           # DE ESTA FORMA SÍ COINCIDE LA FIGURA CON LA DEL PAPER!!
    pasos = transacciones/puntos #Longitud de cada paso para muestrear la entropía
    

    # Inicialización del sistema:
    dinero=np.full(N, M / N, dtype=np.float64)

    # Rangos para el muestreo:
    dinero_maximo_esperado = (M / N) * 6
    numero_de_bins = 200  # Es en gran medida responsable del valor de saturación de la entropía
    bordes_bins = np.linspace(0, dinero_maximo_esperado, numero_de_bins + 1)

    almacen_entropia = np.zeros(puntos, dtype=np.float64)
    muestra_actual = 0

    # Bucle principal de la simulación:
    for i in range(transacciones):
        idx1, idx2 = np.random.randint(0, N), np.random.randint(0, N)
        while idx1 == idx2:
            idx2 = np.random.randint(0, N)
        pagador, receptor = idx1, idx2

        #Selección de regla:
        if rule == 1:
            delta_dinero = 1

        elif rule == 2:
            v=np.random.rand()  
            delta_dinero = v * (dinero[pagador] + dinero[receptor])/2

        elif rule == 3:
            v=np.random.rand()
            delta_dinero = v * M / N
                    
        if dinero[pagador] >= delta_dinero:
            dinero[pagador] -= delta_dinero
            dinero[receptor] += delta_dinero

        if (i+1) % pasos == 0:  # Volvemos a usar % para mirar el resto y así ir cogiendo muestras cada cierto número de pasos
            alturas_actuales, _ = np.histogram(dinero, bins=bordes_bins)
            P = alturas_actuales / N 
            P_validas= P[P > 0] #Reduce el tamaño pero no afecta al cálculo de la entropía
            S = -np.sum(P_validas * np.log(P_validas)) # Definición Entropía 
            almacen_entropia[muestra_actual] = S
            muestra_actual += 1

    return almacen_entropia

# --- EJECUCIÓN 1: Misma escala para todas las curvas ---
print("--- Gráfico 1: Comparación en misma escala temporal ---\n")

plt.figure(1, figsize=(14,8))
ejex = np.linspace(0, tmax, puntos)

for regla in [1, 2, 3]:
    start_time = time.time()
    entropia= entropia_evol(N, M, tmax, puntos, regla)
    duración = time.time() - start_time
    print(f"Regla {regla} completada en {duración:.2f} segundos.")

    plt.plot(ejex, entropia, label=f'Regla {regla}')

# Configuración del gráfico
plt.title('Evolución de la Entropía para Diferentes Reglas de Transacción', fontsize=18)
plt.xlabel('Tiempo', fontsize=14)
plt.ylabel('Entropía', fontsize=14)
plt.legend(title='Regla de transacción', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)

plt.show()


# --- EJECUCIÓN 2: Replica de la figura 2 del paper
print("\n--- Gráfico 2: Réplica de la figura 2 del paper ---\n")
plt.figure(2, figsize=(14,8))
plt.plot(ejex, entropia, color='black', label='Regla 3') # Usamos la última entropía calculada (regla 3)

factor_escala= 500
tmax_rule1= tmax*factor_escala
entropia_rule1= entropia_evol(N, M, tmax_rule1, puntos, 1)

plt.plot(ejex, entropia_rule1, color='blue', label='Regla 1 (escalada)')

# Configuración del gráfico
plt.title('Réplica de la Figura 2 EPJB (2000), pág 725', fontsize=18)
plt.xlabel('Tiempo, t', fontsize=14)
plt.ylabel('Entropía, S', fontsize=14)
plt.legend(title='Regla de transacción', fontsize=12)
plt.xlim(0, tmax)
plt.ylim(0, 4.5)
plt.grid(False)
plt.text(0.95, 0.05, 
        'La escala de tiempo de la\n' \
        'curva azul (Regla 1) es\n' \
        '500 veces mayor', transform=plt.gca().transAxes,
         fontsize=12, verticalalignment='bottom', horizontalalignment='right')

plt.show()