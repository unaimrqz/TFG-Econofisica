# multiplicative_model_comparacion_alpha.py
# Comparación de la distribución de dinero para diferentes valores de alpha en el modelo multiplicativo simple

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import time

# --- PARÁMETROS ---
numero_agentes = 5000 # Aumento N para que los histogramas salgan más suaves 
dinero_total = 5e6    # Aumento M proporcionalmente para mantener T=1000
temperatura_teorica = dinero_total / numero_agentes

# Alphas a comparar (incluyo 0.5 porque es el caso especial que devuelve la exponencial)
alphas_a_probar = [0.1, 0.33, 0.5, 0.7] 

# "Tiempos"
transacciones_equilibrio = 5_000_000 
n_muestras = 1000
pasos_entre_muestras = 1000
transacciones_totales = transacciones_equilibrio + (n_muestras * pasos_entre_muestras)

# --- FUNCIÓN DE BOLTZMANN (REFERENCIA) ---
def funcion_boltzmann(m, T):
    return (1 / T) * np.exp(-m / T)

# --- SIMULACIÓN ---
@njit
def ejecutar_simulacion_multiplicativa(
    n_agentes, dinero_total, transacciones_totales, 
    trans_termalizacion, pasos_entre_muestras, n_muestras, 
    alpha
):
    dinero = np.full(n_agentes, dinero_total / n_agentes, dtype=np.float64)
    
    # Para almacenar todos los datos del promediado final
    # En lugar de sumar histogramas, guardamos una muestra representativa grande
    # para hacer el histograma final con matplotlib directamente.
    # Guardaremos la última 'foto' acumulada de muchos pasos para simplificar la memoria
    # o mejor, hacemos el promediado clásico de bins.
    
    dinero_max = (dinero_total / n_agentes) * 10 
    n_bins = 300
    bordes = np.linspace(0, dinero_max, n_bins + 1)
    histograma_acumulado = np.zeros(n_bins, dtype=np.float64)
    muestras = 0

    for i in range(transacciones_totales):
        idx1, idx2 = np.random.randint(0, n_agentes), np.random.randint(0, n_agentes)
        while idx1 == idx2: idx2 = np.random.randint(0, n_agentes)
        pagador, receptor = idx1, idx2

        delta = alpha * dinero[pagador]
        dinero[pagador] -= delta
        dinero[receptor] += delta

        if i >= trans_termalizacion and (i - trans_termalizacion) % pasos_entre_muestras == 0:
            h, _ = np.histogram(dinero, bins=bordes)
            histograma_acumulado += h
            muestras += 1

    return histograma_acumulado, bordes, muestras

# --- EJECUCIÓN Y GRÁFICO ---
print("--- Comparación de alphas (Histogramas) ---")
plt.figure(figsize=(12, 8))

colores = ['green', 'blue', 'orange', 'red']  # Un color para cada alpha

for i, alpha_val in enumerate(alphas_a_probar):
    print(f"Simulando Alpha = {alpha_val}...")
    hist_acum, bordes, n_m = ejecutar_simulacion_multiplicativa(
        numero_agentes, dinero_total, transacciones_totales,
        transacciones_equilibrio, pasos_entre_muestras, n_muestras, alpha_val
    )
    
    # Normalización
    centros = (bordes[:-1] + bordes[1:]) / 2
    ancho = bordes[1] - bordes[0]
    probabilidad = hist_acum / (numero_agentes * n_m * ancho)
    
    # DIBUJO DEL HISTOGRAMA más bonito (propuesto por IA)
    # Usamos 'histtype=step' manual con plot para tener control total
    # Otra forma es plt.stairs que es la forma moderna de matplotlib para datos ya bineados.
    
    
    plt.step(centros, probabilidad, where='mid', linewidth=2.5, color=colores[i], label=f'Simulación (α={alpha_val})')
    # Alternativa visual: rellenar ligeramente bajo la curva
    plt.fill_between(centros, probabilidad, step='mid', color=colores[i], alpha=0.1)


# Curva teórica de Boltzmann-Gibbs como referencia
x = np.linspace(0, 6000, 1000)
y = funcion_boltzmann(x, temperatura_teorica)
plt.plot(x, y, 'k--', linewidth=2, label='Boltzmann-Gibbs (Ref)')

plt.title('Efecto de la Regla Multiplicativa en la Distribución de Dinero', fontsize=16)
plt.xlabel('Dinero (m)', fontsize=14)
plt.ylabel('Densidad de Probabilidad P(m)', fontsize=14)
plt.xlim(0, 6000)
plt.ylim(0, 0.0015)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)

plt.tight_layout()
#plt.savefig('../../../results/plots/multiplicative_model/multiplicative_model_comparacion_alpha.pdf')
plt.show()

#print("--- Gráfico guardado en results/plots/multiplicative_model/ ---")