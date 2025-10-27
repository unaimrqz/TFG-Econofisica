import numpy as np
import matplotlib.pyplot as plt
from numba import njit  # para acelerar el bucle.
import time #para medir tiempo de ejecución

# --- PARÁMETROS DE LA SIMULACIÓN ---
# He estado haciendo pruebas para replicar la Fig. 1 del paper.
# Con numero_agentes=500 y delta_m=1, me salía algo que no convergía bien.
# Habria que reducir el dinero inicial o aumentar las transacciones para mejorar la convergencia.

# numero_agentes = 500 #Mantengo N=500 del paper.
numero_agentes = 500 #Disminuimos temp monetaria para mejorar convergencia en menos exchanges.
dinero_total = 5e5 # Mantengo el M del paper. 

transacciones_totales = 200_000_000 # Un número grande para asegurar que llega al equilibrio.
# En el paper no dice el numero de transacciones, dice time=4e5, 
# pero con N*time=2e8 iteraciones y N=500 NO CONVERGE

delta_m = 1  # Mantengo delta_m=1$ del paper.

# --- MODELO TEÓRICO ---
def funcion_boltzmann(m, temperatura_monetaria):
    """Función exponencial de Boltzmann-Gibbs (P(m) = (1/T) * exp(-m/T))."""
    return (1 / temperatura_monetaria) * np.exp(-m / temperatura_monetaria)

# --- SIMULACIÓN ---
@njit # Compila la función en código máquina para acelerar el bucle for (útil para muchas iteraciones!).
def ejecutar_simulacion(numero_agentes, transacciones_totales, dinero_total, delta_dinero):
    dinero_inicial = dinero_total / numero_agentes
    dinero = np.full(numero_agentes, dinero_inicial)
    for _ in range(transacciones_totales):
        idx1 = np.random.randint(0, numero_agentes)
        idx2 = np.random.randint(0, numero_agentes)
        while idx1 == idx2:
            idx2 = np.random.randint(0, numero_agentes)
        
        pagador, receptor = idx1, idx2

        if dinero[pagador] >= delta_dinero:
            dinero[pagador] -= delta_dinero
            dinero[receptor] += delta_dinero
    return dinero

# --- EJECUCIÓN ---
print("--- Simulación Iniciada ---")
start_time = time.time()
dinero_final = ejecutar_simulacion(numero_agentes, transacciones_totales, dinero_total, delta_m)
print("Simulación completada.")
end_time = time.time()
print(f"Tiempo de ejecución: {end_time - start_time:.2f} segundos")

# --- ANÁLISIS Y GRÁFICO ---
temperatura_monetaria = np.mean(dinero_final)

# --- GRÁFICO 1: Histograma en Escala Lineal ---
plt.figure(1, figsize=(12, 7)) # Crea la Figura 1


# Buscando cómo hacer el gráfico semi-log como en el paper, con ayuda de IA vi que 'plt.hist' puede devolver los datos que calcula.
# La función me devuelve arrays con: 1) las alturas, 2) los bordes de las barras, y 3) otra cosa que no necesito (de ahí el '_').
alturas_barras, bordes_barras, _ = plt.hist(dinero_final, bins=100, density=True, color='blue', histtype='step', linewidth=2, label='Simulación')
#print(sum(alturas_barras))

valores_m_para_grafico = np.linspace(0, np.max(dinero_final), 1000)
plt.plot(valores_m_para_grafico, funcion_boltzmann(valores_m_para_grafico, temperatura_monetaria), 'r-', linewidth=2, label=f'Modelo teórico (T={temperatura_monetaria:.2f})')

# --- Cuadro de texto con los parámetros ---

texto_parametros = (
    f'Parámetros:\n'
    f'Nº agentes = {numero_agentes}\n'
    f'Dinero total = {dinero_total:,.0f}\n'
    f'Transacciones = {transacciones_totales:,}\n'
    f'Δm = {delta_m}'
)
# (:,) hace más legible los números grandes

# Usamos plt.text() para poner el texto en el gráfico.
plt.text(
    0.95, 0.95,           # Coordenadas X, Y (esquina superior derecha)
    texto_parametros,     # El texto que hemos preparado
    transform=plt.gca().transAxes, # Get Current Axes, así es más fácil, con coord. rel.
    fontsize=10,          
    verticalalignment='top',   
    horizontalalignment='right', 
    # Para decorar el cuadro de texto:
    bbox=dict(boxstyle='square,pad=0.5', facecolor='aliceblue', alpha=0.9)
)



plt.title('Distribución de Dinero (Escala Lineal)')
plt.xlabel('Dinero (m)')
plt.ylabel('Densidad de Probabilidad P(m)')
plt.legend()
plt.grid(True, alpha=0.3)


# # --- GRÁFICO 2: Comprobación en Escala Semi-Logarítmica ---
# plt.figure(2, figsize=(12, 7)) # Crea la Figura 2, como en Matlab

# # Calculo los centros de las barras usando el slicing, similar a matlab
# centros_barras = (bordes_barras[:-1] + bordes_barras[1:]) / 2

# # Filtrar puntos donde log diverge! (alturas_barras > 0)
# indices_validos = alturas_barras > 0

# # Dibujo puntos de la simulación
# plt.plot(centros_barras[indices_validos], alturas_barras[indices_validos], 'bo', label='Datos de la Simulación')

# # Dibujo curva teórica
# plt.plot(valores_m_para_grafico, funcion_boltzmann(valores_m_para_grafico, temperatura_monetaria), 'r-', linewidth=2, label=f'Ajuste lineal (T={temperatura_monetaria:.2f})')

# plt.yscale('log') # Eje Y en escala logarítmica

# plt.title('Comprobación de la Distribución Exponencial (Escala Semi-Log)')
# plt.xlabel('Dinero (m)')
# plt.ylabel('Log( P(m) )')
# plt.legend()
# plt.grid(True, which='both', linestyle='--', alpha=0.3)


# Mostramos todas las figuras que se han creado
plt.show()