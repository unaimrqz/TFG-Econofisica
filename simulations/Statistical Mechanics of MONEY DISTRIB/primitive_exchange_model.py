import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import time

# --- PARÁMETROS DE LA SIMULACIÓN (TUS PARÁMETROS) ---
numero_agentes = 5000
dinero_total = 5e5 
delta_m = 1

# --- PARÁMETROS DE MUESTREO (TUS PARÁMETROS) ---
transacciones_termalizacion = 2_000_000_000 
n_muestras = 1000
pasos_entre_muestras = 1000
transacciones_totales = transacciones_termalizacion + (n_muestras * pasos_entre_muestras)

# --- MODELO TEÓRICO ---
def funcion_boltzmann(m, temperatura_monetaria):
    """Función exponencial de Boltzmann-Gibbs (P(m) = (1/T) * exp(-m/T))."""
    return (1 / temperatura_monetaria) * np.exp(-m / temperatura_monetaria)

# --- SIMULACIÓN OPTIMIZADA CON PROMEDIADO ---
@njit
def ejecutar_simulacion_con_promedio(
    numero_agentes, dinero_total, delta_dinero,
    transacciones_totales, trans_termalizacion, pasos_entre_muestras, n_muestras
):
    # --- Inicialización del sistema ---
    dinero = np.full(numero_agentes, dinero_total / numero_agentes, dtype=np.float64)
    
    # --- Preparación para el promediado ---
    dinero_maximo_esperado = (dinero_total / numero_agentes) * 8
    numero_de_bins = 100
    bordes_bins = np.linspace(0, dinero_maximo_esperado, numero_de_bins + 1)
    
    almacen_de_histogramas = np.zeros((n_muestras, numero_de_bins), dtype=np.float64)
    muestras_guardadas = 0

    # --- Bucle principal de la simulación ---
    for i in range(transacciones_totales):
        # Lógica de la transacción
        idx1, idx2 = np.random.randint(0, numero_agentes), np.random.randint(0, numero_agentes)
        while idx1 == idx2:
            idx2 = np.random.randint(0, numero_agentes)
        pagador, receptor = idx1, idx2
        if dinero[pagador] >= delta_dinero:
            dinero[pagador] -= delta_dinero
            dinero[receptor] += delta_dinero

        # --- LÓGICA DE MUESTREO (INTUITIVA) ---
        if i >= trans_termalizacion and (i - trans_termalizacion) % pasos_entre_muestras == 0:
            alturas_actuales, _ = np.histogram(dinero, bins=bordes_bins)
            if muestras_guardadas < n_muestras:
                almacen_de_histogramas[muestras_guardadas] = alturas_actuales
                muestras_guardadas += 1
            
    return almacen_de_histogramas, bordes_bins

# --- EJECUCIÓN ---
print("--- Simulación con Promedio Temporal (Tus Parámetros) ---")
print(f"Agentes: {numero_agentes}, Dinero Total: {dinero_total}, Δm: {delta_m}")
print(f"Transacciones termalización: {transacciones_termalizacion}")
print(f"Muestras: {n_muestras} cada {pasos_entre_muestras} pasos")

start_time = time.time()

todos_los_histogramas, bordes_barras = ejecutar_simulacion_con_promedio(
    numero_agentes, dinero_total, delta_m,
    transacciones_totales, transacciones_termalizacion, pasos_entre_muestras, n_muestras
)

end_time = time.time()
print(f"Simulación completada en {end_time - start_time:.2f} segundos.")

# --- ANÁLISIS Y NORMALIZACIÓN ---
conteos_promediados = np.mean(todos_los_histogramas, axis=0)
ancho_barra = bordes_barras[1] - bordes_barras[0]
densidad_probabilidad = conteos_promediados / (numero_agentes * ancho_barra)

# --- GRÁFICOS ---
temperatura_teorica = dinero_total / numero_agentes
centros_barras = (bordes_barras[:-1] + bordes_barras[1:]) / 2

# --- GRÁFICO 1: Histograma Lineal ---
plt.figure(1, figsize=(12, 7))
plt.bar(centros_barras, densidad_probabilidad, width=ancho_barra, edgecolor='blue', facecolor='royalblue', alpha=0.8, label='Simulación Promediada')
valores_m_para_grafico = np.linspace(0, np.max(bordes_barras), 1000)
plt.plot(valores_m_para_grafico, funcion_boltzmann(valores_m_para_grafico, temperatura_teorica), 'r-', linewidth=2.5, label=f'Modelo Teórico (T={temperatura_teorica:.2f})')
plt.title('Distribución Promediada (Escala Lineal)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# --- GRÁFICO 2: Comprobación Semi-Log ---
plt.figure(2, figsize=(12, 7))
indices_validos = densidad_probabilidad > 0
plt.plot(centros_barras[indices_validos], densidad_probabilidad[indices_validos], 'bo', label='Datos Simulados (Promediados)')
plt.plot(valores_m_para_grafico, funcion_boltzmann(valores_m_para_grafico, temperatura_teorica), 'r-', linewidth=2.5, label=f'Ajuste Lineal Teórico')
plt.yscale('log')
plt.title('Comprobación Semi-Log de la Distribución Promediada')
plt.legend()
plt.grid(True, which='both', linestyle='--', alpha=0.3)
plt.show()