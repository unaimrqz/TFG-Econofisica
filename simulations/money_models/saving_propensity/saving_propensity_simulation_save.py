# saving_propensity_simulation_save.py
# Simulación del modelo de Chakraborti (Propensión al Ahorro)
# Versión para GUARDAR PDF (sin mostrar en pantalla)

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import time
import os
from scipy.stats import gamma 

# --- PARÁMETROS DE LA SIMULACIÓN ---
numero_agentes = 1000
dinero_total = 1e6  # Media de 1000 por agente
dinero_inicial = dinero_total / numero_agentes

# --- PARÁMETROS DE MUESTREO ---
transacciones_equilibrio = 5_000_000 
n_muestras = 5000
pasos_entre_muestras = 1000
transacciones_totales = transacciones_equilibrio + (n_muestras * pasos_entre_muestras)

# --- FUNCIÓN DE SIMULACIÓN (Numba) ---
@njit
def ejecutar_simulacion_chakraborti(
    n_agentes, d_total, trans_totales, trans_eq, pasos_muestreo, num_muestras, 
    lambda_fijo, es_distribuido, n_bins, max_rango
):
    # --- Inicialización ---
    dinero = np.full(n_agentes, d_total / n_agentes, dtype=np.float64)
    
    # Definimos las lambdas (ahorro)
    if es_distribuido: 
        # Caso Heterogéneo: Cada agente tiene su propia lambda aleatoria
        lambdas = np.random.uniform(0.0, 1.0, n_agentes)
    else:
        # Caso Homogéneo: Todos tienen la misma lambda
        lambdas = np.full(n_agentes, lambda_fijo, dtype=np.float64)

    # --- Preparación de histogramas ---
    bordes_bins = np.linspace(0, max_rango, n_bins + 1)
    almacen_histogramas = np.zeros((num_muestras, n_bins), dtype=np.float64)
    muestras_guardadas = 0

    # --- Bucle de Transacciones ---
    for t in range(trans_totales):
        # Elegimos par de agentes
        i = np.random.randint(0, n_agentes)
        j = np.random.randint(0, n_agentes)
        while i == j:
            j = np.random.randint(0, n_agentes)
            
        # Regla de Intercambio con Ahorro
        m_i = dinero[i]
        m_j = dinero[j]
        l_i = lambdas[i]
        l_j = lambdas[j]
        
        # Dinero disponible para intercambio (lo que no se ahorra)
        bote = (1 - l_i) * m_i + (1 - l_j) * m_j
        
        # Reparto aleatorio del bote
        epsilon = np.random.rand()
        
        # Actualización de riquezas
        dinero[i] = l_i * m_i + epsilon * bote
        dinero[j] = l_j * m_j + (1 - epsilon) * bote
        
        # --- Toma de Muestras ---
        if t >= trans_eq and (t - trans_eq) % pasos_muestreo == 0:
            if muestras_guardadas < num_muestras:
                hist, _ = np.histogram(dinero, bins=bordes_bins)
                almacen_histogramas[muestras_guardadas] = hist
                muestras_guardadas += 1
                
    return almacen_histogramas, bordes_bins, dinero

# --- FUNCIÓN PARA GRAFICAR Y GUARDAR ---
def graficar_resultados(hist_matrix, bordes, dinero_final, lambda_val, es_distribuido, output_folder):
    
    # Procesamiento de datos promediados
    conteo_medio = np.mean(hist_matrix, axis=0)
    ancho_bin = bordes[1] - bordes[0]
    pdf_simulada = conteo_medio / (numero_agentes * ancho_bin)
    centros_bins = (bordes[:-1] + bordes[1:]) / 2
    
    # Información para el gráfico
    tipo_lambda = "Heterogéneo U[0,1]" if es_distribuido else rf"Fijo $\lambda={lambda_val}$"
    texto_info = ( 
        f"Parámetros de Simulación\n" 
        f"Nºagentes: {numero_agentes:,}\n" 
        f"Dinero Total: {dinero_total:,}\n" 
        f"Ahorro: {tipo_lambda}\n" 
        f"Transacciones eq: {transacciones_equilibrio:,}\n" 
        f"Muestras: {n_muestras:,}\n")

    # --- GRÁFICO 1: ESCALA LINEAL (Histograma) ---
    plt.figure(figsize=(12, 7))
    
    # Usamos barras para que se vea bien el histograma
    plt.bar(centros_bins, pdf_simulada, width=ancho_bin, edgecolor='blue', facecolor='royalblue', alpha=0.6, label='Simulación Promediada')
    
    # Ajuste Teórico (Solo para caso Homogéneo -> Gamma)
    if not es_distribuido:
        media_sim = np.mean(dinero_final)
        
        # Parámetros Teóricos (Patriarca et al.)
        # k = (1 + 2*lambda) / (1 - lambda)
        # theta = <m> / k
        if lambda_val < 1.0:
            k_teo = (1 + 2 * lambda_val) / (1 - lambda_val)
            theta_teo = (dinero_total / numero_agentes) / k_teo
        else:
            k_teo = 1.0 # Fallback
            theta_teo = (dinero_total / numero_agentes)

        x_teorico = np.linspace(0, bordes[-1], 2000)
        y_teorico_exacto = gamma.pdf(x_teorico, a=k_teo, scale=theta_teo)

        plt.plot(x_teorico, y_teorico_exacto, 'r--', linewidth=2.5, label=f'Teórica (k={k_teo:.2f})')
        
        # Limitamos la vista para ver el cuerpo principal
        plt.xlim(0, max(media_sim * 4, 100)) 
    else:
        # Para el caso Pareto, hacemos zoom en la zona donde está la mayoría
        # Aunque la cola es larga, el histograma lineal solo se aprecia en el inicio
        plt.xlim(0, 5000) 
    
    plt.title(rf'Distribución de Dinero - Modelo Chakraborti ({tipo_lambda})')
    plt.xlabel('Dinero (m)')
    plt.ylabel('Densidad de Probabilidad P(m)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Recuadro de información
    plt.text(0.98, 0.98, texto_info, transform=plt.gca().transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='square,pad=0.5', facecolor='lightgrey', alpha=0.5, edgecolor='black'))
    
    # GUARDAR PDF
    if es_distribuido:
        filename = os.path.join(output_folder, "chakraborti_hetero_pareto_linear.pdf")
    else:
        filename = os.path.join(output_folder, f"chakraborti_linear_{lambda_val}.pdf")
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Guardado: {filename}")
    plt.close()
    
    # --- GRÁFICO 2: ESCALA LOG-LOG ---
    plt.figure(figsize=(12, 7))
    
    mask = pdf_simulada > 0
    
    # Puntos para los datos simulados
    plt.loglog(centros_bins[mask], pdf_simulada[mask], 'bo', markersize=5, label='Datos Simulados')
    
    if es_distribuido:
        # Guía visual para la Ley de Potencias (Pareto m^-2)
        # Tomamos un punto de referencia en la cola para ajustar la altura de la recta
        x_tail = centros_bins[mask][-20:] 
        if len(x_tail) > 0:
            ref_idx = len(x_tail) // 2
            x_ref = x_tail[ref_idx]
            y_ref = pdf_simulada[mask][-20:][ref_idx]
            C = y_ref * (x_ref**2)
            
            x_guide = np.logspace(np.log10(min(centros_bins[mask])), np.log10(max(centros_bins[mask])), 100)
            y_guide = C * x_guide**(-2)
            plt.plot(x_guide, y_guide, 'k--', linewidth=2, label=r'Ley de Potencias $m^{-2}$')
            
    else:
        plt.plot(x_teorico, y_teorico_exacto, 'r--', linewidth=2, label='Teórica')

    plt.title(rf'Distribución Log-Log - Modelo Chakraborti ({tipo_lambda})')
    plt.xlabel('Dinero (m)')
    plt.ylabel('P(m)')
    plt.legend()
    plt.grid(True, which="both", linestyle='--', alpha=0.3)
    plt.ylim(bottom=1e-6) 
    
    # Recuadro de información
    plt.text(0.98, 0.98, texto_info, transform=plt.gca().transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='square,pad=0.5', facecolor='lightgrey', alpha=0.5, edgecolor='black'))

    # GUARDAR PDF
    if es_distribuido:
        filename = os.path.join(output_folder, "chakraborti_hetero_pareto_loglog.pdf")
    else:
        filename = os.path.join(output_folder, f"chakraborti_loglog_{lambda_val}.pdf")
        
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Guardado: {filename}")
    plt.close()
    
    return centros_bins, pdf_simulada

# --- EJECUCIÓN PRINCIPAL ---
output_dir = os.path.join("results", "plots", "saving_propensity")
os.makedirs(output_dir, exist_ok=True)

print("--- Iniciando Simulaciones Chakraborti (MODO GUARDADO PDF) ---")

# 1. CASO HETEROGÉNEO (PARETO)
print("Ejecutando Caso Heterogéneo (Pareto)...")
start_time = time.time()
bins_het, pdf_het = graficar_resultados(
    *ejecutar_simulacion_chakraborti(
        numero_agentes, dinero_total, transacciones_totales, transacciones_equilibrio, 
        pasos_entre_muestras, n_muestras, 0, True, 
        n_bins=2000, max_rango=100000 
    ),
    0, True, output_dir
)
print(f"Tiempo: {time.time() - start_time:.2f}s")

# 2. CASOS HOMOGÉNEOS (GAMMA)
lambdas_a_probar = [0.0, 0.3, 0.6, 0.9]
resultados_homogeneos = {}

for l_val in lambdas_a_probar:
    print(f"Ejecutando Caso Homogéneo Lambda={l_val}...")
    start_time = time.time()
    b, p = graficar_resultados(
        *ejecutar_simulacion_chakraborti(
            numero_agentes, dinero_total, transacciones_totales, transacciones_equilibrio, 
            pasos_entre_muestras, n_muestras, l_val, False,
            n_bins=100, max_rango=5000 
        ),
        l_val, False, output_dir
    )
    resultados_homogeneos[l_val] = (b, p)
    print(f"Tiempo: {time.time() - start_time:.2f}s")

print("Todas las simulaciones finalizadas y PDFs guardados.")