"""Script analitico de CCDF (Distribución Acumulada Complementaria) con Bins Logarítmicos."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import utils.figure_style as fs
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
    import utils.figure_style as fs

# --- RUTAS ---
CARPETA_ACTUAL = Path(__file__).resolve().parent
RAIZ_PROYECTO = CARPETA_ACTUAL.parent
CSV_PATH = RAIZ_PROYECTO / "results" / "data" / "MicrodatosBE" / "databol1.csv"

# --- CONSTANTES ---
NUM_BINS = 65
MIN_WEALTH_K = 1.0        # 1.0 miles de euros (1,000 euros). Empieza el eje X en 10^0
UMBRAL_COLA_MIN = 1000.0  # Empezamos el ajuste Pareto en 1 Millón de euros (10^3 k€)
UMBRAL_COLA_MAX = 40000.0 # Cortamos el ajuste antes del ruido de ultra-ricos

def main():
    print("Cargando microdatos para CCDF con Bins (Escala 10^1 a 10^3)...")
    df = pd.read_csv(CSV_PATH, sep=";", decimal=".")

    # Convertimos a numerico y dividimos por 1000 para trabajar en k€
    riqueza = pd.to_numeric(df["riquezanet"], errors="coerce") / 1000.0
    pesos = pd.to_numeric(df["facine3"], errors="coerce")

    # Filtramos la poblacion valida (a partir de 1k€). 
    # ¡CUIDADO FISICO! Nunca debemos cortar el maximo aqui (eliminado el <= MAX). 
    # Si excluimos a los ricos ANTES del histograma, la curva de probabilidad "cae al vacio" artificialmente.
    mask = (riqueza >= MIN_WEALTH_K) & (pesos > 0) & riqueza.notna() & pesos.notna()
    w_array = riqueza.loc[mask].to_numpy(dtype=float)
    p_array = pesos.loc[mask].to_numpy(dtype=float)

    # --- HISTOGRAMADO LOGARITMICO ---
    val_max = np.max(w_array)
    bordes = np.logspace(np.log10(MIN_WEALTH_K), np.log10(val_max), NUM_BINS)

    # El histograma agrupa la masa poblacional (pesos) en nuestras cajas.
    frecuencia, bordes_return = np.histogram(w_array, bins=bordes, weights=p_array)
    centros = np.sqrt(bordes_return[:-1] * bordes_return[1:])

    poblacion_total = np.sum(p_array)
    
    # Probabilidad puntual de cada caja (frecuencia / total). ¡No dividimos por anchura!
    # En la densidad (PDF) si dividiamos por anchura. Para la acumulativa (CCDF) solo sumamos masas puras.
    probabilidades = frecuencia / poblacion_total

    # np.cumsum(): Suma de izquierda a derecha.
    prob_inferior = np.cumsum(probabilidades)
    
    # CCDF P(W>w) es el complementario de la probabilidad inferior.
    ccdf = 1.0 - prob_inferior

    # Purgamos valores donde la probabilidad de ser mas rico llega a cero absoluto 
    # (porque el logaritmo de cero no computa visualmente).
    mask_valida = ccdf > 0
    w_plot = centros[mask_valida]
    c_plot = ccdf[mask_valida]

    # --- LEY DE COLA (PARETO) ---
    # Cogemos la zona intermedia de la cola que forma una linea recta visualmente clara.
    # Excluimos los puntos extremos finales que caen por ruido estadistico de la muestra.
    mascara_ajuste = (w_plot >= UMBRAL_COLA_MIN) & (w_plot <= UMBRAL_COLA_MAX)
    w_ajuste = w_plot[mascara_ajuste]
    c_ajuste = c_plot[mascara_ajuste]

    if len(w_ajuste) > 1:
        x_log = np.log10(w_ajuste)
        y_log = np.log10(c_ajuste)
        
        # Ajustamos recta de pendiente m
        m, n = np.polyfit(x_log, y_log, deg=1)
        alpha = -float(m)
        
        # Calculamos la linea teorica para trazarla alargada hasta el final
        mascara_cola_visible = w_plot >= UMBRAL_COLA_MIN
        w_cola_visible = w_plot[mascara_cola_visible]
        c_cola_ajuste = 10.0 ** (n - alpha * np.log10(w_cola_visible)) 
    else:
        alpha = 0
        w_cola_visible = np.array([])
        c_cola_ajuste = np.array([])

    # --- PLOTEO ORIENTADO A OBJETOS ---
    fig, ax = fs.make_figure(size="single", font_scale=1.4)
    
    # Para replicar el eje Y del Paper del IRS (EEUU), lo multiplicamos por 100 
    # para presentarlo como Porcentaje Acumulado (100% -> 0.1%).
    c_plot_porcentaje = c_plot * 100.0

    # Datos empíricos en base logaritmica
    ax.loglog(
        w_plot, 
        c_plot_porcentaje,
        color=fs.COLORS["blue"],  # Volvemos a azul (emulando los puntos del paper IRS)
        linestyle="None",
        marker="o",               # Circulos en lugar de triangulos
        markersize=3.8,
        alpha=0.85,
        label="CCDF España (Bins Logarítmicos)"
    )

    # Linea teorica de Pareto
    if len(w_ajuste) > 1:
        c_cola_ajuste_porcentaje = c_cola_ajuste * 100.0
        ax.loglog(
            w_cola_visible,
            c_cola_ajuste_porcentaje,
            color=fs.COLORS["black"],
            linestyle="-",      # Linea continua solida (como en el paper)
            linewidth=1.2,
            label=rf"Ajuste Pareto ($\alpha \approx {alpha:.2f}$)"
        )

    ax.set_xlabel(r"Riqueza Neta $w$ (k€)")
    ax.set_ylabel(r"Porcentaje Acumulado de Riqueza (%)")
    ax.grid(True, which="both")
    ax.legend(loc="upper right")
    
    # Forzamos visualmente que el eje X nazca en 10^0 (1k) y muera en 10^4 (10 Millones de euros)
    # Como bien apuntabas, la cola de Pareto en España arranca más tarde que la del IRS de EEUU.
    ax.set_xlim(left=1.0, right=10000.0)
    
    # Para capturar bien este nuevo régimen, le dejamos que el eje Y baje hasta el 0.01%
    ax.set_ylim(bottom=0.01, top=150.0)

    fig.tight_layout()

    # Guardado dual SVG y PDF 
    fs.save_figure(
        fig,
        base_name="bde_riqueza_ccdf_bins_paper",
        folder=str(CARPETA_ACTUAL),
        save_svg=True,
        save_pdf=True,
        save_png=False,
        close=True 
    )
    print(f"Exportacion de CCDF Binned Completada en {CARPETA_ACTUAL}")

if __name__ == "__main__":
    main()
