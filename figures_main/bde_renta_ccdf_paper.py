"""Script analitico de CCDF para microdatos de RENTA del Banco de Espana (EFF 2022)."""

from pathlib import Path
import numpy as np
import pandas as pd

import utils.figure_style as fs

# --- VARIABLES INICIALES ---
CARPETA_ACTUAL = Path(__file__).resolve().parent

# Volvemos a la raiz y entramos a data
RAIZ_PROYECTO = CARPETA_ACTUAL.parent
CSV_PATH = RAIZ_PROYECTO / "results" / "data" / "MicrodatosBE" / "databol1.csv"
UMBRAL_COLA = 150_000  # Ajustamos el umbral para renta (los salarios son mucho menores que el patrimonio)

def main():
    print("Cargando microdatos para Renta...")

    df = pd.read_csv(CSV_PATH, sep=";", decimal=".")

    # AQUI ESTA LA CLAVE: Cambiamos "riquezanet" por "renthog21_eur22" (renta del hogar)
    renta = pd.to_numeric(df["renthog21_eur22"], errors="coerce")
    pesos = pd.to_numeric(df["facine3"], errors="coerce")

    # --- FILTRADO O LIMPIEZA DE DATOS ---
    mask = (renta > 0) & (pesos > 0) & renta.notna() & pesos.notna()

    w_array = renta.loc[mask].to_numpy(dtype=float)
    p_array = pesos.loc[mask].to_numpy(dtype=float)

    print(f"Hogares muestrales usados finalmente (renta>0 y peso>0): {w_array.size}")

    # --- ORDENACION ---
    orden = np.argsort(w_array)
    w_sorted = w_array[orden]
    p_sorted = p_array[orden]

    # --- METODO EMPIRICO DE DISTRIBUCION (CCDF) ---
    acumulado = np.cumsum(p_sorted)
    total_españa = float(acumulado[-1]) 

    prob_inferior = acumulado / total_españa
    ccdf = 1.0 - prob_inferior

    mask_valida = ccdf > 0
    w_plot = w_sorted[mask_valida]
    c_plot = ccdf[mask_valida]

    # --- LEY DE COLA (para comprobar si hay Pareto o cae mas rapido en la Renta) ---
    mascara_cola = w_plot >= UMBRAL_COLA
    w_cola = w_plot[mascara_cola]
    c_cola = c_plot[mascara_cola]

    # Hacemos el ajuste para ver qué sale
    x_log = np.log10(w_cola)
    y_log = np.log10(c_cola)

    m, n = np.polyfit(x_log, y_log, deg=1)
    alpha = -float(m)
    c_cola_ajuste = 10.0 ** (n - alpha * x_log)

    # --- INSTANCIADO DE FIGURA EXPERIMENTAL ESTILO PAPER ---
    fig, ax = fs.make_figure(size="single", font_scale=1.4)

    ax.loglog(
        w_plot, 
        c_plot,
        color=fs.COLORS["blue"],
        linestyle="None", 
        marker="o",       
        markersize=2.6,
        alpha=0.8,
        label="Microdatos BE 2022 (Renta)"
    )

    ax.loglog(
        w_cola,
        c_cola_ajuste,
        color=fs.COLORS["black"],
        linestyle="--",
        linewidth=1.5,
        label=rf"Ajuste cola ($\alpha \approx {alpha:.2f}$)"
    )

    ax.set_xlabel(r"Renta de los hogares $r$ (EUR)")
    ax.set_ylabel(r"$C(r)=P(R>r)$")
    
    ax.grid(True, which="both")
    ax.legend(loc="lower left")

    fig.tight_layout()

    fs.save_figure(
        fig,
        base_name="bde_renta_ccdf_paper",
        folder=str(CARPETA_ACTUAL),
        save_svg=True,
        save_pdf=True,
        save_png=False,
        close=True 
    )
    print(f"Exportacion de datos de renta terminada.\n")

if __name__ == "__main__":
    main()
