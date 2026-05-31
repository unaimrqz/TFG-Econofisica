"""Script analitico de Densidad de Probabilidad (PDF) empírica para microdatos."""

import sys
from pathlib import Path

# np: Lógica matemática súper rápida (Arrays multi-dimensionales y binning estadístico).
import numpy as np
# pd: Lógica de análisis de datos tabulares (Leer excel, purgar datos atípicos).
import pandas as pd

# Bloque de importación resiliente para poder usar tus utilidades de diseño (figures_style).
try:
    import utils.figure_style as fs
except ModuleNotFoundError:
    # Si falla al ejecutar fuera de VSCode, obligamos internamente a buscar en la raíz del repo.
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
    import utils.figure_style as fs

# --- CONSTRUCCION DE RUTAS RELACIONALES ---
# Path(__file__) es ESTE propio archivo. 
CARPETA_ACTUAL = Path(__file__).resolve().parent
RAIZ_PROYECTO = CARPETA_ACTUAL.parent
CSV_PATH = RAIZ_PROYECTO / "results" / "data" / "MicrodatosBE" / "databol1.csv"

# --- VARIABLES FÍSICAS DE BINNING ---
# Cuántas "cajas" usará nuestro histograma para meter a la población
NUM_BINS = 65
# Valor Mínimo de riqueza forzado para acotar los Ceros y Negativos (El log(0) no existe).
MIN_WEALTH = 100.0 

def main():
    print("Cargando microdatos para PDF...")

    # pd.read_csv(): Instanciamos en memoria el objeto DataFrame leyendo el CSV crudo.
    df = pd.read_csv(CSV_PATH, sep=";", decimal=".")

    # Convertimos explícitamente a Numeric para eludir celdas de texto corruptas. 
    # Extraemos esto como Series (Vectores columna de Pandas 1D).
    riqueza = pd.to_numeric(df["riquezanet"], errors="coerce")
    pesos = pd.to_numeric(df["facine3"], errors="coerce")

    # --- FILTRADO FÍSICO ESTRICTO (MÁSCARA LÓGICA) ---
    # Intersección booleana estricta: Solo familias con algo de capital y peso fiable del INE.
    mask = (riqueza >= MIN_WEALTH) & (pesos > 0) & riqueza.notna() & pesos.notna()

    # Expulsamos las columnas de Pandas a crudo matemático usando .to_numpy().
    w_array = riqueza.loc[mask].to_numpy(dtype=float)
    p_array = pesos.loc[mask].to_numpy(dtype=float)

    # --- METODO DE HISTOGRAMA / DENSIDAD PDF ---
    # ¡CUIDADO AQUI! Una diferencia letal entre tus DUMMY SIMULATIONS y el MUNDO REAL:
    # En tus simulaciones usas np.linspace (bins de ancho constante: 0-10, 10-20...).
    # Si le metes Bins Lineales al CSV del banco, Amancio Ortega deformará tu gráfica
    # empujando al 99% de españoles dentro de tu primer Bin. La gráfica colapsará en "L".
    # SOLUCION EXPONENCIAL ECONOFÍSICA: Usar "BINS LOGARÍTMICOS" (np.logspace).
    
    val_max = np.max(w_array)
    
    # np.logspace(): Genera bordes matemáticos ensanchándose (Ej: 10, 100, 1.000, 10.000).
    bordes = np.logspace(np.log10(MIN_WEALTH), np.log10(val_max), NUM_BINS)

    # np.histogram(): Clasificadora de C++ muy potente. Mete las riquezas (w_array) en 
    # cajas usando (bordes) y sumando la carga poblacional de peso (weights=p_array).
    frecuencia, bordes_return = np.histogram(w_array, bins=bordes, weights=p_array)

    # Tenemos N cajas pero N+1 bordes. 
    # Para poder colocar el puntito empírico luego en el Gráfico X-Y, hay que calcularle su centro.
    # El "Centro" en escala multiplicativa se calcula con la raíz cuadrada del producto lateral:
    centros = np.sqrt(bordes_return[:-1] * bordes_return[1:])

    # Sacamos la anchura de cada caja individual para poder promediar los flujos (x_der - x_izq).
    anchuras = bordes_return[1:] - bordes_return[:-1]

    # np.sum(): Población Total española en número brutos enteros .
    poblacion_total = np.sum(p_array)

    # NORMALIZACIÓN AL ESTILO FÍSICA: Densidad = Frecuencia / (Poblacion_Total * Anchura).
    # Este paso es VITAL para que la Integral de la gráfica sume un 1.0 exacto.
    pdf_normalizada = frecuencia / (poblacion_total * anchuras)

    # Excluimos Bins vacios que arruinarían el ploteo log() tirando excepciones.
    mask_pdf = pdf_normalizada > 0
    w_plot = centros[mask_pdf]
    p_plot = pdf_normalizada[mask_pdf]

    # --- INSTANCIACIÓN VISUAL ORIENTADA A OBJETOS ---
    # fs.make_figure(): Genera Lienzo(fig) y Cuadrado numérico de Trazados(ax).
    fig, ax = fs.make_figure(size="single", font_scale=1.4)

    # ax.loglog(): Método del objeto 'ax' para pintar sobre base 10 directamente.
    ax.loglog(
        w_plot, 
        p_plot,
        color=fs.COLORS["orange"], # Naranja para contrastar con tu gráfica CCDF (Azul)
        linestyle="None",          # Sin líneas para máximo rigor empírico analítico.
        marker="o",                # Marcador "o" (Círculo) puntual discreto.
        markersize=3.8,
        alpha=0.75,                # Un Alpha más opaco para intuir solapamientos matemáticos.
        label="PDF Real (Bins Logarítmicos)"
    )

    # Métodos setters para insertar Strings (cadenas de texto crudo).
    ax.set_xlabel(r"Riqueza neta $w$ (EUR)")
    ax.set_ylabel(r"Densidad de Probabilidad $P(w)$")
    
    # ax.grid(): Método interruptor (True/False) que enciende rejillas subracionales.
    ax.grid(True, which="both")
    
    # ax.legend(): Coloca automáticamente una leyenda de referencias en el sitio indicado.
    ax.legend(loc="upper right")

    # fig.tight_layout(): Método correctivo de Matplotlib para no cortar márgenes al exportar.
    fig.tight_layout()

    # Invocamos la orden externa de tu archivo fs.py pasándole parámetros concretos.
    fs.save_figure(
        fig,
        base_name="bde_riqueza_pdf_paper",
        folder=str(CARPETA_ACTUAL),
        save_svg=True,
        save_pdf=True,
        save_png=False,
        # close=True: MUY IMPORTANTE. Elimina y Asesina la estructura cargada en la RAM, 
        # garantizando ejecuciones limpias continuas.
        close=True 
    )
    print(f"Exportacion de PDF (Histograma Normal) Finalizada en {CARPETA_ACTUAL}")

if __name__ == "__main__":
    main()
