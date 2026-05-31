"""Script analitico de CCDF para microdatos del Banco de Espana (EFF 2022)."""

from pathlib import Path

import numpy as np  # np es el alias del modulo de arrays y logica matematica C++.
import pandas as pd # pd es el alias del modulo de analisis de datos csv y tablas.

# �Fijate! Ya no importamos 'matplotlib.pyplot as plt'.
# Es cierto que antes estaba ahi rellenando codigo, pero al tener tu propio helper (fs)
# que expone funciones de configuracion y usa 'close=True', nos ahorramos un import en el codigo.

# Al llamar usando F5, tu modulo de utilidades carga perfectamente desde la raiz de tu proyecto.
import utils.figure_style as fs

# --- VARIABLES INICIALES ---
# Path(__file__) apunta a ESTE archivo. .resolve().parent averigua la ruta donde este script descansa.
CARPETA_ACTUAL = Path(__file__).resolve().parent

# Como ahora el script vive en 'figures_main', tenemos que subir un nivel (a la raiz entera del proyecto)
# y luego bajar navegando por las carpetas en las que esta el CSV. Con '/' se empalman rutas super facil.
RAIZ_PROYECTO = CARPETA_ACTUAL.parent
CSV_PATH = RAIZ_PROYECTO / "results" / "data" / "MicrodatosBE" / "databol1.csv"
UMBRAL_COLA = 1.5e6

def main():
    print("Cargando microdatos...")

    # pd.read_csv(): funcion auxiliar de la libreria Pandas.
    # Devuelve e instancia un objeto de clase 'DataFrame', que es como una hoja Excel en memoria.
    df = pd.read_csv(CSV_PATH, sep=";", decimal=".")

    # df["nombre"] (corchetes): Accede a una sola columna (Objeto instanciado de la clase 'Series').
    # pd.to_numeric(): funcion matematica de pandas que lee ese texto y lo fuerza a tipo Numero Decimal.
    riqueza = pd.to_numeric(df["riquezanet"], errors="coerce")
    pesos = pd.to_numeric(df["facine3"], errors="coerce")

    # --- FILTRADO O LIMPIEZA DE DATOS ---
    # riqueza > 0 : Crea de golpe un arreglo entero lleno de booleanos [False, False, True, ...]
    # usamos el operador logico '&' que intersecta estas realidades fila a fila.
    # '.notna()' detecta y excluye fallos del Censo tipo casillas vacias en excel (NaN nulos).
    mask = (riqueza > 0) & (pesos > 0) & riqueza.notna() & pesos.notna()

    # '.loc[mask]': METODO interno de Pandas que ejecuta el colador 'mask' filtrando basuras.
    # '.to_numpy()': Otro METODO que expulsa los datos limpios de Pandas exportandolos a formato de fisica puro (NumPy).
    w_array = riqueza.loc[mask].to_numpy(dtype=float)
    p_array = pesos.loc[mask].to_numpy(dtype=float)

    print(f"Hogares muestrales usados finalmente (riqueza>0 y peso>0): {w_array.size}")

    # --- ORDENACION ---
    # np.argsort(): funcion super importante de NumPy. NO mueve los datos, sino que calcula una LISTA DE INDICES para ordenarlos.
    orden = np.argsort(w_array)

    # Reordenamos Arrays: Le entregamos a la variable cruda esos indices ordenados mediantes corchetes [ ].
    w_sorted = w_array[orden]
    p_sorted = p_array[orden]

    # --- METODO EMPIRICO DE DISTRIBUCION DE RIQUEZA (CCDF) ---
    # np.cumsum(): Suma "acumulada". Suma el array 1 hogar + otro hogar para trazar la asimetria espa�ola progresiva.
    acumulado = np.cumsum(p_sorted)

    # El corchete [-1] en listas de Python lee exclusivamente "EL ULTIMO ELEMENTO" exacto (Total nacional espa�ol habitado).
    total_espana = float(acumulado[-1]) 

    # Calculos probabil�sticos b�sicos. Densidad acumulada p(W<=w)
    prob_inferior = acumulado / total_espana
    # P(W>w) o Complementaria.
    ccdf = 1.0 - prob_inferior

    # Al pintar matrices logaritmicas el Cero produce Fallo Grafico/Singularidad Matem�tica. Excluimos nulos absolutos finales.
    mask_valida = ccdf > 0
    w_plot = w_sorted[mask_valida]
    c_plot = ccdf[mask_valida]

    # --- LEY DE COLA EXPONENCIAL / PARETO ---
    # Intersectamos y guardamos la poblacion con riquezas extremas mayores a Millon y medio (UMBRAL_COLA).
    mascara_cola = w_plot >= UMBRAL_COLA
    w_cola = w_plot[mascara_cola]
    c_cola = c_plot[mascara_cola]

    # np.log10(): plica aritmetica de logaritmos bases 10 a todo el vector analitico 'w_cola'.
    x_log = np.log10(w_cola)
    y_log = np.log10(c_cola)

    # np.polyfit(): ajusta vectores x, y simulando regresion polinomiales. deg=1 pide concretamente una L�NEA RECTA perfecta.
    # Esta linea recta tiene la ecuacion  y = mx + n. Recogemos directamente en 2 variables la la pendiente (m) y el asalto de eje (n)
    m, n = np.polyfit(x_log, y_log, deg=1)
    
    # En econofisica alfa es anal�ticamente equivalente al valor adverso de la pendiente exponencial decaida (m = -alfa):
    alpha = -float(m)

    # Reconstruimos los valores te�ricos a su formato normal no logaritmico, usando un power 10 elevado a...
    c_cola_ajuste = 10.0 ** (n - alpha * x_log)

    # --- INSTANCIADO DE FIGURA EXPERIMENTAL ESTILO PAPER ---
    # make_figure(): Funcion de utilidades creada por ti mismo. Instancia Objetos.  
    # Expulsa el lienzo o cuadrado marco en blanco (fig) y la gradilla ploteable especifica que tu veras (ax).
    fig, ax = fs.make_figure(size="single", font_scale=1.4)

    # .loglog() es un metodo del instanciado 'ax' especificamente dise�ado para dibujar puntos sobre gradillas 10^X a 10^Y juntas sin esfuerzo.
    ax.loglog(
        w_plot, 
        c_plot,
        color=fs.COLORS["blue"],
        linestyle="None", # �Sin l�neas! Tal como dijiste, ce�ido unicamente a marcadores experimentales dispersos emp�ricos.
        marker="o",       # Marcador que instruye que esos puntos seran de bolitas tipo 'circulo'.
        markersize=2.6,
        alpha=0.8,
        label="Datos EFF BE 2022"
    )

    # Empleando la misma logica, pintamos la variable analizada sobre la linea predicha teorica (ley de power) en los mismos ejes (ax).
    # Esta si tiene linestyle activado porque el calculo continuo no son experimentos.
    ax.loglog(
        w_cola,
        c_cola_ajuste,
        color=fs.COLORS["black"],
        linestyle="--",
        linewidth=1.5,
        label=rf"Ajuste Pareto ($\alpha \approx {alpha:.2f}$)"
    )

    # .set_xlabel() y .set_ylabel() metodos directos con los que le pasamos texto puro que se estampa en lateral.
    ax.set_xlabel(r"Riqueza neta $w$ (EUR)")
    ax.set_ylabel(r"$C(w)=P(W>w)$")
    
    # .grid():  Muestra o apaga de booleano la sub-cuadricula referencial en el dibujo analitico
    ax.grid(True, which="both")
    # .legend(): despliega sin recuadro interno del canvas la relacion de las 'label' (Etiquetas asiladas) previas.
    ax.legend(loc="lower left")

    # .tight_layout(): reescribe el borde sobrante con respecto al cuadrado matriz 'fig' y lo condensa milimetricamente.
    fig.tight_layout()

    # Por ultimo la util fs.save_figure() recoge tu 'fig' y la escupe externamente 
    fs.save_figure(
        fig,
        base_name="bde_riqueza_ccdf_paper",
        folder=str(CARPETA_ACTUAL),
        save_svg=True,
        save_pdf=True,
        save_png=False,
        # close=True: MUY IMPORTANTE. Elimina y Asesina la RAM de Matplotlib cargada, 
        # esto anula bloqueos y evita ver figuras fantasmas entre sesiones.
        close=True 
    )
    print(f"Exportacion silenciosa terminada en la ruta local de esta carpeta.\n")

if __name__ == "__main__":
    main()
