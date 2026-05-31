"""Script analítico para simular un modelo termodinámico de Ahorro Fijo (Fixed Saving)."""

import sys
from pathlib import Path

# njit: Compilador "Just-In-Time" que traduce el motor de Python a puro C++ (Aceleración extrema).
from numba import njit
# np: Logica matemática matricial C++. Sustenta todas las máscaras y arrays de población.
import numpy as np

# Bloque de importacion resiliente para tu helper de estilos (figures_style)
try:
    import utils.figure_style as fs
except ModuleNotFoundError:
    # Subimos niveles en el arbol de carpetas hasta la raiz para importar la utilidad.
    # Esto funciona independientemente de si lanzas desde 'figures_main' o 'simulations'
    repo_root = Path(__file__).resolve().parent
    while not (repo_root / "utils").exists() and repo_root.parent != repo_root:
        repo_root = repo_root.parent
    sys.path.insert(0, str(repo_root))
    import utils.figure_style as fs

# --- LOCALIZACION ---
# Path(__file__) es ESTE archivo. .parent te da la carpeta actual (figures_main o simulations).
CARPETA_ACTUAL = Path(__file__).resolve().parent

# --- FÍSICA DEL MODELO ---
NUMERO_AGENTES = 1000    # Alineado con Deuda Fija (1000 agentes)
DINERO_TOTAL = 1e6       # 1 Millon (T = 1000)
M_LIMITE = 500.0         # Colchón de Ahorro = 500 (Simetrico a Deuda Maxima)

# --- PARAMETROS DE SIMULACION ---
# Tiempo termal para llegar al Equilibrio antes de empezar a medir (Relajación).
TRANSACCIONES_EQUILIBRIO = 500_000   # Alineado
# Cuántas "fotos" (mediciones estacionarias) vamos a hacer al sistema para suavizar la curva:
N_MUESTRAS = 2000        # Alineado
# Cuánto tiempo (transacciones puras) dejamos pasar entre cada "foto" para que eliminen su correlación estocástica.
PASOS = 500              # Alineado

# Parametros del histograma visual (Bins)
N_BINS = 80              # Alineado
FACTOR_M_MAX = 5.0       # Hasta dónde miramos a lo lejos en el eje X (como multiplo de Temperatura Media).


def temperatura_media(dinero_total: float, n_agentes: int) -> float:
    """Calcula rigurosamente el parámetro T (Temperatura del gas de riqueza), o dinero medio (M/N)."""
    return dinero_total / n_agentes


# @njit instruye a Numba para que pre-compile esta funcion a lenguaje de máquina para máxima fluidez.
@njit
def simular_ahorro_fijo(
    n_agentes: int,
    dinero_total: float,
    m_limite: float,
    trans_eq: int,
    n_muestras: int,
    pasos: int,
    n_bins: int,
    m_max: float,
):
    """
    Motor termodinámico principal (Simulación de Monte Carlo).
    Intercambia dinero al azar pero resguardando un 'colchon de supervivencia' (M_LIMITE) por agente.
    """
    # np.full(): Crea un vector 1D (lista) inflando a todos los agentes con exactamente el mismo dinero inicial.
    # Es el "Big Bang" de tu simulación. (Todos empiezan como clase media, T = M/N).
    dinero = np.full(n_agentes, dinero_total / n_agentes, dtype=np.float64)

    # np.linspace(): Genera cajas de medicion estáticas. ¡Aquí SÍ usamos Bins Lineales y es correcto!
    # A diferencia del modelo empirico donde hay megamillonarios (Pareto), aquí nadie hace interés
    # compuesto. El sistema estara regido por una campana térmica (Exponencial), no necesitamos log-bins.
    bordes = np.linspace(0, m_max, n_bins + 1)
    
    # Matriz vacía purgada de ceros para ir sumando 'saltos' poblacionales cada vez que tomamos foto.
    hist_acum = np.zeros(n_bins, dtype=np.float64)

    # 't' es nuestro reloj cuántico. Hacemos millones de saltos temporales: (Equilibrio + Fotos * Ciclos)
    for t in range(trans_eq + n_muestras * pasos):
        
        # np.random.randint(): Escoge dos humanos del universo aleatoriamente (ej: humano 85 y humano 1840).
        i = np.random.randint(0, n_agentes)
        j = np.random.randint(0, n_agentes)
        while i == j: # Protección de lógica: no se puede jugar e intercambiarse a si mismo.
            j = np.random.randint(0, n_agentes)

        # LÓGICA CORE DE AHORRO FIJO:
        # Puesto que están protegidos, lo único que entra a la bolsa de juego es el remanente por encima de M.
        # 'max(0.0, ...)' asegura que si el humano i=343 baja del colchón, su dinero a jugar será EXACTAMENTE 0.
        dinero_juego_i = max(0.0, dinero[i] - m_limite)
        dinero_juego_j = max(0.0, dinero[j] - m_limite)

        # La mesa junta el dinero para transaccionar
        bote = dinero_juego_i + dinero_juego_j

        if bote > 0: # Si la bolsa de apuestas tiene algo, seguimos jugando.
            # np.random.rand(): Epsilon estocastico continuo del 0.0 al 1.0 (Que fraccion gana uno, que fraccion pierde otro).
            eps = np.random.rand()
            
            # Reasignación Matematica Exacta: 
            # Les quitas del bolsillo lo que apostaron de más (Dejan desnudo solo su colchon), y le inyectan el epsilon ganado.
            dinero[i] = (dinero[i] - dinero_juego_i) + eps * bote
            dinero[j] = (dinero[j] - dinero_juego_j) + (1 - eps) * bote

        # --- MEDICION CUALITATIVA DE LA RED ---
        # Solo tomamos datos a disco si The Matrix ha superado las millones de idas de olla termicas iniciales.
        # Y solo grabamos la foto cuando los ciclos concuerdan con el gap elegido (%).
        if t >= trans_eq and (t - trans_eq) % pasos == 0:
            # np.histogram mapea la lista 'dinero' contra 'bordes', sumando 1 al cajon correcto per cápita.
            h, _ = np.histogram(dinero, bins=bordes)
            hist_acum += h # Vamos engordando el censo fotografiado.

    return hist_acum, bordes


def densidad_histograma(hist: np.ndarray, n_agentes: int, n_muestras: int, ancho_bin: float) -> np.ndarray:
    """Normaliza el apilamiento masivo bruto en 'Probabilidad' que integre exactamente a ~1.0 area real."""
    return hist / (n_agentes * n_muestras * ancho_bin)


def exponencial_desplazada_teorica(
    centros: np.ndarray,
    dinero_total: float,
    n_agentes: int,
    m_limite: float,
) -> tuple[np.ndarray, float]:
    """Calcula matematicamente la Teoría analítica pura del equilibrio de Gibbs para este micro-ensamble."""
    
    # Dado que todos encierran dinero, el mercado "real" siente que la gravedad económica es menor.
    # Se genera un Dinero "Libre y apostable".
    dinero_libre_total = max(0.0, dinero_total - n_agentes * m_limite)
    
    # Recalculo de Temperatura Cinética en el gas, basada solo en la plata que efectivamente baila.
    t_efectiva = dinero_libre_total / n_agentes

    p_teo = np.zeros_like(centros)
    if t_efectiva > 0:
        # Mascara visual: Cortamos el Universo antes del Ahorro. Por debajo del Ahorro la ecuacion es imposible.
        mask = centros >= m_limite
        
        # FÓRMULA DE MAXWELL-BOLTZMANN DESPLAZADA: 
        # (Exp negativo de la energia m restando el desfase respecto a Temperatura efectiva base)
        p_teo[mask] = (1.0 / t_efectiva) * np.exp(-(centros[mask] - m_limite) / t_efectiva)

    return p_teo, t_efectiva


def main() -> None:
    t_media = temperatura_media(DINERO_TOTAL, NUMERO_AGENTES)
    m_max = t_media * FACTOR_M_MAX

    print('Compilando C++ e Iniciando Monte Carlo de Ahorro Fijo...')
    
    # 0. DISPARO DEL CÓMPUTO TERMODINÁMICO
    hist, bordes = simular_ahorro_fijo(
        NUMERO_AGENTES, DINERO_TOTAL, M_LIMITE,
        TRANSACCIONES_EQUILIBRIO, N_MUESTRAS,
        PASOS, N_BINS, m_max,
    )

    # El 'Centro' físico (promedio) donde pintaremos cada barra o punto en las cajas lineales del Histograma.
    centros = 0.5 * (bordes[:-1] + bordes[1:])
    ancho_bin = bordes[1] - bordes[0]
    
    # 1. GENERACION DE VECTORES ANALÍTICOS (PDF y Lineas Teoricas)
    densidad = densidad_histograma(hist, NUMERO_AGENTES, N_MUESTRAS, ancho_bin)
    p_teo, t_efectiva = exponencial_desplazada_teorica(centros, DINERO_TOTAL, NUMERO_AGENTES, M_LIMITE)

    # --- INSTANCIADO DE FIGURA Y OBJETOS (ESTILO PAPER) ---
    print('Renderizando la densidad probabilistica en lienzo analitico...')
    fig, ax = fs.make_figure(size='single_tall', font_scale=1.05)

    # ax.step(): Un step pinta curvas 'escalonadas', uniendo cajas rectangulares ideales para un histograma.
    ax.step(
        centros,
        densidad,
        where='mid',          # El pivote de cruce en X se aloja en el centro matematico de cada Bin.
        color=fs.COLORS['blue'],
        lw=2,                 # Line Width o grosor de la escalera empírica.
        label='Simulacion (Monte Carlo)',
    )
    
    # ax.fill_between(): Sombrea toda el area de probabilidad que habita debajo de tu Monte Carlo de un azul lechoso (alpha).
    ax.fill_between(
        centros,
        densidad,
        step='mid',
        color=fs.COLORS['blue'],
        alpha=0.2, 
    )
    
    # ax.axvline(): 'Axis Vertical Line'. Traza la barrera limite de Giorgio (la pared roja), M_Limite.
    ax.axvline(
        M_LIMITE,
        color=fs.COLORS['red'],
        linestyle='--',       # Linea punteada de limite infranqueable.
        label=rf'Colchón ($m_{{\mathrm{{lim}}}}={M_LIMITE:.0f}$)',
    )
    
    # ax.plot(): Plotea vector C-continuo. Se usa para pintar el modelo perfecto de papel sobre la escalinata en bruto.
    ax.plot(
        centros,
        p_teo,
        linestyle='--',  
        color=fs.COLORS['black'],
        lw=2,
        label=rf'Boltzmann Teorico: $T_{{\mathrm{{eff}}}}={t_efectiva:.0f}$',
    )


    # LIMITES MATEMÁTICOS DE GRADILLA Y SETTERS
    # Se pide que dibuje un plano que nazca del cero estricto, hasta un alcance m_max visible.
    ax.set_xlim(0, t_media * FACTOR_M_MAX)

    # EXIGENCIA DE TFG: Sin titulo quemado en visual. Borramos cualquier 'set_title'.
    ax.set_xlabel(r'Dinero ($m$)')
    ax.set_ylabel(r'Densidad de Probabilidad empírica $P(m)$')
    
    # ax.legend(frameon=False): Invoca el recuadro superior desnudando su borde (Transparencia paper).
    ax.legend(frameon=False, loc='upper right')
    
    # Que pinte la cuadrícula ligera del figure helper.
    ax.grid(True, which="both", alpha=0.3)
    
    # Limpiador de bordes espurios residuales.
    fig.tight_layout()

    # --- SALIDA A DISCO DURO (PDF y SVG) ---
    # Notese que 'folder' lee de la constante calculada en la linea 23 (CARPETA_ACTUAL). 
    # Por tanto, si esto lo corres desde /simulations lo escupirá ahí, y si el file está en /figures lo escupe en figures.
    fs.save_figure(
        fig,
        base_name='fixed_saving_distribution',
        folder=str(CARPETA_ACTUAL),
        save_svg=True,
        save_pdf=True, 
        save_png=False,
        close=True   # FUNDAMENTAL: Obliga a purgar el caché, para no superponer figuras una encima de la otra en la RAM.
    )
    print(f"Exportada visualizacion silenciosamente en:\n -> {CARPETA_ACTUAL}")

if __name__ == '__main__':
    main()