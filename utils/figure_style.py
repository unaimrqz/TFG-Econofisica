"""Utilidades compartidas para figuras del TFG orientadas a Word.

Este archivo vive en utils para poder reutilizarse desde distintas carpetas.

Uso rapido desde la raiz del proyecto:

    import utils.figure_style as fs

    fig, ax = fs.make_figure(size='single', font_scale=1.0)
    ax.plot(x, y, color=fs.COLORS['blue'])
    fs.save_figure(fig, 'mi_figura', folder=output_dir)

La exportacion por defecto es solo SVG, que es el formato principal para Word.
PNG y PDF se pueden activar de forma explicita en save_figure.
"""

import os

import matplotlib.pyplot as plt


BASE_STYLE = {
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times'],
    'text.usetex': False,
    'mathtext.fontset': 'stix',
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'savefig.edgecolor': 'none',
    'svg.fonttype': 'path',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.5,
    'lines.markersize': 5,
    'legend.frameon': False,
    'grid.color': 'gray',
    'grid.linestyle': ':',
    'grid.linewidth': 0.5,
    'grid.alpha': 0.4,
}


FONT_SIZES = {
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.titlesize': 12,
}


FIGURE_SIZES = {
    'small': (4.5, 3.0),
    'single': (6.0, 4.0),
    'single_tall': (6.0, 5.0),
    'double': (11.8, 4.2),
    'double_compact': (10.0, 3.6),
    'square': (5.0, 5.0),
}


COLORS = {
    'blue': '#1f77b4',
    'orange': '#ff7f0e',
    'green': '#2ca02c',
    'red': '#d62728',
    'purple': '#984ea3',
    'gold': '#e6ab02',
    'gray': '#7f7f7f',
    'black': '#000000',
}


def get_figure_size(size='single'):
    """Devuelve el tamano de figura en pulgadas a partir de una clave."""
    if isinstance(size, tuple):
        return size

    if size not in FIGURE_SIZES:
        available = ', '.join(sorted(FIGURE_SIZES))
        raise ValueError(f"Tamano '{size}' no reconocido. Usa uno de: {available}")

    return FIGURE_SIZES[size]


def build_style(font_scale=1.0, extra_rc=None):
    """Construye un diccionario rcParams combinando estilo base y escalado tipografico."""
    style = dict(BASE_STYLE)

    for key, value in FONT_SIZES.items():
        style[key] = value * font_scale

    if extra_rc:
        style.update(extra_rc)

    return style


def apply_figure_style(font_scale=1.0, extra_rc=None, reset=True):
    """Aplica el estilo compartido para las figuras.

    Parameters
    ----------
    font_scale : float
        Multiplica todos los tamanos de letra base.
    extra_rc : dict or None
        Permite sobreescribir rcParams concretos para un script puntual.
    reset : bool
        Si es True, resetea matplotlib antes de aplicar el estilo.
    """
    if reset:
        plt.rcdefaults()

    plt.rcParams.update(build_style(font_scale=font_scale, extra_rc=extra_rc))


def set_custom_style(font_scale=1.0, extra_rc=None, reset=True):
    """Alias explicito para mantener compatibilidad semantica en scripts de figuras."""
    apply_figure_style(font_scale=font_scale, extra_rc=extra_rc, reset=reset)


def make_figure(size='single', font_scale=1.0, extra_rc=None, **subplots_kwargs):
    """Crea una figura y ejes con el estilo ya aplicado.

    El parametro size puede ser una clave de FIGURE_SIZES o una tupla (ancho, alto).
    """
    apply_figure_style(font_scale=font_scale, extra_rc=extra_rc)
    figsize = get_figure_size(size)
    return plt.subplots(figsize=figsize, **subplots_kwargs)


def save_figure(
    fig,
    base_name,
    folder='.',
    save_svg=True,
    save_png=False,
    save_pdf=False,
    png_dpi=300,
    close=False,
):
    """Guarda una figura en uno o varios formatos.

    El nombre base se pasa sin extension. Por defecto solo guarda SVG.
    """
    os.makedirs(folder, exist_ok=True)
    base_path = os.path.join(folder, base_name)
    saved_paths = {}

    if save_svg:
        svg_path = base_path + '.svg'
        fig.savefig(svg_path)
        saved_paths['svg'] = svg_path

    if save_png:
        png_path = base_path + '.png'
        fig.savefig(png_path, dpi=png_dpi)
        saved_paths['png'] = png_path

    if save_pdf:
        pdf_path = base_path + '.pdf'
        fig.savefig(pdf_path)
        saved_paths['pdf'] = pdf_path

    if close:
        plt.close(fig)

    return saved_paths


__all__ = [
    'apply_figure_style',
    'build_style',
    'COLORS',
    'FIGURE_SIZES',
    'FONT_SIZES',
    'get_figure_size',
    'make_figure',
    'save_figure',
    'set_custom_style',
]