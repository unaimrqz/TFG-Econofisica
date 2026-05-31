# plot_gamma_comparison_word.py
# Versión Word con estilo estándar

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gamma, expon
import os

# =============================================================================
# CONFIGURACIÓN DE ESTILO WORD
# =============================================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times'],
    'text.usetex': False,
    'mathtext.fontset': 'stix',
    'font.size': 12,
    'axes.labelsize': 14,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.figsize': (6.0, 4.0),
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'svg.fonttype': 'path',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.5,
})

# =============================================================================
# PARÁMETROS
# =============================================================================
beta = 1.0  # Temperatura inversa (normalizada)
x = np.linspace(0.001, 6, 500)  # Rango de energía/dinero (en unidades de <E>)

# =============================================================================
# FIGURA 1: DISTRIBUCIONES DE EQUILIBRIO DE SISTEMAS FÍSICOS
# =============================================================================
fig, ax = plt.subplots()

# Colores distintivos
colors = ['#7f7f7f', '#2166ac', '#e6ab02', '#b2182b', '#4daf4a', '#984ea3']

# Gas Ideal 1D (k=1): g(E) ~ E^{-1/2}, diverge en E=0
x_1d = np.linspace(0.02, 6, 500)
shape_1d = 0.5
scale_1d = 1/(beta * shape_1d)
y_gas1d = gamma.pdf(x_1d, a=shape_1d, scale=scale_1d)
ax.plot(x_1d, y_gas1d, '-', color=colors[0], linewidth=1.5,
        label=r'Gas Ideal 1D ($k=1$)')

# Gas Ideal 2D / Oscilador 1D (k=2): g(E) = cte -> exponencial pura
y_exp = expon.pdf(x, scale=1/beta)
ax.plot(x, y_exp, '-', color=colors[1], linewidth=2, 
        label=r'Gas Ideal 2D / Oscilador 1D ($k=2$)')

# Gas Ideal 3D (k=3): g(E) ~ sqrt(E) -> Maxwell-Boltzmann
shape_3d = 1.5
scale_3d = 1/(beta * shape_3d)
y_gas3d = gamma.pdf(x, a=shape_3d, scale=scale_3d)
ax.plot(x, y_gas3d, '-', color=colors[2], linewidth=2,
        label=r'Gas Ideal 3D ($k=3$)')

# Oscilador 2D / Gas Ideal 4D (k=4): g(E) ~ E
shape_4d = 2.0
scale_4d = 1/(beta * shape_4d)
y_osc2d = gamma.pdf(x, a=shape_4d, scale=scale_4d)
ax.plot(x, y_osc2d, '-', color=colors[3], linewidth=2,
        label=r'Oscilador 2D / Gas Ideal 4D ($k=4$)')

# Oscilador 3D / Gas Ideal 6D (k=6): g(E) ~ E^2
shape_6d = 3.0
scale_6d = 1/(beta * shape_6d)
y_osc3d = gamma.pdf(x, a=shape_6d, scale=scale_6d)
ax.plot(x, y_osc3d, '-', color=colors[4], linewidth=2,
        label=r'Oscilador 3D ($k=6$)')

# Limite clasico: muchos grados de libertad -> cuasi-Gaussiana
shape_20 = 10.0
scale_20 = 1/(beta * shape_20)
y_gauss = gamma.pdf(x, a=shape_20, scale=scale_20)
ax.plot(x, y_gauss, '-', color=colors[5], linewidth=2,
        label=r'$k=20$ (cuasi-Gaussiana)')

ax.set_xlabel(r'Energía $E/\langle E \rangle$')
ax.set_ylabel(r'$P(E)$')
ax.set_xlim(0, 5)
ax.set_ylim(0, None)
ax.legend(loc='upper right', frameon=False)

# Directorio de salida
output_dir = os.path.dirname(os.path.abspath(__file__))

#
fig.savefig(os.path.join(output_dir, "fig_distribuciones_fisicas.svg"))
fig.savefig(os.path.join(output_dir, "fig_distribuciones_fisicas.pdf"))
print("Guardado: fig_distribuciones_fisicas.pdf y .svg")
plt.close(fig)

# =============================================================================
# FIGURA 2: MODELO DE AHORRO HOMOGÉNEO (Gamma para distintas λ)
# =============================================================================
fig2, ax2 = plt.subplots()

# Parámetros: k = (1 + 2λ)/(1 - λ), θ = <m>/k
mean_money = 1.0  # Normalizado

lambdas = [0.0, 0.3, 0.6, 0.9]
colors_lambda = ['#2166ac', '#b2182b', '#4daf4a', '#984ea3']

for lam, col in zip(lambdas, colors_lambda):
    if lam < 1.0:
        k = (1 + 2*lam) / (1 - lam)
        theta = mean_money / k
        y = gamma.pdf(x, a=k, scale=theta)
        ax2.plot(x, y, '-', color=col, linewidth=2,
                label=rf'$\lambda = {lam}$')

ax2.set_xlabel(r'Dinero $m/\langle m \rangle$')
ax2.set_ylabel(r'$P(m)$')
ax2.set_xlim(0, 4)
ax2.set_ylim(0, 1.6)  # Ajustado para que quepa λ=0.9
ax2.legend(loc='upper right', frameon=False)

#
fig2.savefig(os.path.join(output_dir, "fig_gamma_lambda.svg"))
fig2.savefig(os.path.join(output_dir, "fig_gamma_lambda.pdf"))
print("Guardado: fig_gamma_lambda.pdf y .svg")
plt.close(fig2)
