# chakraborti_homogeneo_2panel_word.py
# Figura 2 paneles (lineal/log) para modelo de Chakraborti homogéneo

import numpy as np
from numba import njit
from math import lgamma
import os

import utils.figure_style as fs

FONT_SCALE = 2.25

# --- PARÁMETROS ---
numero_agentes = 2000
dinero_total = 2e6
temperatura = dinero_total / numero_agentes  # T = 1000

lambdas = [0.0, 0.3, 0.6, 0.9]
colors = [fs.COLORS['blue'], fs.COLORS['orange'], fs.COLORS['green'], fs.COLORS['red']]

transacciones_equilibrio = 3_000_000
n_muestras = 1000
pasos_entre_muestras = 1000
transacciones_totales = transacciones_equilibrio + (n_muestras * pasos_entre_muestras)

n_bins = 200
dinero_max = (dinero_total / numero_agentes) * 8


def gamma_chakraborti(m, lam, T):
    """
    Distribución Gamma para el modelo de Chakraborti homogéneo.
    k = (1 + 2λ)/(1 - λ), θ = T/k
    """
    if lam >= 1.0:
        return np.zeros_like(m)
    k = (1 + 2 * lam) / (1 - lam)
    theta = T / k
    m_safe = np.asarray(m)
    y = np.zeros_like(m_safe, dtype=np.float64)
    mask = m_safe > 0
    if np.any(mask):
        log_pdf = (
            (k - 1.0) * np.log(m_safe[mask])
            - (m_safe[mask] / theta)
            - k * np.log(theta)
            - lgamma(k)
        )
        y[mask] = np.exp(log_pdf)
    return y


@njit
def simular_chakraborti_homo(n_agentes, dinero_total, trans_totales, trans_eq,
                             pasos_muestreo, n_muestras, lam, n_bins, dinero_max):
    dinero = np.full(n_agentes, dinero_total / n_agentes, dtype=np.float64)

    bordes = np.linspace(0, dinero_max, n_bins + 1)
    histograma = np.zeros(n_bins, dtype=np.float64)
    muestras = 0

    for t in range(trans_totales):
        i = np.random.randint(0, n_agentes)
        j = np.random.randint(0, n_agentes)
        while i == j:
            j = np.random.randint(0, n_agentes)

        m_i, m_j = dinero[i], dinero[j]
        bote = (1 - lam) * m_i + (1 - lam) * m_j
        epsilon = np.random.rand()

        dinero[i] = lam * m_i + epsilon * bote
        dinero[j] = lam * m_j + (1 - epsilon) * bote

        if t >= trans_eq and (t - trans_eq) % pasos_muestreo == 0:
            h, _ = np.histogram(dinero, bins=bordes)
            histograma += h
            muestras += 1

    return histograma, bordes, muestras


if __name__ == '__main__':
    print('=' * 60)
    print('CHAKRABORTI HOMOGÉNEO - Figura 2 paneles (lineal/log)')
    print('=' * 60)

    resultados = []
    for idx, lam in enumerate(lambdas):
        print(f'  Simulando λ = {lam}...')
        hist, bordes, n_m = simular_chakraborti_homo(
            numero_agentes, dinero_total, transacciones_totales,
            transacciones_equilibrio, pasos_entre_muestras, n_muestras,
            lam, n_bins, dinero_max
        )

        centros = (bordes[:-1] + bordes[1:]) / 2
        ancho = bordes[1] - bordes[0]
        prob = hist / (numero_agentes * n_m * ancho)

        resultados.append({
            'lambda': lam,
            'centros': centros,
            'prob': prob,
            'color': colors[idx]
        })

    fig, (ax1, ax2) = fs.make_figure(size='double', font_scale=FONT_SCALE, ncols=2)

    x_teo = np.linspace(0.01, 6000, 600)

    # Panel lineal (histograma tipo escalera)
    for r in resultados:
        ax1.step(
            r['centros'], r['prob'], where='mid', linewidth=1.8,
            color=r['color'], label=rf"$\lambda={r['lambda']}$"
        )
        ax1.fill_between(
            r['centros'], r['prob'], step='mid', color=r['color'], alpha=0.15
        )
        y_teo = gamma_chakraborti(x_teo, r['lambda'], temperatura)
        ax1.plot(x_teo, y_teo, '--', lw=1.6, color='black', alpha=0.9)

    ax1.set_xlim(0, 5000)
    ax1.set_ylim(0, 0.0025)
    ax1.set_xscale('linear')
    ax1.set_xlabel(r'Dinero ($m$)')
    ax1.set_ylabel(r'$P(m)$ (lineal)')
    ax1.grid(True)
    ax1.legend(loc='upper right')

    # Panel log-log (puntos para simulación)
    for r in resultados:
        mask = (r['prob'] > 0) & (r['centros'] > 0)
        ax2.plot(
            r['centros'][mask], r['prob'][mask], linestyle='None', marker='o',
            markersize=3.2, markerfacecolor=r['color'], markeredgecolor='none',
            alpha=0.85
        )
        y_teo = gamma_chakraborti(x_teo, r['lambda'], temperatura)
        ax2.plot(x_teo, y_teo, '--', lw=1.6, color='black', alpha=0.9)

    ax2.set_xlim(0, 5000)
    ax2.set_ylim(1e-6, 0.01)
    ax2.set_xscale('linear')
    ax2.set_yscale('log')
    ax2.set_xlabel(r'Dinero ($m$)')
    ax2.set_ylabel(r'$P(m)$ (log)')
    ax2.grid(True, which='both')

    fig.tight_layout()

    output_dir = os.path.dirname(os.path.abspath(__file__))
    fs.save_figure(
        fig,
        'chakraborti_homogeneo_2panel_presentacion',
        folder=output_dir
        #save_png=True,
        #close=True,
    )

    #print('Guardado: chakraborti_homogeneo_2panel.png y .svg')
