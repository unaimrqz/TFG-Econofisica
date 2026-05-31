import os
from math import lgamma

import numpy as np
from numba import njit

import utils.figure_style as fs


FONT_SCALE = 1.5

# Parametros de la simulacion
NUMERO_AGENTES = 2000
DINERO_TOTAL = 2e6
TEMPERATURA = DINERO_TOTAL / NUMERO_AGENTES

# Se omite lambda=0 porque P_a(m_a) degenera en una delta en m_a=0.
LAMBDAS = [0.3, 0.6, 0.9]
COLORS = [fs.COLORS['blue'], fs.COLORS['orange'], fs.COLORS['red']]

TRANSACCIONES_EQUILIBRIO = 3_000_000
N_MUESTRAS = 1000
PASOS_ENTRE_MUESTRAS = 1000
TRANSACCIONES_TOTALES = TRANSACCIONES_EQUILIBRIO + (N_MUESTRAS * PASOS_ENTRE_MUESTRAS)

N_BINS = 200
DINERO_MAX = TEMPERATURA * 8


def gamma_chakraborti(m, lam, temperatura):
    if lam >= 1.0:
        return np.zeros_like(m)

    k = (1 + 2 * lam) / (1 - lam)
    theta = temperatura / k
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


def linear_rescale_density(x, pdf, scale):
    if scale <= 0:
        raise ValueError('El factor de escala debe ser positivo.')

    return scale * x, pdf / scale


@njit
def simular_chakraborti_homogeneo(
    n_agentes,
    dinero_total,
    trans_totales,
    trans_eq,
    pasos_muestreo,
    n_muestras,
    lam,
    n_bins,
    dinero_max,
):
    dinero = np.full(n_agentes, dinero_total / n_agentes, dtype=np.float64)

    bordes = np.linspace(0.0, dinero_max, n_bins + 1)
    histograma = np.zeros(n_bins, dtype=np.float64)
    muestras = 0

    for t in range(trans_totales):
        i = np.random.randint(0, n_agentes)
        j = np.random.randint(0, n_agentes)
        while i == j:
            j = np.random.randint(0, n_agentes)

        m_i = dinero[i]
        m_j = dinero[j]
        bote = (1 - lam) * (m_i + m_j)
        epsilon = np.random.rand()

        dinero[i] = lam * m_i + epsilon * bote
        dinero[j] = lam * m_j + (1 - epsilon) * bote

        if t >= trans_eq and (t - trans_eq) % pasos_muestreo == 0:
            hist, _ = np.histogram(dinero, bins=bordes)
            histograma += hist
            muestras += 1

    return histograma, bordes, muestras


if __name__ == '__main__':
    print('=' * 72)
    print('CHAKRABORTI HOMOGENEO - DISTRIBUCIONES TOTAL, AHORRADA Y TRANSFERIBLE')
    print('=' * 72)

    resultados = []
    for idx, lam in enumerate(LAMBDAS):
        print(f'  Simulando lambda = {lam}...')
        hist, bordes, n_muestras_reales = simular_chakraborti_homogeneo(
            NUMERO_AGENTES,
            DINERO_TOTAL,
            TRANSACCIONES_TOTALES,
            TRANSACCIONES_EQUILIBRIO,
            PASOS_ENTRE_MUESTRAS,
            N_MUESTRAS,
            lam,
            N_BINS,
            DINERO_MAX,
        )

        centros = 0.5 * (bordes[:-1] + bordes[1:])
        ancho = bordes[1] - bordes[0]
        prob_total = hist / (NUMERO_AGENTES * n_muestras_reales * ancho)

        centros_ahorro, prob_ahorro = linear_rescale_density(centros, prob_total, lam)
        centros_transferible, prob_transferible = linear_rescale_density(
            centros,
            prob_total,
            1 - lam,
        )

        resultados.append(
            {
                'lambda': lam,
                'color': COLORS[idx],
                'centros_total': centros,
                'prob_total': prob_total,
                'centros_ahorro': centros_ahorro,
                'prob_ahorro': prob_ahorro,
                'centros_transferible': centros_transferible,
                'prob_transferible': prob_transferible,
            }
        )

    fig, axes = fs.make_figure(size=(15.5, 4.8), font_scale=FONT_SCALE, ncols=3)
    ax_total, ax_ahorro, ax_transferible = axes

    x_total = np.linspace(0.01, 5000.0, 700)

    for resultado in resultados:
        lam = resultado['lambda']
        color = resultado['color']

        ax_total.step(
            resultado['centros_total'],
            resultado['prob_total'],
            where='mid',
            linewidth=1.6,
            color=color,
            label=rf'$\lambda={lam}$',
        )
        ax_total.fill_between(
            resultado['centros_total'],
            resultado['prob_total'],
            step='mid',
            color=color,
            alpha=0.12,
        )
        ax_total.plot(
            x_total,
            gamma_chakraborti(x_total, lam, TEMPERATURA),
            '--',
            lw=1.4,
            color=color,
            alpha=0.9,
        )

        x_ahorro = np.linspace(0.01, lam * 5000.0, 700)
        ax_ahorro.step(
            resultado['centros_ahorro'],
            resultado['prob_ahorro'],
            where='mid',
            linewidth=1.6,
            color=color,
        )
        ax_ahorro.fill_between(
            resultado['centros_ahorro'],
            resultado['prob_ahorro'],
            step='mid',
            color=color,
            alpha=0.12,
        )
        ax_ahorro.plot(
            x_ahorro,
            gamma_chakraborti(x_ahorro / lam, lam, TEMPERATURA) / lam,
            '--',
            lw=1.4,
            color=color,
            alpha=0.9,
        )

        escala_transferible = 1 - lam
        x_transferible = np.linspace(0.01, escala_transferible * 5000.0, 700)
        ax_transferible.step(
            resultado['centros_transferible'],
            resultado['prob_transferible'],
            where='mid',
            linewidth=1.6,
            color=color,
        )
        ax_transferible.fill_between(
            resultado['centros_transferible'],
            resultado['prob_transferible'],
            step='mid',
            color=color,
            alpha=0.12,
        )
        ax_transferible.plot(
            x_transferible,
            gamma_chakraborti(x_transferible / escala_transferible, lam, TEMPERATURA)
            / escala_transferible,
            '--',
            lw=1.4,
            color=color,
            alpha=0.9,
        )

    ax_total.set_title(r'Distribucion total $P(m)$')
    ax_total.set_xlabel(r'Dinero total $m$')
    ax_total.set_ylabel(r'$P(m)$')
    ax_total.set_xlim(0, 5000)
    ax_total.set_ylim(0, 0.0026)
    ax_total.grid(True)
    ax_total.legend(loc='upper right')

    ax_ahorro.set_title(r'Distribucion ahorrada $P_a(m_a)$')
    ax_ahorro.set_xlabel(r'Dinero ahorrado $m_a=\lambda m$')
    ax_ahorro.set_ylabel(r'$P_a(m_a)$')
    ax_ahorro.set_xlim(0, max(LAMBDAS) * 5000)
    ax_ahorro.set_ylim(0, 0.009)
    ax_ahorro.grid(True)

    ax_transferible.set_title(r'Distribucion transferible $P_t(m_t)$')
    ax_transferible.set_xlabel(r'Dinero transferible $m_t=(1-\lambda)m$')
    ax_transferible.set_ylabel(r'$P_t(m_t)$')
    ax_transferible.set_xlim(0, (1 - min(LAMBDAS)) * 5000)
    ax_transferible.set_ylim(0, 0.016)
    ax_transferible.grid(True)

    fig.suptitle(
        r'Modelo de Chakraborti homogeneo: $m_a=\lambda m$, $m_t=(1-\lambda)m$, $\lambda\in(0,1)$',
        y=1.03,
    )
    fig.tight_layout()

    output_dir = os.path.dirname(os.path.abspath(__file__))
    rutas = fs.save_figure(
        fig,
        'chakraborti_homogeneo_componentes',
        folder=output_dir,
        save_svg=True,
        save_pdf=True,
    )

    print('Archivos generados:')
    for formato, ruta in rutas.items():
        print(f'  - {formato}: {ruta}')