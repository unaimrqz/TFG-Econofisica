# convolexpgaus.py
# Hipotesis de Giorgio en Chakraborti homogeneo:
# P(m) = P_t * P_a, con P_t exponencial y P_a gaussiana.

import os

import numpy as np
import scipy.stats as stats

import utils.figure_style as fs


# Parametros del modelo
NUMERO_AGENTES = 2000
DINERO_TOTAL = 2e6
TEMPERATURA = DINERO_TOTAL / NUMERO_AGENTES
LAMBDAS = [0.3, 0.6, 0.8]

# Malla de dinero
DM = 1.0
M_MAX = 5000.0


def calcular_curvas(lam, m):
    # P_t: dinero transferible ~ exponencial con media tau = (1-lambda)T.
    # Forma analitica: P_t(m_t) = (1/tau) exp(-m_t/tau), m_t >= 0.
    tau = (1.0 - lam) * TEMPERATURA

    # P_a: dinero ahorrado ~ gaussiana centrada en mu = lambda*T.
    mu = lam * TEMPERATURA

    # El TCL justifica la forma gaussiana, pero no fija sigma.
    # Para fijar sigma usamos el segundo momento teorico del modelo de Chakraborti:
    # P_gamma(m) con k=(1+2lambda)/(1-lambda), theta=T/k  =>  Var(m)=k*theta^2
    # y por tanto Var(m)=T^2*(1-lambda)/(1+2lambda).
    # Si definimos m_a=lambda*m, entonces Var(m_a)=lambda^2*Var(m).
    # Tomamos sigma^2 = Var(m_a).
    var_total = (TEMPERATURA**2) * (1.0 - lam) / (1.0 + 2.0 * lam)
    sigma = np.sqrt((lam**2) * var_total)

    # Componente transferible: la dejamos explicita como en tus otros scripts.
    # Exponencial con media tau: P_t(m) = (1/tau) * exp(-m/tau), m>=0.
    p_transferible = np.exp(-m / tau) / tau

    # Componente de ahorro con scipy.stats:
    # - loc = media (mu)
    # - scale = desviacion tipica (sigma)
    p_ahorro = stats.norm.pdf(m, loc=mu, scale=sigma)

    # P_t ya viene normalizada en [0, +inf). No la renormalizamos.
    # P_a gaussiana si se renormaliza porque estamos trabajando en m>=0.
    p_ahorro = p_ahorro / np.trapezoid(p_ahorro, m)

    # Convolucion discreta
    p_conv_full = np.convolve(p_transferible, p_ahorro, mode='full') * DM
    m_full = np.arange(p_conv_full.size) * DM
    mask = m_full <= m[-1]
    m_conv = m_full[mask]
    p_conv = p_conv_full[mask]
    # Renormalizamos la convolucion por el recorte numerico en m<=M_MAX.
    p_conv = p_conv / np.trapezoid(p_conv, m_conv)

    # Gamma teorica de Chakraborti con scipy.stats:
    # - a = shape = k
    # - scale = theta
    shape = (1.0 + 2.0 * lam) / (1.0 - lam)
    scale = TEMPERATURA / shape
    p_gamma = stats.gamma.pdf(m_conv, a=shape, scale=scale)

    # Errores de ajuste
    l1_error = np.trapezoid(np.abs(p_conv - p_gamma), m_conv)
    l2_error = np.sqrt(np.trapezoid((p_conv - p_gamma) ** 2, m_conv))

    return {
        'tau': tau,
        'mu': mu,
        'sigma': sigma,
        'm_conv': m_conv,
        'p_transferible': p_transferible,
        'p_ahorro': p_ahorro,
        'p_conv': p_conv,
        'p_gamma': p_gamma,
        'l1_error': l1_error,
        'l2_error': l2_error,
    }

if __name__ == '__main__':
    m = np.arange(0.0, M_MAX + DM, DM)
    REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    output_dir = os.path.join(REPO_ROOT, 'figures_main', 'aproximacion_EMG')
    os.makedirs(output_dir, exist_ok=True)
    archivos_generados = []

    print('=' * 72)
    print('CONVOLUCION P_t * P_a VS GAMMA (CHAKRABORTI)')
    print('=' * 72)

    for lam in LAMBDAS:
        r = calcular_curvas(lam, m)

        print(f'Lambda = {lam:.3f}')
        print(
            f'T = {TEMPERATURA:.3f}, T_t = {r["tau"]:.3f}, '
            f'mu_a = {r["mu"]:.3f}, sigma_a = {r["sigma"]:.3f}'
        )
        print(f'Error L1 = {r["l1_error"]:.6e}')
        print(f'Error L2 = {r["l2_error"]:.6e}')
        print('-' * 72)

        # Aumentamos tamaño por ~1.4 como pidio el user
        fig, axes = fs.make_figure(size='double', font_scale=2.6, ncols=2, extra_rc={
            'legend.fontsize': 22, 
            'axes.labelsize': 24, 
            'xtick.labelsize': 20, 
            'ytick.labelsize': 20,
            'figure.figsize': (14.0, 5.5) # Expandido ancho para que los subplots no se ahoguen
        })
        ax_comp, ax_total = axes

        ax_comp.plot(m, r['p_transferible'], '-', color=fs.COLORS['blue'], label=r'$P_t(m_t)$ exp.')
        ax_comp.plot(m, r['p_ahorro'], '-', color=fs.COLORS['orange'], label=r'$P_a(m_a)$ gauss.')
        ax_comp.set_xlim(0, M_MAX)
        ax_comp.set_ylim(0, None)
        ax_comp.set_xlabel(r'Dinero componente')
        ax_comp.set_ylabel(r'Densidad')
        ax_comp.grid(True)
        ax_comp.legend(loc='upper right')

        ax_total.plot(r['m_conv'], r['p_conv'], '-', color=fs.COLORS['green'], linewidth=3, label=r'$P_t * P_a$')
        ax_total.plot(r['m_conv'], r['p_gamma'], '--', color=fs.COLORS['red'], linewidth=3, label=r'$P_\Gamma(m)$')
        ax_total.set_xlim(0, M_MAX)
        ax_total.set_ylim(0, None)
        ax_total.set_xlabel(r'Dinero total $m$')
        ax_total.set_ylabel(r'$P(m)$')
        ax_total.grid(True)
        ax_total.legend(loc='upper right')

        fig.suptitle(
            rf'$\lambda = {lam:.2f}$',
            y=1.02, # Subido para no tapar subplots
            fontsize=28,
            fontweight='bold'
        )
        fig.tight_layout()

        lam_tag = f'{lam:.1f}'.replace('.', '_')
        saved = fs.save_figure(
            fig,
            f'convolucion_vs_gamma_lambda_{lam_tag}_presentacion',
            folder=output_dir,
            save_svg=True,
            save_pdf=True,
            close=True,
        )
        archivos_generados.append(saved)

    print('Archivos generados:')
    for saved in archivos_generados:
        for fmt, path in saved.items():
            print(f'  - {fmt}: {path}')
