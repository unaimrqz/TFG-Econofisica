"""Nucleo cinetico para intercambio con friccion crediticia asimetrica.

La asimetria bancaria se acopla al evento microscopico de colision:
si un agente en deuda emite flujo monetario en una transaccion, paga un peaje
proporcional a ese flujo. Esta disipacion local rompe balance detallado y
genera una dinamica inelastica en el propio choque economico.
"""

import numpy as np
from numba import njit


@njit
def _gini_from_wealth(wealth: np.ndarray, work: np.ndarray) -> float:
    min_w = wealth[0]
    for a in range(wealth.shape[0]):
        wa = wealth[a]
        if wa < min_w:
            min_w = wa

    shift = 0.0
    if min_w <= 0.0:
        shift = -min_w + 1e-12

    for a in range(wealth.shape[0]):
        work[a] = wealth[a] + shift

    sorted_w = np.sort(work)
    s = 0.0
    sw = 0.0
    n = wealth.shape[0]
    for a in range(n):
        v = sorted_w[a]
        s += v
        sw += (a + 1.0) * v

    if s <= 0.0:
        return 0.0
    return (2.0 * sw) / (n * s) - (n + 1.0) / n


@njit
def run_universal_simulation(
    N,
    M_total,
    steps_mcs,
    lambda_arr,
    L_debt,
    r_save,
    r_toll,
    tau,
    tax_period_mcs,
    sample_every_mcs,
    prethermal_mcs,
    hist_min,
    hist_max,
    hist_n_bins,
    seed,
):
    """Ejecuta simulacion cinetica y devuelve observables macro.

    Parametros principales
    ----------------------
    r_toll : float
        Peaje friccional aplicado al flujo saliente de agentes con m<0.
        Si r_toll=0 se recupera el limite clasico conservativo.
    """
    np.random.seed(seed)

    wealth = np.full(N, M_total / N, dtype=np.float64)
    debt_floor = -L_debt
    if lambda_arr.shape[0] != N:
        raise ValueError("lambda_arr debe tener tamano N")

    if hist_n_bins < 2:
        hist_n_bins = 2
    if hist_max <= hist_min:
        hist_max = hist_min + 1.0

    hist_edges = np.linspace(hist_min, hist_max, hist_n_bins + 1)
    hist_accum = np.zeros(hist_n_bins, dtype=np.float64)
    n_hist_samples = 0.0

    n_samples = steps_mcs // sample_every_mcs + 1
    time_hist = np.zeros(n_samples, dtype=np.float64)
    gini_hist = np.zeros(n_samples, dtype=np.float64)
    money_hist = np.zeros(n_samples, dtype=np.float64)
    gini_work = np.empty(N, dtype=np.float64)

    max_abs_drift = 0.0
    idx = 0

    # 1) Pretermalizacion conservativa (sin friccion crediticia)
    for _ in range(prethermal_mcs):
        for _ in range(N):
            i = np.random.randint(0, N)
            j = np.random.randint(0, N)
            while i == j:
                j = np.random.randint(0, N)

            wi = wealth[i]
            wj = wealth[j]
            lam_i = lambda_arr[i]
            lam_j = lambda_arr[j]

            xi = wi + L_debt
            xj = wj + L_debt
            eps = np.random.rand()

            flow_i_to_j = (1.0 - eps) * (1.0 - lam_i) * xi
            flow_j_to_i = eps * (1.0 - lam_j) * xj
            d_ij = flow_j_to_i - flow_i_to_j

            wi_new = wi + d_ij
            wj_new = wj - d_ij

            if wi_new < debt_floor:
                wi_new = debt_floor
            if wj_new < debt_floor:
                wj_new = debt_floor

            wealth[i] = wi_new
            wealth[j] = wj_new

    # Estado inicial de observables
    time_hist[idx] = 0.0
    total_money = 0.0
    for a in range(N):
        total_money += wealth[a]
    money_hist[idx] = total_money
    gini_hist[idx] = _gini_from_wealth(wealth, gini_work)
    idx += 1

    # 2) Etapa dinamica principal
    for mcs in range(1, steps_mcs + 1):
        bank_profit = 0.0

        # N colisiones por MCS
        for _ in range(N):
            i = np.random.randint(0, N)
            j = np.random.randint(0, N)
            while i == j:
                j = np.random.randint(0, N)

            wi = wealth[i]
            wj = wealth[j]
            lam_i = lambda_arr[i]
            lam_j = lambda_arr[j]

            xi = wi + L_debt
            xj = wj + L_debt
            eps = np.random.rand()

            # Flujos microscópicos de la colision de Chakraborti.
            flow_i_to_j = (1.0 - eps) * (1.0 - lam_i) * xi
            flow_j_to_i = eps * (1.0 - lam_j) * xj

            d_ij = flow_j_to_i - flow_i_to_j
            wi_new = wi + d_ij
            wj_new = wj - d_ij

            # Fisica nueva: peaje asimetrico solo sobre flujo saliente desde deuda.
            if r_toll > 0.0:
                if wi < 0.0 and flow_i_to_j > 0.0:
                    toll_i = r_toll * flow_i_to_j
                    wi_new -= toll_i
                    bank_profit += toll_i
                if wj < 0.0 and flow_j_to_i > 0.0:
                    toll_j = r_toll * flow_j_to_i
                    wj_new -= toll_j
                    bank_profit += toll_j

            if wi_new < debt_floor:
                wi_new = debt_floor
            if wj_new < debt_floor:
                wj_new = debt_floor

            wealth[i] = wi_new
            wealth[j] = wj_new

        # Redistribucion del beneficio bancario sobre masa positiva.
        if bank_profit > 0.0:
            total_positive_wealth = 0.0
            for a in range(N):
                wa = wealth[a]
                if wa > 0.0:
                    total_positive_wealth += wa

            if total_positive_wealth > 0.0:
                for a in range(N):
                    wa = wealth[a]
                    if wa > 0.0:
                        wealth[a] = wa + bank_profit * (wa / total_positive_wealth)

        # Termino opcional de ahorro remunerado (apagado por defecto en regimenes finales).
        if r_save > 0.0:
            for a in range(N):
                wa = wealth[a]
                if wa > 0.0:
                    wealth[a] = wa * (1.0 + r_save)

        # Estado: impuesto progresivo simple sobre riqueza positiva.
        if tau > 0.0 and tax_period_mcs > 0 and (mcs % tax_period_mcs == 0):
            state_budget = 0.0
            for a in range(N):
                wa = wealth[a]
                if wa > 0.0:
                    tax = tau * wa
                    wealth[a] = wa - tax
                    state_budget += tax

            if state_budget > 0.0:
                rebate_state = state_budget / N
                for a in range(N):
                    wealth[a] += rebate_state

        # Barrera de deuda robusta ante redondeo.
        if L_debt > 0.0:
            for a in range(N):
                if wealth[a] < debt_floor:
                    wealth[a] = debt_floor

        # Drift absoluto de masa monetaria en agentes.
        total_money = 0.0
        for a in range(N):
            total_money += wealth[a]
        drift = total_money - M_total
        abs_drift = drift
        if abs_drift < 0.0:
            abs_drift = -abs_drift
        if abs_drift > max_abs_drift:
            max_abs_drift = abs_drift

        # Muestreo temporal macro e histograma estacionario.
        if mcs % sample_every_mcs == 0 and idx < n_samples:
            time_hist[idx] = mcs
            money_hist[idx] = total_money
            gini_hist[idx] = _gini_from_wealth(wealth, gini_work)

            hist_step, _ = np.histogram(wealth, bins=hist_edges)
            for b in range(hist_n_bins):
                hist_accum[b] += hist_step[b]
            n_hist_samples += 1.0

            idx += 1

    bin_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
    P_m = np.zeros(hist_n_bins, dtype=np.float64)

    if n_hist_samples > 0.0:
        for b in range(hist_n_bins):
            width = hist_edges[b + 1] - hist_edges[b]
            if width > 0.0:
                P_m[b] = hist_accum[b] / (n_hist_samples * N * width)

    return wealth, time_hist[:idx], gini_hist[:idx], money_hist[:idx], max_abs_drift, bin_centers, P_m


__all__ = ["run_universal_simulation"]
