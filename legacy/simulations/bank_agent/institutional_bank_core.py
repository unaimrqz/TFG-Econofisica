"""Core institucional para el modelo ABM con efectivo y cuenta bancaria.

Este core separa la fisica/microreglas de la capa de visualizacion.
Representa un sistema con:
- Efectivo individual.
- Cuenta bancaria individual (deposito > 0, deuda < 0).
- Liquidacion periodica de intereses con spread bancario.
- Intercambio entre agentes con posible uso de ahorros y credito.
- Politica fiscal opcional (impuesto y redistribucion uniforme).
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit
def gini_from_wealth(wealth_values: np.ndarray, work_buffer: np.ndarray) -> float:
    """Calcula Gini con corrimiento para soportar riqueza negativa."""
    n_agents = wealth_values.shape[0]

    min_w = wealth_values[0]
    for i in range(n_agents):
        wi = wealth_values[i]
        if wi < min_w:
            min_w = wi

    shift = 0.0
    if min_w <= 0.0:
        shift = -min_w + 1e-12

    for i in range(n_agents):
        work_buffer[i] = wealth_values[i] + shift

    ordered = np.sort(work_buffer)

    sum_vals = 0.0
    sum_weighted = 0.0
    for i in range(n_agents):
        v = ordered[i]
        sum_vals += v
        sum_weighted += (i + 1.0) * v

    if sum_vals <= 0.0:
        return 0.0

    return (2.0 * sum_weighted) / (n_agents * sum_vals) - (n_agents + 1.0) / n_agents


@njit
def run_institutional_bank_simulation(
    n_agents: int,
    d_initial: float,
    steps: int,
    liquidation_freq: int,
    r_dep: float,
    r_loan: float,
    p_transaction: float,
    p_bank_interaction: float,
    save_threshold: float,
    need_threshold: float,
    credit_limit: float,
    sample_every_steps: int,
    wealth_tax: float,
    tax_period_steps: int,
    redistribute_bank_margin: bool,
    seed: int,
):
    """Ejecuta una trayectoria ABM institucional y devuelve macrohistoriales.

    Devuelve:
    - cash, bank_account finales.
    - historiales temporales de Gini, M1, reservas, ratio y masa de deuda.
    - snapshots de riqueza neta en cada instante de muestreo (incluye t=0).
    """
    np.random.seed(seed)

    cash = np.full(n_agents, d_initial, dtype=np.float64)
    bank_account = np.zeros(n_agents, dtype=np.float64)  # >0 deposito, <0 deuda
    bank_reserves = 0.0

    n_samples = steps // sample_every_steps + 1
    time_history = np.zeros(n_samples, dtype=np.float64)
    gini_history = np.zeros(n_samples, dtype=np.float64)
    m1_history = np.zeros(n_samples, dtype=np.float64)
    reserve_history = np.zeros(n_samples, dtype=np.float64)
    debt_ratio_history = np.zeros(n_samples, dtype=np.float64)
    debt_total_history = np.zeros(n_samples, dtype=np.float64)
    wealth_snapshots = np.zeros((n_samples, n_agents), dtype=np.float64)

    wealth_buffer = np.empty(n_agents, dtype=np.float64)
    gini_work = np.empty(n_agents, dtype=np.float64)

    idx = 0

    # Estado inicial t=0
    positive_deposits = 0.0
    n_debtors = 0
    debt_total = 0.0
    for i in range(n_agents):
        acc = bank_account[i]
        if acc > 0.0:
            positive_deposits += acc
        elif acc < 0.0:
            n_debtors += 1
            debt_total += -acc

        wealth_i = cash[i] + acc
        wealth_buffer[i] = wealth_i
        wealth_snapshots[idx, i] = wealth_i

    time_history[idx] = 0.0
    m1_history[idx] = np.sum(cash) + positive_deposits
    reserve_history[idx] = bank_reserves
    gini_history[idx] = gini_from_wealth(wealth_buffer, gini_work)
    debt_ratio_history[idx] = n_debtors / n_agents
    debt_total_history[idx] = debt_total
    idx += 1

    for t in range(1, steps + 1):
        # 1) Liquidacion de intereses
        if liquidation_freq > 0 and t % liquidation_freq == 0:
            interests_paid = 0.0
            interests_collected = 0.0

            for i in range(n_agents):
                bal = bank_account[i]
                if bal > 0.0:
                    interest = bal * r_dep
                    bank_account[i] += interest
                    interests_paid += interest
                elif bal < 0.0:
                    interest = (-bal) * r_loan
                    bank_account[i] -= interest
                    interests_collected += interest

            margin = interests_collected - interests_paid
            bank_reserves += margin

            if redistribute_bank_margin and margin > 0.0:
                total_pos_dep = 0.0
                for i in range(n_agents):
                    if bank_account[i] > 0.0:
                        total_pos_dep += bank_account[i]

                if total_pos_dep > 0.0:
                    for i in range(n_agents):
                        if bank_account[i] > 0.0:
                            bonus = margin * (bank_account[i] / total_pos_dep)
                            bank_account[i] += bonus
                            bank_reserves -= bonus

        # 2) Intercambio / decision individual
        i = np.random.randint(0, n_agents)
        decision = np.random.rand()

        # A) Transaccion entre agentes
        if decision < p_transaction:
            j = np.random.randint(0, n_agents)
            while i == j:
                j = np.random.randint(0, n_agents)

            amount = np.random.rand() * np.mean(cash)
            total_capacity = cash[i] + bank_account[i] + credit_limit

            if total_capacity >= amount:
                if cash[i] >= amount:
                    cash[i] -= amount
                    cash[j] += amount
                else:
                    deficit = amount - cash[i]

                    # Retirada de ahorros
                    if bank_account[i] > 0.0:
                        withdrawal = bank_account[i] if bank_account[i] < deficit else deficit
                        bank_account[i] -= withdrawal
                        cash[i] += withdrawal
                        bank_reserves -= withdrawal
                        deficit -= withdrawal

                    # Prestamo explicito
                    debt_capacity = credit_limit + bank_account[i]
                    if deficit > 0.0 and debt_capacity > 0.0:
                        loan = debt_capacity if debt_capacity < deficit else deficit
                        bank_account[i] -= loan
                        cash[i] += loan
                        bank_reserves -= loan
                        deficit -= loan

                    paid = amount - deficit
                    if paid > 0.0:
                        cash[i] -= paid
                        cash[j] += paid

        # B) Interaccion voluntaria con banco
        elif decision < (p_transaction + p_bank_interaction):
            if cash[i] > save_threshold:
                excess = cash[i] - save_threshold
                cash[i] -= excess
                bank_account[i] += excess
                bank_reserves += excess

            elif cash[i] < need_threshold and bank_account[i] > 0.0:
                missing = need_threshold - cash[i]
                withdrawal = bank_account[i] if bank_account[i] < missing else missing
                bank_account[i] -= withdrawal
                cash[i] += withdrawal
                bank_reserves -= withdrawal

        # 3) Estado: impuesto a riqueza y redistribucion uniforme
        if wealth_tax > 0.0 and tax_period_steps > 0 and t % tax_period_steps == 0:
            tax_pool = 0.0
            for k in range(n_agents):
                wealth_k = cash[k] + bank_account[k]
                if wealth_k > 0.0:
                    tax = wealth_tax * wealth_k
                    if cash[k] >= tax:
                        cash[k] -= tax
                    else:
                        remaining = tax - cash[k]
                        cash[k] = 0.0
                        bank_account[k] -= remaining
                    tax_pool += tax

            if tax_pool > 0.0:
                rebate = tax_pool / n_agents
                for k in range(n_agents):
                    cash[k] += rebate

        # 4) Muestreo macro
        if t % sample_every_steps == 0 and idx < n_samples:
            pos_dep = 0.0
            n_debtors = 0
            debt_total = 0.0
            for k in range(n_agents):
                acc = bank_account[k]
                if acc > 0.0:
                    pos_dep += acc
                elif acc < 0.0:
                    n_debtors += 1
                    debt_total += -acc

                wealth_k = cash[k] + acc
                wealth_buffer[k] = wealth_k
                wealth_snapshots[idx, k] = wealth_k

            time_history[idx] = t
            m1_history[idx] = np.sum(cash) + pos_dep
            reserve_history[idx] = bank_reserves
            gini_history[idx] = gini_from_wealth(wealth_buffer, gini_work)
            debt_ratio_history[idx] = n_debtors / n_agents
            debt_total_history[idx] = debt_total
            idx += 1

    return (
        cash,
        bank_account,
        time_history[:idx],
        gini_history[:idx],
        m1_history[:idx],
        reserve_history[:idx],
        debt_ratio_history[:idx],
        debt_total_history[:idx],
        wealth_snapshots[:idx],
    )


__all__ = ["run_institutional_bank_simulation"]
