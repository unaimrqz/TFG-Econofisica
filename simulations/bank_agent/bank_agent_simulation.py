# bank_agent_simulation.py
# Modelo ABM realista con banco, prestamos explicitos e intereses.

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numba import njit

try:
    from utils.figure_style import COLORS, set_custom_style
except ModuleNotFoundError:
    COLORS = {
        "blue": "#1f77b4",
        "red": "#d62728",
        "green": "#2ca02c",
        "orange": "#ff7f0e",
    }

    def set_custom_style(font_scale=1.0):
        plt.rcdefaults()
        plt.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Times New Roman", "Times"],
                "font.size": 10 * font_scale,
                "axes.labelsize": 11 * font_scale,
                "legend.fontsize": 9 * font_scale,
                "xtick.labelsize": 9 * font_scale,
                "ytick.labelsize": 9 * font_scale,
                "figure.dpi": 300,
                "savefig.dpi": 300,
                "savefig.bbox": "tight",
                "axes.spines.top": False,
                "axes.spines.right": False,
            }
        )


@njit
def calculate_gini(wealth_values: np.ndarray) -> float:
    """Calcula el indice de Gini con la formula pedida.

    G = (2 * sum_weighted) / (N * sum_vals) - (N + 1) / N
    """
    n_agents = wealth_values.shape[0]

    min_w = wealth_values[0]
    for i in range(n_agents):
        wi = wealth_values[i]
        if wi < min_w:
            min_w = wi

    shift = 0.0
    if min_w <= 0.0:
        shift = -min_w + 1e-12

    shifted = np.empty(n_agents, dtype=np.float64)
    for i in range(n_agents):
        shifted[i] = wealth_values[i] + shift

    ordered = np.sort(shifted)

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
def execute_bank_abm(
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
    """ABM con agentes, cuenta bancaria, credito explicito, intereses e impuesto opcional."""
    np.random.seed(seed)

    cash = np.full(n_agents, d_initial, dtype=np.float64)
    bank_account = np.zeros(n_agents, dtype=np.float64)  # >0 deposito, <0 deuda
    bank_reserves = 0.0

    n_samples = steps // sample_every_steps + 1
    time_history = np.zeros(n_samples, dtype=np.float64)
    m1_history = np.zeros(n_samples, dtype=np.float64)
    reserve_history = np.zeros(n_samples, dtype=np.float64)
    gini_history = np.zeros(n_samples, dtype=np.float64)

    wealth_buffer = np.empty(n_agents, dtype=np.float64)

    idx = 0

    # Estado inicial t=0
    positive_deposits = 0.0
    for i in range(n_agents):
        acc = bank_account[i]
        if acc > 0.0:
            positive_deposits += acc
        wealth_buffer[i] = cash[i] + acc

    time_history[idx] = 0.0
    m1_history[idx] = np.sum(cash) + positive_deposits
    reserve_history[idx] = bank_reserves
    gini_history[idx] = calculate_gini(wealth_buffer)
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

            # Opcion escenario B: transferir margen neto a depositantes.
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

        # 4) Muestreo periodico del Gini y macro variables
        if t % sample_every_steps == 0 and idx < n_samples:
            pos_dep = 0.0
            for k in range(n_agents):
                acc = bank_account[k]
                if acc > 0.0:
                    pos_dep += acc
                wealth_buffer[k] = cash[k] + acc

            time_history[idx] = t
            m1_history[idx] = np.sum(cash) + pos_dep
            reserve_history[idx] = bank_reserves
            gini_history[idx] = calculate_gini(wealth_buffer)
            idx += 1

    return (
        cash,
        bank_account,
        time_history[:idx],
        m1_history[:idx],
        reserve_history[:idx],
        gini_history[:idx],
    )


def run_scenarios() -> None:
    print("--- Iniciando simulaciones ABM (Modelo A) ---")

    # Base comun del ABM realista.
    num_agents = 1000
    money_initial = 1000.0
    sim_steps = 500_000

    base = {
        "n_agents": num_agents,
        "d_initial": money_initial,
        "steps": sim_steps,
        "liquidation_freq": 100,
        "p_transaction": 0.9,
        "p_bank_interaction": 0.1,
        "save_threshold": 0.8 * money_initial,
        "need_threshold": 0.2 * money_initial,
        "credit_limit": 5.0 * money_initial,
        "sample_every_steps": 2500,
        "tax_period_steps": 100,
    }

    # Escenario (b): cambiar a True para transferir margen bancario a ahorradores.
    transfer_margin_to_depositors = False

    scenarios = [
        {
            "name": "Referencia_sin_interes",
            "r_dep": 0.0,
            "r_loan": 0.0,
            "wealth_tax": 0.0,
            "redistribute_bank_margin": False,
            "p_bank_interaction": 0.0,
            "seed": 20260421,
            "color": COLORS["blue"],
        },
        {
            "name": "Banco_Asimetrico",
            "r_dep": 0.000005,
            "r_loan": 0.000025,
            "wealth_tax": 0.0,
            "redistribute_bank_margin": transfer_margin_to_depositors,
            "p_bank_interaction": 0.1,
            "seed": 20260422,
            "color": COLORS["red"],
        },
        {
            "name": "Banco_Estado",
            "r_dep": 0.000005,
            "r_loan": 0.000025,
            "wealth_tax": 0.03,
            "redistribute_bank_margin": transfer_margin_to_depositors,
            "p_bank_interaction": 0.1,
            "seed": 20260423,
            "color": COLORS["green"],
        },
    ]

    results = []
    t0 = time.time()

    for scenario in scenarios:
        print(f"\n>> Escenario: {scenario['name']}")
        start = time.time()

        cash_f, account_f, t_hist, m1_hist, res_hist, gini_hist = execute_bank_abm(
            n_agents=base["n_agents"],
            d_initial=base["d_initial"],
            steps=base["steps"],
            liquidation_freq=base["liquidation_freq"],
            r_dep=scenario["r_dep"],
            r_loan=scenario["r_loan"],
            p_transaction=base["p_transaction"],
            p_bank_interaction=scenario["p_bank_interaction"],
            save_threshold=base["save_threshold"],
            need_threshold=base["need_threshold"],
            credit_limit=base["credit_limit"],
            sample_every_steps=base["sample_every_steps"],
            wealth_tax=scenario["wealth_tax"],
            tax_period_steps=base["tax_period_steps"],
            redistribute_bank_margin=scenario["redistribute_bank_margin"],
            seed=scenario["seed"],
        )

        debt_ratio = np.mean(account_f < 0.0)

        results.append(
            {
                "name": scenario["name"],
                "time": t_hist,
                "gini": gini_hist,
                "m1": m1_hist,
                "reserves": res_hist,
                "final_gini": float(gini_hist[-1]),
                "debt_ratio": float(debt_ratio),
                "color": scenario["color"],
            }
        )

        print(f"   Gini final: {gini_hist[-1]:.4f}")
        print(f"   Fraccion deudores: {debt_ratio:.3%}")
        print(f"   Tiempo escenario: {time.time() - start:.2f} s")

    print(f"\nTiempo total simulaciones: {time.time() - t0:.2f} s")

    # Plot comparativo obligatorio de evolucion del Gini
    set_custom_style(font_scale=1.0)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    for res in results:
        ax.plot(
            res["time"],
            res["gini"],
            lw=2.0,
            color=res["color"],
            label=f"{res['name']} (Gf={res['final_gini']:.3f})",
        )

    ax.set_title("Evolucion comparativa del indice de Gini (ABM)")
    ax.set_xlabel("Tiempo (pasos de simulacion)")
    ax.set_ylabel("Indice de Gini")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="best")

    fig.tight_layout()

    out_dir = Path(__file__).resolve().parents[2] / "results" / "plots" / "bank_agent"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "abm_gini_comparative.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "abm_gini_comparative.svg", bbox_inches="tight")
    fig.savefig(out_dir / "abm_gini_comparative.pdf", bbox_inches="tight")
    plt.close(fig)

    print("\nGuardado: abm_gini_comparative.(png|svg|pdf)")
    print(f"Ruta: {out_dir}")


if __name__ == "__main__":
    run_scenarios()
