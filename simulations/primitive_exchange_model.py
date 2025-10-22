import numpy as np
import matplotlib.pyplot as plt

# Parameters
n_agents = 500
initial_money = 1000
n_transactions= 2_000
delta_m = 1 # Fixed amount exchanged

# Initialize agents' money
money=np.full(n_agents, initial_money,)

print("----Initial State----")
print(f"Total Money: {np.sum(money)}")
print(f"number of agents: {n_agents}")

# Simulation loop
print("Starting transactions...")
for _ in range(n_transactions):
    payer_idx, receiver_idx = np.random.choice(n_agents, 2, replace=False)

    if money[payer_idx] >= delta_m:
        money[payer_idx] -= delta_m
        money[receiver_idx] += delta_m

print ("\n----Results----")
print(f"Total Money: {np.sum(money)}")

# Plotting with improved visualization
plt.figure(figsize=(10, 6))
plt.hist(money, bins=50, density=True, alpha=0.7, color='blue', label='Simulación')
plt.xlabel('Dinero')
plt.ylabel('Densidad de probabilidad')              
plt.title('Distribución del dinero entre agentes')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

# Statistical Analysis
print("\n----Statistical Analysis----")
print(f"Mean money: {np.mean(money):.2f}")
print(f"Median money: {np.median(money):.2f}")
print(f"Std deviation: {np.std(money):.2f}")
