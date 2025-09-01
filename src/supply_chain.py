
import os
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def simulate_supply_chain(n=1000, demand_lambda=200, supply_mu=210, supply_sigma=15, seed=42):
    rng = np.random.default_rng(seed)
    demand = rng.poisson(demand_lambda, n)
    supply = rng.normal(supply_mu, supply_sigma, n)
    shortages = (demand > supply).mean()
    return demand, supply, shortages

def run_and_plot():
    demand, supply, shortage_prob = simulate_supply_chain()
    print("Probability of Stock Shortage (%):", round(shortage_prob*100, 2))

    # KDE-like simple plot via hist overlay (no seaborn)
    plt.figure()
    plt.hist(demand, bins=30, density=True, alpha=0.6, label="Demand")
    plt.hist(supply, bins=30, density=True, alpha=0.6, label="Supply")
    plt.legend()
    plt.title("Supply vs Demand Distribution")
    out_path = os.path.join(RESULTS_DIR, "supply_vs_demand.png")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved plot to {out_path}")

if __name__ == "__main__":
    run_and_plot()
