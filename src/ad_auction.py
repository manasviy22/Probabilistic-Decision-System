
import os
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def simulate_auction(num_bidders=5, rounds=1000, strategy="second_price", bid_low=50, bid_high=200, seed=42):
    rng = np.random.default_rng(seed)
    payments = []
    for _ in range(rounds):
        bids = rng.integers(bid_low, bid_high+1, size=num_bidders)
        winner = np.argmax(bids)
        if strategy == "first_price":
            payment = bids[winner]
        else:
            payment = np.partition(bids, -2)[-2]  # second highest
        payments.append(payment)
    return np.array(payments)

def run_and_plot():
    p_first = simulate_auction(strategy="first_price")
    p_second = simulate_auction(strategy="second_price")

    # Simple comparison: mean payment
    print("Mean payment (first-price):", p_first.mean())
    print("Mean payment (second-price):", p_second.mean())

    # Plot distributions
    plt.figure()
    plt.hist(p_first, bins=20, alpha=0.6, label="First Price", density=True)
    plt.hist(p_second, bins=20, alpha=0.6, label="Second Price", density=True)
    plt.legend()
    plt.title("Payment Distribution: First vs Second Price Auction")
    out_path = os.path.join(RESULTS_DIR, "auction_payments.png")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved plot to {out_path}")

if __name__ == "__main__":
    run_and_plot()
