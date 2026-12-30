# Ex. No. 3: Probability Distributions and Bayes' Theorem
from math import comb, exp, factorial
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
N = 10000

print("--- 1. Probability distributions (theory vs simulation) ---")
samples = {
    "Bernoulli (p=0.3)": (rng.binomial(1, 0.3, N), 0.3, 0.3 * 0.7),
    "Binomial (n=10, p=0.5)": (rng.binomial(10, 0.5, N), 5, 2.5),
    "Poisson (lambda=4)": (rng.poisson(4, N), 4, 4),
    "Uniform (0, 1)": (rng.uniform(0, 1, N), 0.5, 1 / 12),
    "Normal (mu=0, sigma=1)": (rng.normal(0, 1, N), 0, 1),
}
for name, (s, mean, var) in samples.items():
    print(f"{name:24s} mean: {mean:.4f} / {s.mean():.4f}   "
          f"variance: {var:.4f} / {s.var():.4f}")

print("\nP(X=5), Binomial(10, 0.5):", round(comb(10, 5) * 0.5**10, 4))
print("P(X=2), Poisson(4):", round(exp(-4) * 4**2 / factorial(2), 4))

print("\n--- 2. Bayes' theorem: disease testing ---")
prior = 0.01          # P(D)
sensitivity = 0.95    # P(+ | D)
specificity = 0.90    # P(- | not D)

evidence = sensitivity * prior + (1 - specificity) * (1 - prior)   # P(+)
posterior = sensitivity * prior / evidence                         # P(D | +)
print("P(positive):", round(evidence, 4))
print("P(disease | positive):", round(posterior, 4))

# Check by simulation
M = 1_000_000
disease = rng.random(M) < prior
positive = np.where(disease, rng.random(M) < sensitivity,
                    rng.random(M) < 1 - specificity)
print("Simulated P(disease | positive):", round(float(disease[positive].mean()), 4))

# A second independent positive test: old posterior becomes the new prior
second = sensitivity * posterior / (
    sensitivity * posterior + (1 - specificity) * (1 - posterior))
print("P(disease | two positives):", round(second, 4))

# 3. Plots
fig, ax = plt.subplots(2, 3, figsize=(13, 7))
for a, (name, (s, _, _)) in zip(ax.flat, samples.items()):
    if np.issubdtype(s.dtype, np.integer):
        values, counts = np.unique(s, return_counts=True)
        a.bar(values, counts / N)
        a.set_ylabel("Probability")
    else:
        a.hist(s, bins=30, density=True)
        a.set_ylabel("Density")
    a.set_title(name)
ax[1, 2].bar(["Prior", "After 1 test", "After 2 tests"],
             [prior, posterior, second])
ax[1, 2].set_title("Bayesian update")
ax[1, 2].set_ylabel("P(disease)")
plt.tight_layout()
plt.savefig("ex3_plot.png", dpi=150)
plt.show()
