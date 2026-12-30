# Ex. No. 4: Entropy, Cross-Entropy and KL Divergence
import numpy as np
import matplotlib.pyplot as plt

EPS = 1e-12   # avoids log(0)

def entropy(p):
    p = np.asarray(p, dtype=float)
    return max(0.0, float(-np.sum(p * np.log2(p + EPS))))

def cross_entropy(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    return float(-np.sum(p * np.log2(q + EPS)))

def kl_divergence(p, q):
    return cross_entropy(p, q) - entropy(p)

print("--- 1. Entropy (bits) ---")
for name, p in [("Fair coin", [0.5, 0.5]), ("Biased coin", [0.9, 0.1]),
                ("Certain event", [1.0, 0.0]), ("Fair die", [1/6] * 6)]:
    print(f"{name:15s} H = {entropy(p):.4f}")

print("\n--- 2. Cross-entropy and KL divergence (bits) ---")
P = [0.7, 0.2, 0.1]   # true distribution
for name, Q in [("Good model", [0.6, 0.3, 0.1]), ("Poor model", [0.1, 0.3, 0.6])]:
    print(f"{name}: H(P)={entropy(P):.4f}  H(P,Q)={cross_entropy(P, Q):.4f}  "
          f"KL(P||Q)={kl_divergence(P, Q):.4f}  KL(Q||P)={kl_divergence(Q, P):.4f}")

print("\n--- 3. Cross-entropy loss in classification (nats) ---")
def softmax(z):
    e = np.exp(z - np.max(z))   # subtract max for numerical stability
    return e / e.sum()

true_class = 0
for name, logits in [("Confident and correct", [4.0, 1.0, 0.5]),
                     ("Unsure", [1.0, 0.9, 0.8]),
                     ("Confident and wrong", [0.5, 4.0, 1.0])]:
    probs = softmax(np.array(logits))
    loss = -np.log(probs[true_class] + EPS)
    print(f"{name:22s} probs = {np.round(probs, 3)}  loss = {loss:.4f}")

# 4. Plots
p = np.linspace(0.001, 0.999, 200)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(p, [entropy([x, 1 - x]) for x in p])
ax[0].set_title("Binary entropy")
ax[0].set_xlabel("P(heads)")
ax[0].set_ylabel("Entropy (bits)")
for name, f in [("Cross-entropy", cross_entropy), ("KL divergence", kl_divergence)]:
    ax[1].plot(p, [f([0.7, 0.3], [q, 1 - q]) for q in p], label=name)
ax[1].axvline(0.7, linestyle="--", color="grey", label="q = p = 0.7")
ax[1].set_title("True distribution p = 0.7")
ax[1].set_xlabel("Predicted q")
ax[1].set_ylabel("Bits")
ax[1].legend()
for a in ax:
    a.grid(True)
plt.tight_layout()
plt.savefig("ex4_plot.png", dpi=150)
plt.show()
