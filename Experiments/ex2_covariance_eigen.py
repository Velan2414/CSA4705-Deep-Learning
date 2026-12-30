# Ex. No. 2: Covariance, Eigenvalues and Eigenvectors Analysis
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# 1. Dataset: 10 samples, 2 features
X = np.array([[2.5, 2.4], [0.5, 0.7], [2.2, 2.9], [1.9, 2.2], [3.1, 3.0],
              [2.3, 2.7], [2.0, 1.6], [1.0, 1.1], [1.5, 1.6], [1.1, 0.9]])

# 2. Mean centring
mean = X.mean(axis=0)
Xc = X - mean
print("Mean:", mean)

# 3. Covariance matrix (formula and NumPy check)
C = (Xc.T @ Xc) / (len(X) - 1)
print("Covariance matrix:\n", C)
print("Matches np.cov:", np.allclose(C, np.cov(X, rowvar=False)))

# 4. Eigenvalues and eigenvectors, largest first
values, vectors = np.linalg.eigh(C)
order = np.argsort(values)[::-1]
values, vectors = values[order], vectors[:, order]
print("Eigenvalues:", values)
print("Eigenvectors (columns):\n", vectors)

# 5. Verification: C v = lambda v
for i in range(len(values)):
    ok = np.allclose(C @ vectors[:, i], values[i] * vectors[:, i])
    print(f"C v{i+1} = lambda{i+1} v{i+1}:", ok)

# 6. Explained variance
ratio = values / values.sum()
print("Explained variance ratio (%):", ratio * 100)

# 7. PCA: project from 2D to 1D and reconstruct
Z = Xc @ vectors[:, :1]
X_rec = Z @ vectors[:, :1].T + mean
print("Projected data:", Z.ravel())
print("Reconstruction MSE:", round(float(np.mean((X - X_rec) ** 2)), 4))

# 8. Plot
plt.figure(figsize=(6, 6))
plt.scatter(X[:, 0], X[:, 1], label="Original data")
plt.scatter(X_rec[:, 0], X_rec[:, 1], marker="x", label="Projection on PC1")
for i, colour in enumerate(["red", "green"]):
    end = mean + vectors[:, i] * np.sqrt(values[i]) * 2
    plt.annotate("", xy=end, xytext=mean,
                 arrowprops=dict(arrowstyle="->", color=colour, lw=2))
    plt.text(end[0], end[1], f"PC{i+1}", color=colour)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Eigenvectors of the covariance matrix")
plt.axis("equal")
plt.legend()
plt.grid(True)
plt.savefig("ex2_plot.png", dpi=150)
plt.show()
