# Ex. No. 5: Bias-Variance, Overfitting and Underfitting Analysis
import numpy as np
from numpy.polynomial import Polynomial
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
NOISE = 0.25

def true_fn(x):
    return np.sin(2 * np.pi * x)

def make_data(n):
    x = rng.uniform(0, 1, n)
    return x, true_fn(x) + rng.normal(0, NOISE, n)

def mse(model, x, y):
    return float(np.mean((model(x) - y) ** 2))

# 1. Training and test error for different model complexity
x_train, y_train = make_data(30)
x_test, y_test = make_data(500)
degrees = range(1, 13)
train_err, test_err = [], []
print("Degree  Train MSE  Test MSE")
for d in degrees:
    m = Polynomial.fit(x_train, y_train, d, domain=[0, 1])
    train_err.append(mse(m, x_train, y_train))
    test_err.append(mse(m, x_test, y_test))
    print(f"{d:4d}    {train_err[-1]:.4f}     {test_err[-1]:.4f}")

# 2. Bias-variance estimate over 200 training sets
#    (same x positions each time, new random noise)
x_fixed = np.linspace(0, 1, 30)
grid = np.linspace(0.05, 0.95, 100)
bias2, variance = [], []
for d in degrees:
    preds = np.array([Polynomial.fit(x_fixed,
                      true_fn(x_fixed) + rng.normal(0, NOISE, 30),
                      d, domain=[0, 1])(grid)
                      for _ in range(200)])
    bias2.append(float(np.mean((preds.mean(axis=0) - true_fn(grid)) ** 2)))
    variance.append(float(np.mean(preds.var(axis=0))))
print("\nDegree  Bias^2    Variance")
for d, b, v in zip(degrees, bias2, variance):
    print(f"{d:4d}    {b:.4f}    {v:.4f}")

# 3. Plots
fig, ax = plt.subplots(2, 3, figsize=(13, 8))
xs = np.linspace(0, 1, 300)
for a, d, title in zip(ax[0], [1, 4, 12],
                       ["Underfitting", "Good fit", "Overfitting"]):
    m = Polynomial.fit(x_train, y_train, d, domain=[0, 1])
    a.scatter(x_train, y_train, s=20, label="Training data")
    a.plot(xs, true_fn(xs), "--", label="True function")
    a.plot(xs, m(xs), label="Model")
    a.set_ylim(-2, 2)
    a.set_title(f"{title} (degree {d})")
    a.legend(fontsize=8)

ax[1, 0].plot(degrees, train_err, marker="o", label="Train MSE")
ax[1, 0].plot(degrees, test_err, marker="o", label="Test MSE")
ax[1, 0].set_title("Error vs complexity")
ax[1, 1].plot(degrees, bias2, marker="o", label="Bias^2")
ax[1, 1].plot(degrees, variance, marker="o", label="Variance")
ax[1, 1].set_title("Bias-variance trade-off")
for a in ax[1, :2]:
    a.set_yscale("log")
    a.set_xlabel("Polynomial degree")
    a.legend()

# 4. Remedy for overfitting: ridge (L2) regularisation
def features(x, d=12):
    return np.vander(2 * x - 1, d + 1, increasing=True)

lams = np.logspace(-6, 1, 30)
ridge_err = []
for lam in lams:
    F = features(x_train)
    penalty = lam * np.eye(F.shape[1])
    penalty[0, 0] = 0                       # do not penalise the bias term
    w = np.linalg.solve(F.T @ F + penalty, F.T @ y_train)
    ridge_err.append(float(np.mean((features(x_test) @ w - y_test) ** 2)))
ax[1, 2].semilogx(lams, ridge_err)
ax[1, 2].set_title("Ridge on degree 12")
ax[1, 2].set_xlabel("lambda")
ax[1, 2].set_ylabel("Test MSE")

best = int(np.argmin(ridge_err))
print(f"\nDegree 12 test MSE without ridge: {test_err[-1]:.4f}")
print(f"With ridge (lambda={lams[best]:.2g}): {ridge_err[best]:.4f}")
# Note: lambda is picked on test data only to illustrate the effect.
# In a real project, choose it on a separate validation set.

plt.tight_layout()
plt.savefig("ex5_plot.png", dpi=150)
plt.show()
