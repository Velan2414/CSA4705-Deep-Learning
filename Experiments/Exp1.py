# Ex. No. 1: Vector and Matrix Operations for Deep Learning
import numpy as np

np.set_printoptions(precision=4, suppress=True)

print("--- 1. Vector operations ---")
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print("a =", a)
print("b =", b)
print("Addition:", a + b)
print("Subtraction:", a - b)
print("Scalar multiplication:", 3 * a)
print("Element-wise product:", a * b)
print("Dot product:", np.dot(a, b))
print("L1 norm of a:", np.linalg.norm(a, 1))
print("L2 norm of a:", round(float(np.linalg.norm(a)), 4))

print("\n--- 2. Matrix operations ---")
A = np.array([[2, 1], [1, 3]])
B = np.array([[4, 0], [2, 5]])
print("A =\n", A)
print("B =\n", B)
print("A + B =\n", A + B)
print("A - B =\n", A - B)
print("Hadamard product A * B =\n", A * B)
print("Matrix product A @ B =\n", A @ B)
print("Transpose of A =\n", A.T)
print("Determinant of A:", round(float(np.linalg.det(A)), 4))
print("Rank of A:", np.linalg.matrix_rank(A))
print("Inverse of A =\n", np.linalg.inv(A))
values, vectors = np.linalg.eigh(A)   # eigh: for symmetric matrices
print("Eigenvalues of A:", values)
print("Eigenvectors of A =\n", vectors)

print("\n--- 3. Broadcasting ---")
M = np.array([[1, 2, 3], [4, 5, 6]])
bias = np.array([10, 20, 30])
print("M + bias =\n", M + bias)

print("\n--- 4. Application: forward pass of a dense layer ---")
X = np.array([[0.5, 1.0, -1.5],    # sample 1
              [1.0, -0.5, 2.0]])   # sample 2
W = np.array([[0.2, -0.4],
              [0.7, 0.1],
              [-0.3, 0.5]])        # 3 inputs, 2 neurons
c = np.array([0.1, -0.2])          # bias

Z = X @ W + c                      # linear transformation
relu = np.maximum(0, Z)
sigmoid = 1 / (1 + np.exp(-Z))

print("Shapes: X", X.shape, "W", W.shape, "Z", Z.shape)
print("Z = XW + b =\n", Z)
print("ReLU(Z) =\n", relu)
print("Sigmoid(Z) =\n", sigmoid)
