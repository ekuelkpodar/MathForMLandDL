# Module 1.5: Eigendecomposition

## Overview

Eigendecomposition reveals the **intrinsic directions** of a linear transformation - directions that are merely scaled, not rotated. This concept is fundamental to PCA, graph algorithms, Markov chains, and understanding optimization landscapes.

---

## 🎯 Learning Objectives

- ✅ Understand eigenvectors as invariant directions
- ✅ Compute eigenvalues and eigenvectors
- ✅ Diagonalize matrices via eigendecomposition
- ✅ Interpret eigenvalues geometrically and dynamically
- ✅ Apply to ML: PCA, spectral clustering, power iteration
- ✅ Recognize when eigendecomposition exists

---

## 1. What are Eigenvalues and Eigenvectors?

### Definition

For square matrix **A** ∈ ℝⁿˣⁿ:

**Eigenvector** v (≠ 0) and **eigenvalue** λ satisfy:

```
Av = λv
```

**Interpretation**: Transformation A acts as **pure scaling** in direction v.

### Geometric Meaning

When you apply A to eigenvector v:
- **Direction preserved** (or reversed if λ < 0)
- **Length scaled** by factor |λ|

```python
import numpy as np

# Matrix with clear eigenvector
A = np.array([[3, 0],
              [0, 2]])

v1 = np.array([1, 0])  # Eigenvector with λ₁ = 3
v2 = np.array([0, 1])  # Eigenvector with λ₂ = 2

print(f"Av₁ = {A @ v1} = {3 * v1} = 3v₁ ✓")
print(f"Av₂ = {A @ v2} = {2 * v2} = 2v₂ ✓")
```

### Visualization

See [eigenvectors.png](/visualizations/eigenvectors.png) - shows how eigenvectors maintain direction under transformation while other vectors rotate.

---

## 2. Computing Eigenvalues

### Characteristic Equation

**Key insight**: Av = λv ⟺ (A - λI)v = 0

For non-trivial solution v ≠ 0:
```
det(A - λI) = 0
```

This is the **characteristic polynomial**.

### Example: 2×2 Matrix

```python
A = np.array([[4, 1],
              [2, 3]])

# Characteristic polynomial: det(A - λI) = 0
# det([[4-λ, 1], [2, 3-λ]]) = 0
# (4-λ)(3-λ) - 2 = 0
# λ² - 7λ + 10 = 0
# (λ - 5)(λ - 2) = 0

# Eigenvalues: λ₁ = 5, λ₂ = 2

# Verify with NumPy
eigenvalues = np.linalg.eigvals(A)
print(f"Eigenvalues: {eigenvalues}")  # [5, 2]
```

### Properties of Eigenvalues

1. **Sum of eigenvalues = trace(A)**
   ```
   λ₁ + λ₂ + ... + λₙ = tr(A) = a₁₁ + a₂₂ + ... + aₙₙ
   ```

2. **Product of eigenvalues = det(A)**
   ```
   λ₁ · λ₂ · ... · λₙ = det(A)
   ```

3. **Eigenvalues of A^k**
   If Av = λv, then Aᵏv = λᵏv

4. **Eigenvalues of A⁻¹**
   If Av = λv and A invertible, then A⁻¹v = (1/λ)v

5. **Eigenvalues of A + cI**
   Shifts all eigenvalues by c

---

## 3. Computing Eigenvectors

### Finding Eigenvectors

Once eigenvalue λ is known, solve:
```
(A - λI)v = 0
```

This is a null space problem!

### Example

```python
A = np.array([[4, 1],
              [2, 3]])

# For λ₁ = 5:
# (A - 5I)v = 0
# [[-1, 1], [2, -2]]v = 0
# -v₁ + v₂ = 0 → v₂ = v₁

# Eigenvector: v₁ = [1, 1]ᵀ (or any scalar multiple)

# For λ₂ = 2:
# (A - 2I)v = 0
# [[2, 1], [2, 1]]v = 0
# 2v₁ + v₂ = 0 → v₂ = -2v₁

# Eigenvector: v₂ = [1, -2]ᵀ

# Verify
lambda1, lambda2 = 5, 2
v1 = np.array([1, 1])
v2 = np.array([1, -2])

print(f"Av₁ = {A @ v1}, λ₁v₁ = {lambda1 * v1}")
print(f"Av₂ = {A @ v2}, λ₂v₂ = {lambda2 * v2}")

# Using NumPy (returns normalized eigenvectors)
eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"\nNumPy eigenvalues: {eigenvalues}")
print(f"NumPy eigenvectors:\n{eigenvectors}")
```

### Eigenvector Properties

1. **Not unique**: Any scalar multiple cv is also an eigenvector
2. **Usually normalized**: ||v|| = 1 for convenience
3. **Eigenvectors for different λ are linearly independent**
4. **For symmetric A: eigenvectors are orthogonal**

---

## 4. Eigendecomposition (Diagonalization)

### Theorem: Diagonalization

If A has n linearly independent eigenvectors v₁, ..., vₙ with eigenvalues λ₁, ..., λₙ:

```
A = VΛV⁻¹
```

where:
- V = [v₁ | v₂ | ... | vₙ] (eigenvector matrix)
- Λ = diag(λ₁, λ₂, ..., λₙ) (diagonal eigenvalue matrix)

### Verification

```
AV = V Λ
```

Proof:
```
AV = A[v₁ | v₂ | ... | vₙ]
   = [Av₁ | Av₂ | ... | Avₙ]
   = [λ₁v₁ | λ₂v₂ | ... | λₙvₙ]
   = [v₁ | v₂ | ... | vₙ] diag(λ₁, λ₂, ..., λₙ)
   = VΛ
```

### Example

```python
A = np.array([[4, 1],
              [2, 3]])

eigenvalues, V = np.linalg.eig(A)
Lambda = np.diag(eigenvalues)

print(f"V (eigenvectors):\n{V}")
print(f"\nΛ (eigenvalues):\n{Lambda}")

# Reconstruct A
A_reconstructed = V @ Lambda @ np.linalg.inv(V)
print(f"\nA = VΛV⁻¹:\n{A_reconstructed}")
print(f"Original A:\n{A}")
print(f"Close? {np.allclose(A, A_reconstructed)}")
```

### When Does Diagonalization Exist?

**A is diagonalizable** if and only if it has n linearly independent eigenvectors.

**Always diagonalizable**:
- Symmetric matrices (A = Aᵀ)
- Matrices with n distinct eigenvalues
- Normal matrices (AAᵀ = AᵀA)

**May not be diagonalizable**:
- Repeated eigenvalues with too few eigenvectors
- Example: [[1, 1], [0, 1]] (Jordan form needed)

---

## 5. Special Cases

### Symmetric Matrices

**Spectral Theorem**: Every symmetric matrix A has:
1. **Real eigenvalues**
2. **Orthogonal eigenvectors**
3. **Orthogonal diagonalization**: A = QΛQᵀ where Q is orthogonal

```python
# Symmetric matrix
A = np.array([[2, 1],
              [1, 2]])

eigenvalues, Q = np.linalg.eigh(A)  # Use eigh for symmetric
Lambda = np.diag(eigenvalues)

print(f"Eigenvalues: {eigenvalues}")  # All real
print(f"Eigenvectors:\n{Q}")

# Verify orthogonality
print(f"\nQᵀQ =\n{Q.T @ Q}")  # Should be identity
print(f"Is orthogonal? {np.allclose(Q.T @ Q, np.eye(2))}")

# Reconstruct
A_reconstructed = Q @ Lambda @ Q.T  # Note: Qᵀ instead of Q⁻¹
print(f"\nA = QΛQᵀ:\n{A_reconstructed}")
```

### Positive Definite Matrices

**Definition**: A is positive definite if:
```
xᵀAx > 0  for all x ≠ 0
```

**Equivalent conditions**:
- All eigenvalues > 0
- All pivots > 0
- Has Cholesky decomposition A = LLᵀ

**Applications**:
- Hessian at local minimum
- Covariance matrices
- Kernel matrices in SVM

### Orthogonal Matrices

**Definition**: Q is orthogonal if QᵀQ = I

**Eigenvalue properties**:
- All eigenvalues have |λ| = 1
- Eigenvalues come in complex conjugate pairs (if complex)
- Preserves lengths and angles

**Examples**: Rotation matrices, reflection matrices

---

## 6. Powers and Functions of Matrices

### Matrix Powers

**Using eigendecomposition**:
```
Aᵏ = VΛᵏV⁻¹ = V diag(λ₁ᵏ, λ₂ᵏ, ..., λₙᵏ) V⁻¹
```

**Much faster than repeated multiplication!**

```python
A = np.array([[2, 1],
              [1, 2]])

# Compute A^10
# Method 1: Repeated multiplication (slow)
A_10_slow = A.copy()
for _ in range(9):
    A_10_slow = A_10_slow @ A

# Method 2: Eigendecomposition (fast)
eigenvalues, V = np.linalg.eig(A)
A_10_fast = V @ np.diag(eigenvalues**10) @ np.linalg.inv(V)

print(f"A^10 (slow):\n{A_10_slow}")
print(f"A^10 (fast):\n{A_10_fast}")
print(f"Match? {np.allclose(A_10_slow, A_10_fast)}")
```

### Matrix Functions

**General matrix function** f(A):
```
f(A) = V f(Λ) V⁻¹ = V diag(f(λ₁), f(λ₂), ..., f(λₙ)) V⁻¹
```

**Examples**:
- Matrix exponential: eᴬ = V diag(e^λ₁, e^λ₂, ...) V⁻¹
- Matrix square root: √A = V diag(√λ₁, √λ₂, ...) V⁻¹
- Matrix logarithm: log(A) = V diag(log λ₁, log λ₂, ...) V⁻¹

```python
from scipy.linalg import expm, sqrtm

A = np.array([[2, 1],
              [1, 2]])

# Matrix exponential
exp_A = expm(A)
print(f"e^A:\n{exp_A}")

# Matrix square root
sqrt_A = sqrtm(A)
print(f"\n√A:\n{sqrt_A}")
print(f"(√A)² =\n{sqrt_A @ sqrt_A}")
print(f"Equals A? {np.allclose(sqrt_A @ sqrt_A, A)}")
```

### Applications: Markov Chains

**Transition matrix** P with Pv = v (eigenvalue 1):
- v is stationary distribution
- Pᵏ → steady state as k → ∞

**Largest eigenvalue determines convergence rate**:
- If λ₂ is second-largest eigenvalue: convergence ∝ λ₂ᵏ

---

## 7. ML Applications

### Principal Component Analysis (PCA)

**Core idea**: Find directions of maximum variance

**Algorithm**:
1. Center data: X_centered = X - mean
2. Compute covariance: Σ = XᵀX / n
3. **Eigendecomposition: Σ = QΛQᵀ**
4. Principal components = eigenvectors with largest eigenvalues

```python
def pca_via_eigen(X, k):
    """
    PCA using eigendecomposition of covariance matrix
    """
    # Center data
    X_centered = X - X.mean(axis=0)

    # Covariance matrix
    Sigma = (X_centered.T @ X_centered) / X.shape[0]

    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(Sigma)

    # Sort by decreasing eigenvalue
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Top k components
    principal_components = eigenvectors[:, :k]

    # Project data
    X_reduced = X_centered @ principal_components

    # Explained variance
    explained_var = eigenvalues[:k] / eigenvalues.sum()

    return X_reduced, principal_components, explained_var

# Example
np.random.seed(42)
X = np.random.randn(100, 5)  # 100 samples, 5 features

X_2d, components, var_explained = pca_via_eigen(X, k=2)

print(f"Original shape: {X.shape}")
print(f"Reduced shape: {X_2d.shape}")
print(f"Explained variance: {var_explained}")
print(f"Total variance captured: {var_explained.sum():.2%}")
```

**Why eigenvalues = variance**:
- Eigenvector v: direction
- Eigenvalue λ: variance along that direction
- Largest λ → direction of maximum variance

### Power Iteration (PageRank)

**Find dominant eigenvector** (largest |λ|):

```
Algorithm:
1. Start with random vector v₀
2. Iterate: vₖ₊₁ = Avₖ / ||Avₖ||
3. Converges to eigenvector for largest eigenvalue
```

```python
def power_iteration(A, num_iterations=100):
    """
    Find dominant eigenvector via power iteration
    """
    n = A.shape[0]
    v = np.random.randn(n)
    v = v / np.linalg.norm(v)

    for _ in range(num_iterations):
        v_new = A @ v
        v = v_new / np.linalg.norm(v_new)

    # Eigenvalue (Rayleigh quotient)
    lambda_dominant = (v @ (A @ v)) / (v @ v)

    return lambda_dominant, v

# Example
A = np.array([[4, 1],
              [2, 3]])

lambda_power, v_power = power_iteration(A)
print(f"Dominant eigenvalue: {lambda_power}")
print(f"Dominant eigenvector: {v_power}")

# Compare with NumPy
eigenvalues, eigenvectors = np.linalg.eig(A)
idx = np.argmax(np.abs(eigenvalues))
print(f"\nNumPy eigenvalue: {eigenvalues[idx]}")
print(f"NumPy eigenvector: {eigenvectors[:, idx]}")
```

**PageRank**: Power iteration on web graph adjacency matrix finds most "important" pages.

### Spectral Clustering

**Idea**: Cluster based on graph eigenvectors

**Algorithm**:
1. Build similarity graph (adjacency matrix A)
2. Compute Laplacian: L = D - A (D = degree matrix)
3. **Find k smallest eigenvectors of L**
4. Cluster rows of eigenvector matrix (k-means)

```python
from sklearn.cluster import KMeans

def spectral_clustering(X, n_clusters):
    """
    Spectral clustering using Laplacian eigenvectors
    """
    # Similarity matrix (Gaussian kernel)
    from sklearn.metrics.pairwise import rbf_kernel
    W = rbf_kernel(X, gamma=1.0)

    # Degree matrix
    D = np.diag(W.sum(axis=1))

    # Laplacian
    L = D - W

    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(L)

    # k smallest eigenvectors (skip first if 0)
    start_idx = 1 if np.abs(eigenvalues[0]) < 1e-10 else 0
    embedding = eigenvectors[:, start_idx:start_idx + n_clusters]

    # Cluster in embedding space
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embedding)

    return labels

# Example
from sklearn.datasets import make_moons
X, y_true = make_moons(n_samples=200, noise=0.1, random_state=42)

labels = spectral_clustering(X, n_clusters=2)
print(f"Cluster labels: {labels}")
```

### Optimization Landscape

**Hessian eigenvalues** at critical point x*:
- **All positive**: Local minimum (convex)
- **All negative**: Local maximum (concave)
- **Mixed signs**: Saddle point

**Condition number** κ(A) = λ_max / λ_min:
- Large κ: Ill-conditioned (slow gradient descent)
- Small κ: Well-conditioned (fast convergence)

---

## 8. Practice Problems

### Problem 1: Compute Eigenvalues

Find eigenvalues and eigenvectors of A = [[3, 1], [1, 3]].

<details>
<summary>Solution</summary>

```python
A = np.array([[3, 1],
              [1, 3]])

# Characteristic equation: det(A - λI) = 0
# det([[3-λ, 1], [1, 3-λ]]) = 0
# (3-λ)² - 1 = 0
# λ² - 6λ + 8 = 0
# (λ - 4)(λ - 2) = 0

# Eigenvalues: λ₁ = 4, λ₂ = 2

# For λ₁ = 4:
# (A - 4I)v = [[-1, 1], [1, -1]]v = 0
# v₁ = [1, 1]ᵀ

# For λ₂ = 2:
# (A - 2I)v = [[1, 1], [1, 1]]v = 0
# v₂ = [1, -1]ᵀ

# Verify
eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"Eigenvalues: {eigenvalues}")  # [4, 2]
print(f"Eigenvectors:\n{eigenvectors}")

# Note: Symmetric matrix → orthogonal eigenvectors
print(f"\nv₁ · v₂ = {np.dot([1, 1], [1, -1])}")  # 0 ✓
```
</details>

### Problem 2: Diagonalization

Diagonalize A = [[2, 1], [0, 2]]. Is it possible?

<details>
<summary>Solution</summary>

```python
A = np.array([[2, 1],
              [0, 2]])

# Characteristic equation
# det(A - λI) = det([[2-λ, 1], [0, 2-λ]]) = (2-λ)²

# Only one eigenvalue: λ = 2 (repeated)

# Eigenvector: (A - 2I)v = [[0, 1], [0, 0]]v = 0
# This gives v = [1, 0]ᵀ only

# Only ONE linearly independent eigenvector!
eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"Eigenvalues: {eigenvalues}")  # [2, 2]
print(f"Eigenvectors:\n{eigenvectors}")

# Check rank of eigenvector matrix
rank = np.linalg.matrix_rank(eigenvectors)
print(f"Rank of eigenvector matrix: {rank}")

# Answer: NOT diagonalizable (need 2 independent eigenvectors)
print("\nA is NOT diagonalizable (defective matrix)")
print("Would need Jordan normal form instead")
```
</details>

### Problem 3: PCA Variance

Given covariance matrix Σ with eigenvalues [5, 3, 1, 0.5], what percentage of variance is explained by first 2 components?

<details>
<summary>Solution</summary>

```python
eigenvalues = np.array([5, 3, 1, 0.5])

total_variance = eigenvalues.sum()
variance_pc1_pc2 = eigenvalues[:2].sum()

percentage = (variance_pc1_pc2 / total_variance) * 100

print(f"Total variance: {total_variance}")
print(f"Variance in PC1+PC2: {variance_pc1_pc2}")
print(f"Percentage explained: {percentage:.1f}%")

# Answer: (5 + 3) / (5 + 3 + 1 + 0.5) = 8 / 9.5 ≈ 84.2%
```
</details>

---

## 9. Key Takeaways

### Conceptual
- ✅ Eigenvectors = invariant directions under transformation
- ✅ Eigenvalues = scaling factors in those directions
- ✅ Diagonalization reveals "natural coordinates" for transformation
- ✅ Symmetric matrices have orthogonal eigenvectors
- ✅ Largest eigenvalue dominates long-term behavior

### Practical
- ✅ Use `np.linalg.eigh()` for symmetric matrices (faster, more stable)
- ✅ Eigendecomposition enables fast matrix powers
- ✅ Check for n independent eigenvectors before diagonalizing
- ✅ Normalize eigenvectors for numerical stability

### ML-Specific
- ✅ PCA = eigenvectors of covariance matrix
- ✅ Large eigenvalues = important principal components
- ✅ Power iteration finds dominant eigenvector (PageRank)
- ✅ Spectral clustering uses Laplacian eigenvectors
- ✅ Hessian eigenvalues determine optimization landscape

---

## 10. Visualizations

- [Eigenvectors Visualization](/visualizations/eigenvectors.png) - Shows invariant directions

---

## 11. Additional Resources

- [Implementation Code](/implementations/eigendecomposition.py)
- [Interactive Playground](/playground) - Compute eigendecomposition
- Next: [Module 1.6 - Singular Value Decomposition](/module/1.6)

---

## Quick Reference

```python
# Compute eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eig(A)  # General
eigenvalues, eigenvectors = np.linalg.eigh(A)  # Symmetric (faster)

# Diagonalization
V = eigenvectors
Lambda = np.diag(eigenvalues)
A_reconstructed = V @ Lambda @ np.linalg.inv(V)

# Matrix powers
A_k = V @ np.diag(eigenvalues**k) @ np.linalg.inv(V)

# Check if diagonalizable
n_independent = np.linalg.matrix_rank(eigenvectors)
diagonalizable = (n_independent == A.shape[0])

# PCA
Sigma = X.T @ X / n
eigenvalues, components = np.linalg.eigh(Sigma)
# Take eigenvectors for largest eigenvalues
```

---

**Almost done with Module 1!** Next up: SVD - a decomposition that works for **any** matrix, not just square ones.
