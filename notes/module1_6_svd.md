# Module 1.6: Singular Value Decomposition (SVD)

## Overview

SVD is the **most important matrix factorization** in applied mathematics. It works for **any** matrix (rectangular, singular, etc.) and reveals geometric structure, optimal low-rank approximations, and numerical properties. SVD underlies PCA, recommender systems, image compression, and pseudoinverses.

---

## 🎯 Learning Objectives

- ✅ Understand SVD as generalization of eigendecomposition
- ✅ Compute full and reduced SVD
- ✅ Interpret singular values geometrically
- ✅ Use SVD for low-rank approximation (Eckart-Young theorem)
- ✅ Apply to ML: PCA, recommender systems, denoising, pseudoinverse
- ✅ Understand relationship to four fundamental subspaces

---

## 1. What is SVD?

### Definition

Every matrix **A** ∈ ℝᵐˣⁿ can be factored as:

```
A = UΣVᵀ
```

where:
- **U** ∈ ℝᵐˣᵐ: Orthogonal matrix (left singular vectors)
- **Σ** ∈ ℝᵐˣⁿ: Diagonal matrix (singular values σ₁ ≥ σ₂ ≥ ... ≥ 0)
- **V** ∈ ℝⁿˣⁿ: Orthogonal matrix (right singular vectors)

**Orthogonal**: UᵀU = I, VᵀV = I

### Reduced SVD

For rank r matrix, **reduced SVD**:

```
A = UrΣrVrᵀ
```

where:
- Ur ∈ ℝᵐˣʳ: First r columns of U
- Σr ∈ ℝʳˣʳ: Top-left r×r block of Σ
- Vr ∈ ℝⁿˣʳ: First r columns of V

**Much more efficient** when r << min(m, n)!

### Example

```python
import numpy as np

A = np.array([[1, 2],
              [2, 4],
              [3, 6]])

print(f"A (shape {A.shape}):\n{A}")
print(f"Rank: {np.linalg.matrix_rank(A)}")

# Full SVD
U, s, Vt = np.linalg.svd(A, full_matrices=True)

print(f"\nU (shape {U.shape}):\n{U}")
print(f"Singular values: {s}")
print(f"Vᵀ (shape {Vt.shape}):\n{Vt}")

# Reconstruct (with padding for Σ)
Sigma_full = np.zeros((3, 2))
Sigma_full[:2, :2] = np.diag(s)
A_reconstructed = U @ Sigma_full @ Vt

print(f"\nA reconstructed:\n{A_reconstructed}")
print(f"Match? {np.allclose(A, A_reconstructed)}")
```

---

## 2. Geometric Interpretation

### SVD as Sequence of Transformations

```
A = UΣVᵀ
```

**Action of Ax**:
1. **Vᵀ**: Rotate in ℝⁿ (to standard basis)
2. **Σ**: Scale & project to ℝᵐ
3. **U**: Rotate in ℝᵐ (to final orientation)

**Think**: "Rotate → Stretch → Rotate"

### Singular Values = Stretching Factors

For unit vector x with ||x|| = 1:

```
||Ax||² = xᵀAᵀAx = xᵀ(VΣᵀUᵀUΣVᵀ)x = xᵀVΣ²Vᵀx
```

**Maximum stretch**: σ₁ (largest singular value)
**Minimum stretch**: σᵣ (smallest non-zero singular value)

```python
def visualize_svd_action():
    """Show how SVD transforms unit circle"""
    # Create unit circle
    theta = np.linspace(0, 2*np.pi, 100)
    circle = np.array([np.cos(theta), np.sin(theta)])

    # Matrix
    A = np.array([[3, 1],
                  [1, 2]])

    # Transform circle
    ellipse = A @ circle

    # SVD
    U, s, Vt = np.linalg.svd(A)

    print(f"Singular values: {s}")
    print(f"Unit circle → ellipse with axes {s[0]:.2f} and {s[1]:.2f}")

    # Principal axes (singular vectors)
    print(f"\nPrincipal directions (columns of U):")
    print(U)

visualize_svd_action()
```

---

## 3. Computing SVD

### Via AᵀA and AAᵀ

**Key relationships**:

```
AᵀA = VΣᵀUᵀUΣVᵀ = VΣ²Vᵀ  (eigendecomposition!)
AAᵀ = UΣVᵀVΣᵀUᵀ = UΣ²Uᵀ  (eigendecomposition!)
```

**Algorithm**:
1. Compute eigendecomposition of AᵀA → gives V and σ²
2. Compute eigendecomposition of AAᵀ → gives U
3. Singular values: σᵢ = √λᵢ

```python
def svd_via_eigen(A):
    """
    Compute SVD via eigendecompositions
    (for educational purposes - use np.linalg.svd in practice!)
    """
    m, n = A.shape

    # Right singular vectors from AᵀA
    ATA = A.T @ A
    eigenvalues_V, V = np.linalg.eigh(ATA)

    # Sort descending
    idx = eigenvalues_V.argsort()[::-1]
    eigenvalues_V = eigenvalues_V[idx]
    V = V[:, idx]

    # Singular values
    singular_values = np.sqrt(np.maximum(eigenvalues_V, 0))

    # Left singular vectors from AAᵀ
    AAT = A @ A.T
    eigenvalues_U, U = np.linalg.eigh(AAT)

    # Sort descending
    idx = eigenvalues_U.argsort()[::-1]
    U = U[:, idx]

    return U, singular_values, V.T

# Test
A = np.array([[1, 2], [2, 4], [3, 6]])

U_custom, s_custom, Vt_custom = svd_via_eigen(A)
U_np, s_np, Vt_np = np.linalg.svd(A, full_matrices=True)

print(f"Custom singular values: {s_custom[:2]}")
print(f"NumPy singular values:  {s_np}")
```

### Practical Computation

**Use NumPy/SciPy** - implements numerically stable algorithms:
- Golub-Reinsch algorithm
- Divide-and-conquer
- Jacobi methods for small matrices

```python
# Full SVD
U_full, s, Vt_full = np.linalg.svd(A, full_matrices=True)

# Reduced SVD (faster for tall/wide matrices)
U_reduced, s, Vt_reduced = np.linalg.svd(A, full_matrices=False)

print(f"Full U shape: {U_full.shape}")      # (m, m)
print(f"Reduced U shape: {U_reduced.shape}") # (m, min(m,n))
```

---

## 4. Relationship to Four Fundamental Subspaces

SVD **directly reveals** all four fundamental subspaces!

For A = UΣVᵀ with rank r:

### 1. Column Space: C(A)

**Basis**: First r columns of U

```
C(A) = span(u₁, u₂, ..., uᵣ)
```

### 2. Row Space: C(Aᵀ)

**Basis**: First r columns of V (or first r rows of Vᵀ)

```
C(Aᵀ) = span(v₁, v₂, ..., vᵣ)
```

### 3. Null Space: N(A)

**Basis**: Last (n-r) columns of V

```
N(A) = span(vᵣ₊₁, vᵣ₊₂, ..., vₙ)
```

### 4. Left Null Space: N(Aᵀ)

**Basis**: Last (m-r) columns of U

```
N(Aᵀ) = span(uᵣ₊₁, uᵣ₊₂, ..., uₘ)
```

### Verification

```python
A = np.array([[1, 2, 3],
              [2, 4, 6]])

U, s, Vt = np.linalg.svd(A, full_matrices=True)
rank = np.sum(s > 1e-10)

print(f"Rank: {rank}")

# Column space
C_A = U[:, :rank]
print(f"\nColumn space basis (dim {rank}):")
print(C_A)

# Row space
C_AT = Vt[:rank, :].T
print(f"\nRow space basis (dim {rank}):")
print(C_AT)

# Null space
N_A = Vt[rank:, :].T
print(f"\nNull space basis (dim {A.shape[1] - rank}):")
print(N_A)

# Verify: Av = 0 for v in N(A)
for i in range(N_A.shape[1]):
    result = A @ N_A[:, i]
    print(f"A × null_vec_{i} = {result} (should be ~0)")

# Left null space
N_AT = U[:, rank:]
print(f"\nLeft null space basis (dim {A.shape[0] - rank}):")
print(N_AT)
```

---

## 5. Low-Rank Approximation

### Eckart-Young Theorem

**Best rank-k approximation** to A (in both Frobenius and 2-norm):

```
Aₖ = Σᵢ₌₁ᵏ σᵢ uᵢ vᵢᵀ = Uₖ Σₖ Vₖᵀ
```

where:
- Uₖ = first k columns of U
- Σₖ = diag(σ₁, ..., σₖ)
- Vₖ = first k columns of V

**Error**:
```
||A - Aₖ||_F = √(σₖ₊₁² + σₖ₊₂² + ... + σᵣ²)
||A - Aₖ||₂ = σₖ₊₁
```

### Example: Image Compression

```python
def compress_image_svd(img, k):
    """
    Compress grayscale image using rank-k SVD approximation
    """
    U, s, Vt = np.linalg.svd(img, full_matrices=False)

    # Reconstruct with only k components
    img_compressed = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]

    # Compression ratio
    original_size = img.shape[0] * img.shape[1]
    compressed_size = k * (img.shape[0] + img.shape[1] + 1)
    ratio = compressed_size / original_size

    return img_compressed, ratio

# Example with random "image"
np.random.seed(42)
img = np.random.randn(100, 100)

# Try different ranks
for k in [5, 10, 20, 50]:
    img_k, ratio = compress_image_svd(img, k)

    error = np.linalg.norm(img - img_k, 'fro') / np.linalg.norm(img, 'fro')

    print(f"Rank {k:2d}: Compression ratio = {ratio:.2%}, "
          f"Relative error = {error:.2%}")
```

### Choosing k

**Explained variance** approach:

```python
def choose_k_variance(A, threshold=0.9):
    """
    Choose k to capture >= threshold of variance
    """
    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    # Variance = sum of squared singular values
    variance = s**2
    total_variance = variance.sum()

    cumulative_variance = np.cumsum(variance) / total_variance

    k = np.argmax(cumulative_variance >= threshold) + 1

    return k, cumulative_variance

# Example
A = np.random.randn(100, 50)
k, cum_var = choose_k_variance(A, threshold=0.9)

print(f"To capture 90% variance: k = {k}")
print(f"Cumulative variance: {cum_var[:10]}")
```

---

## 6. Pseudoinverse

### Moore-Penrose Pseudoinverse

For A = UΣVᵀ, the **pseudoinverse** A⁺ is:

```
A⁺ = V Σ⁺ Uᵀ
```

where Σ⁺ has (1/σᵢ) for non-zero σᵢ, and 0 otherwise.

**Properties**:
- If A is full rank and m ≥ n: A⁺ = (AᵀA)⁻¹Aᵀ (left inverse)
- If A is full rank and m ≤ n: A⁺ = Aᵀ(AAᵀ)⁻¹ (right inverse)
- If A is square and invertible: A⁺ = A⁻¹

### Least Squares Solution

**Problem**: Minimize ||Ax - b||²

**Solution**:
```
x = A⁺b
```

```python
def solve_least_squares_svd(A, b):
    """
    Solve least squares via pseudoinverse
    """
    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    # Pseudoinverse of Σ
    s_inv = np.zeros_like(s)
    s_inv[s > 1e-10] = 1.0 / s[s > 1e-10]

    # Solve: x = V Σ⁺ Uᵀ b
    x = Vt.T @ np.diag(s_inv) @ U.T @ b

    return x

# Example
A = np.array([[1, 0], [0, 1], [1, 1]])  # Overdetermined
b = np.array([1, 2, 2])

x_svd = solve_least_squares_svd(A, b)
x_np = np.linalg.lstsq(A, b, rcond=None)[0]
x_pinv = np.linalg.pinv(A) @ b

print(f"SVD solution:  {x_svd}")
print(f"NumPy lstsq:   {x_np}")
print(f"Pseudoinverse: {x_pinv}")

# Verify
residual = np.linalg.norm(A @ x_svd - b)
print(f"\nResidual: {residual:.6f}")
```

---

## 7. ML Applications

### PCA via SVD

**More stable** than eigendecomposition of covariance!

**Algorithm**:
1. Center data: X_centered
2. **SVD of X**: X = UΣVᵀ
3. Principal components = V (or U scaled by Σ)

**Advantages**:
- Avoids forming XᵀX (better for n >> p)
- More numerically stable
- Singular values directly give √λᵢ

```python
def pca_via_svd(X, k):
    """
    PCA using SVD (scikit-learn method)
    """
    # Center data
    mean = X.mean(axis=0)
    X_centered = X - mean

    # SVD
    U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)

    # Principal components (right singular vectors)
    components = Vt[:k, :]

    # Project data (transformed coordinates)
    X_transformed = U[:, :k] @ np.diag(s[:k])
    # Equivalent to: X_centered @ components.T

    # Explained variance
    explained_variance = (s**2) / (X.shape[0] - 1)
    explained_variance_ratio = explained_variance[:k] / explained_variance.sum()

    return X_transformed, components, explained_variance_ratio

# Example
np.random.seed(42)
X = np.random.randn(100, 5)

X_pca, components, var_ratio = pca_via_svd(X, k=2)

print(f"Original shape: {X.shape}")
print(f"Transformed shape: {X_pca.shape}")
print(f"Explained variance ratio: {var_ratio}")
print(f"Total variance explained: {var_ratio.sum():.1%}")
```

### Recommender Systems (Matrix Completion)

**Collaborative filtering** via low-rank approximation:

```
R ≈ UₖΣₖVₖᵀ
```

where R = user-item rating matrix (sparse).

```python
def matrix_completion_svd(R, k):
    """
    Fill missing entries via low-rank SVD approximation

    R: rating matrix with NaN for missing values
    """
    # Temporarily fill NaNs with column means
    R_filled = R.copy()
    col_means = np.nanmean(R, axis=0)

    for j in range(R.shape[1]):
        mask = np.isnan(R[:, j])
        R_filled[mask, j] = col_means[j]

    # SVD
    U, s, Vt = np.linalg.svd(R_filled, full_matrices=False)

    # Rank-k approximation
    R_approx = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]

    return R_approx

# Example
# Users × Movies rating matrix (1-5 scale)
R = np.array([
    [5, 3, np.nan, 1],
    [4, np.nan, np.nan, 1],
    [1, 1, np.nan, 5],
    [1, np.nan, np.nan, 4],
    [np.nan, 1, 5, 4],
])

R_completed = matrix_completion_svd(R, k=2)

print("Original ratings (NaN = missing):")
print(R)
print("\nCompleted ratings:")
print(R_completed)
```

### Image Denoising

**Idea**: Noise is high-frequency (small singular values)

**Denoise** by truncating small singular values:

```python
def denoise_svd(img_noisy, k):
    """
    Denoise image by keeping only top k singular values
    """
    U, s, Vt = np.linalg.svd(img_noisy, full_matrices=False)

    # Zero out small singular values
    s_denoised = s.copy()
    s_denoised[k:] = 0

    # Reconstruct
    img_denoised = U @ np.diag(s_denoised) @ Vt

    return img_denoised

# Example with synthetic noisy image
img_clean = np.random.randn(50, 50)
noise = 0.5 * np.random.randn(50, 50)
img_noisy = img_clean + noise

img_denoised = denoise_svd(img_noisy, k=20)

print(f"Clean image variance: {img_clean.var():.3f}")
print(f"Noisy image variance: {img_noisy.var():.3f}")
print(f"Denoised variance: {img_denoised.var():.3f}")

# Error
error_noisy = np.linalg.norm(img_noisy - img_clean)
error_denoised = np.linalg.norm(img_denoised - img_clean)

print(f"\nError before denoising: {error_noisy:.3f}")
print(f"Error after denoising:  {error_denoised:.3f}")
print(f"Improvement: {(1 - error_denoised/error_noisy):.1%}")
```

### Condition Number

**Condition number** κ(A) = σ_max / σ_min

**Interpretation**:
- Large κ: Small changes in input → large changes in output
- Ill-conditioned matrix
- Numerical instability

```python
def analyze_condition_number(A):
    """
    Compute and interpret condition number
    """
    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    cond = s[0] / s[-1] if s[-1] > 1e-15 else np.inf

    print(f"Singular values: {s}")
    print(f"Condition number: {cond:.2e}")

    if cond < 10:
        print("Well-conditioned ✓")
    elif cond < 1e3:
        print("Moderately conditioned ⚠️")
    elif cond < 1e6:
        print("Ill-conditioned ⚠️⚠️")
    else:
        print("Severely ill-conditioned ❌")

    return cond

# Examples
A_good = np.array([[1, 0], [0, 1]])
A_bad = np.array([[1, 1], [1, 1.0001]])

print("Well-conditioned matrix:")
analyze_condition_number(A_good)

print("\nIll-conditioned matrix:")
analyze_condition_number(A_bad)
```

---

## 8. Practice Problems

### Problem 1: Compute SVD

Find the SVD of A = [[1, 1], [0, 0]].

<details>
<summary>Solution</summary>

```python
A = np.array([[1, 1],
              [0, 0]])

U, s, Vt = np.linalg.svd(A)

print(f"U =\n{U}")
print(f"Singular values: {s}")
print(f"Vᵀ =\n{Vt}")

# Manual verification:
# AᵀA = [[1, 1], [1, 1]] has eigenvalues 2, 0
# So σ₁ = √2, σ₂ = 0

# V from eigenvectors of AᵀA
print(f"\nExpected σ₁ = √2 = {np.sqrt(2):.4f}")
print(f"Got σ₁ = {s[0]:.4f} ✓")

# Reconstruct
Sigma = np.zeros((2, 2))
Sigma[:2, :2] = np.diag(s)
A_reconstructed = U @ Sigma @ Vt

print(f"\nReconstructed A:\n{A_reconstructed}")
print(f"Match? {np.allclose(A, A_reconstructed)}")
```
</details>

### Problem 2: Low-Rank Approximation

Find best rank-1 approximation to A = [[4, 0], [3, -5]].

<details>
<summary>Solution</summary>

```python
A = np.array([[4, 0],
              [3, -5]])

U, s, Vt = np.linalg.svd(A)

# Rank-1 approximation: σ₁ u₁ v₁ᵀ
A_1 = s[0] * np.outer(U[:, 0], Vt[0, :])

print(f"Original A:\n{A}")
print(f"\nRank-1 approximation A₁:\n{A_1}")

# Error
error = np.linalg.norm(A - A_1, 'fro')
print(f"\nFrobenius error: {error:.4f}")
print(f"This equals σ₂ = {s[1]:.4f} ✓")

# Verify it's the best rank-1 approximation
# (Any other rank-1 matrix has higher error)
```
</details>

### Problem 3: Nullspace via SVD

Use SVD to find null space of A = [[1, 2, 3], [2, 4, 6]].

<details>
<summary>Solution</summary>

```python
A = np.array([[1, 2, 3],
              [2, 4, 6]])

U, s, Vt = np.linalg.svd(A, full_matrices=True)

rank = np.sum(s > 1e-10)
print(f"Rank: {rank}")

# Null space = last (n - rank) columns of V
# = last (3 - 1) = 2 columns of V
# = last 2 rows of Vᵀ

N_A = Vt[rank:, :].T
print(f"\nNull space basis (dim {3 - rank}):\n{N_A}")

# Verify: Av = 0
for i in range(N_A.shape[1]):
    result = A @ N_A[:, i]
    print(f"\nA × null_vec_{i} = {result}")
    print(f"Is zero? {np.allclose(result, 0)}")
```
</details>

---

## 9. Key Takeaways

### Conceptual
- ✅ SVD works for ANY matrix (rectangular, singular, etc.)
- ✅ Reveals all four fundamental subspaces directly
- ✅ Singular values = "stretching factors" of transformation
- ✅ Provides optimal low-rank approximation (Eckart-Young)
- ✅ More stable than eigendecomposition of AᵀA

### Practical
- ✅ Use `full_matrices=False` for efficiency on tall/wide matrices
- ✅ Truncate small singular values for denoising/compression
- ✅ Condition number = σ_max / σ_min indicates stability
- ✅ Pseudoinverse via SVD for robust least squares

### ML-Specific
- ✅ PCA via SVD is more stable than covariance eigendecomposition
- ✅ Recommender systems use low-rank matrix completion
- ✅ Image compression: keep top k singular values
- ✅ Denoising: truncate small singular values
- ✅ Feature extraction: U columns as learned representations

---

## 10. Additional Resources

- [Interactive Playground](/playground) - Compute SVD and low-rank approximations
- Next: [Module 1.7 - Numerical Stability](/module/1.7)

---

## Quick Reference

```python
# Full SVD
U, s, Vt = np.linalg.svd(A, full_matrices=True)

# Reduced SVD (more efficient)
U, s, Vt = np.linalg.svd(A, full_matrices=False)

# Reconstruct
Sigma = np.diag(s)
A_reconstructed = U @ Sigma @ Vt

# Rank-k approximation
A_k = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]

# Pseudoinverse
A_pinv = Vt.T @ np.diag(1/s) @ U.T  # (for full rank)
A_pinv = np.linalg.pinv(A)  # (general case)

# Four fundamental subspaces
rank = np.sum(s > 1e-10)
C_A = U[:, :rank]          # Column space
C_AT = Vt[:rank, :].T      # Row space
N_A = Vt[rank:, :].T       # Null space
N_AT = U[:, rank:]         # Left null space

# Condition number
cond = s[0] / s[-1]
```

---

**One more module to go!** Module 1.7 covers numerical stability - crucial for implementing robust ML algorithms.
