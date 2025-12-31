# Module 1.4: Fundamental Subspaces

## Overview

Every matrix defines **four fundamental subspaces** that reveal its complete structure. Understanding these subspaces is critical for solving linear systems, analyzing rank deficiency, and understanding dimensionality reduction in ML.

---

## 🎯 Learning Objectives

- ✅ Identify and compute the four fundamental subspaces
- ✅ Understand orthogonal complements
- ✅ Apply the Fundamental Theorem of Linear Algebra
- ✅ Solve Ax = b using subspace analysis
- ✅ Connect to ML: PCA, null space in optimization, SVD

---

## 1. The Four Fundamental Subspaces

For matrix **A** ∈ ℝᵐˣⁿ:

### 1. Column Space: C(A)

**Definition**: All linear combinations of columns of A

```
C(A) = {Ax : x ∈ ℝⁿ} = span(columns of A)
```

**Properties**:
- Subspace of ℝᵐ (where outputs live)
- dim(C(A)) = rank(A) = r
- Basis: pivot columns of A

**Geometric meaning**: Range of transformation A

### 2. Null Space (Kernel): N(A)

**Definition**: All vectors that A maps to zero

```
N(A) = {x ∈ ℝⁿ : Ax = 0}
```

**Properties**:
- Subspace of ℝⁿ (where inputs live)
- dim(N(A)) = n - r (nullity)
- Basis: special solutions from rref(A)

**Geometric meaning**: What gets "killed" by A

### 3. Row Space: C(Aᵀ)

**Definition**: All linear combinations of rows of A

```
C(Aᵀ) = span(rows of A)
```

**Properties**:
- Subspace of ℝⁿ
- dim(C(Aᵀ)) = rank(A) = r
- Same dimension as column space!

### 4. Left Null Space: N(Aᵀ)

**Definition**: Null space of Aᵀ

```
N(Aᵀ) = {y ∈ ℝᵐ : Aᵀy = 0}
```

**Properties**:
- Subspace of ℝᵐ
- dim(N(Aᵀ)) = m - r
- Orthogonal to column space

**Alternative definition**: {y : yᵀA = 0} (left multiplication)

---

## 2. The Big Picture

### Fundamental Theorem of Linear Algebra

**Part 1: Dimensions**
```
dim(C(A)) = dim(C(Aᵀ)) = r
dim(N(A)) = n - r
dim(N(Aᵀ)) = m - r
```

**Part 2: Orthogonality**
```
N(A) ⊥ C(Aᵀ)    (in ℝⁿ)
N(Aᵀ) ⊥ C(A)    (in ℝᵐ)
```

**Part 3: Direct Sum Decompositions**
```
ℝⁿ = C(Aᵀ) ⊕ N(A)
ℝᵐ = C(A) ⊕ N(Aᵀ)
```

Every vector in ℝⁿ can be **uniquely** written as sum of row space and null space components!

### Visual Summary

```
        ℝⁿ                    ℝᵐ
    ___________           ___________
   |           |         |           |
   |  C(Aᵀ)    |   A     |   C(A)    |
   |    ↓      | ------> |     ↑     |
   |    r-dim  |         |   r-dim   |
   |-----------|         |-----------|
   |  N(A)     |         |  N(Aᵀ)    |
   | (n-r)-dim |         | (m-r)-dim |
   |___________|         |___________|

      Row space              Column space
         ⊥                       ⊥
      Null space            Left null space
```

---

## 3. Computing the Subspaces

### Example Matrix

```python
import numpy as np

A = np.array([[1, 2, 3, 4],
              [2, 4, 6, 8],
              [3, 6, 8, 10]])

print(f"A =\n{A}")
print(f"Shape: {A.shape}")  # 3×4 matrix
print(f"Rank: {np.linalg.matrix_rank(A)}")  # r = 2
```

### Computing Column Space C(A)

**Method**: Find pivot columns after row reduction

```python
from scipy.linalg import lu

# Row reduce to echelon form
P, L, U = lu(A)
rank = np.linalg.matrix_rank(A)

# Pivot columns in original A form basis
# (Use original columns, not reduced ones!)

# For this A, columns 1 and 3 are pivots
basis_C_A = A[:, [0, 2]]  # Pivot columns

print(f"Basis for C(A):")
print(basis_C_A)
print(f"Dimension: {rank}")  # 2
```

**Alternative**: Use SVD (more robust)

```python
U, s, Vt = np.linalg.svd(A, full_matrices=True)
rank = np.sum(s > 1e-10)

# First r columns of U form orthonormal basis
basis_C_A_orthonormal = U[:, :rank]
print(f"Orthonormal basis for C(A):")
print(basis_C_A_orthonormal)
```

### Computing Null Space N(A)

**Method**: Solve Ax = 0, find special solutions

```python
def null_space(A, tol=1e-10):
    """
    Compute orthonormal basis for null space
    """
    # SVD approach
    U, s, Vt = np.linalg.svd(A, full_matrices=True)

    # Null space = columns of V corresponding to zero singular values
    rank = np.sum(s > tol)
    null_basis = Vt[rank:, :].T

    return null_basis

N_A = null_space(A)
print(f"\nBasis for N(A):")
print(N_A)
print(f"Dimension (nullity): {N_A.shape[1]}")  # n - r = 4 - 2 = 2

# Verify: A @ x = 0 for all x in N(A)
for i in range(N_A.shape[1]):
    result = A @ N_A[:, i]
    print(f"A × null_vector_{i} = {result} (should be ~0)")
```

**Manual method** (for understanding):

```python
# Reduced row echelon form
from sympy import Matrix

A_sym = Matrix(A)
rref_A, pivot_cols = A_sym.rref()

print(f"rref(A) =\n{rref_A}")
print(f"Pivot columns: {pivot_cols}")  # (0, 2) → columns 1 and 3

# Free variables: columns 2 and 4 (indices 1 and 3)
# Set x₂ = 1, x₄ = 0: gives one null space vector
# Set x₂ = 0, x₄ = 1: gives another
```

### Computing Row Space C(Aᵀ)

**Method 1**: Non-zero rows of rref(A)

```python
# Row space basis from rref
rref_np = np.array(rref_A).astype(float)
nonzero_rows = rref_np[~np.all(rref_np == 0, axis=1)]

print(f"Basis for C(Aᵀ) (from rref rows):")
print(nonzero_rows)
```

**Method 2**: Columns of Aᵀ, then reduce

```python
# Or use SVD on Aᵀ
U_T, s_T, Vt_T = np.linalg.svd(A.T, full_matrices=True)
rank_T = np.sum(s_T > 1e-10)

basis_row_space = U_T[:, :rank_T]
print(f"Orthonormal basis for C(Aᵀ):")
print(basis_row_space)
```

### Computing Left Null Space N(Aᵀ)

**Method**: Null space of Aᵀ

```python
N_AT = null_space(A.T)
print(f"\nBasis for N(Aᵀ):")
print(N_AT)
print(f"Dimension: {N_AT.shape[1]}")  # m - r = 3 - 2 = 1

# Verify orthogonality to column space
for i in range(basis_C_A.shape[1]):
    for j in range(N_AT.shape[1]):
        dot = np.dot(basis_C_A[:, i], N_AT[:, j])
        print(f"C(A) vector {i} · N(Aᵀ) vector {j} = {dot:.10f}")
```

---

## 4. Solving Ax = b

### The Complete Solution

**Question**: For what b does Ax = b have a solution?

**Answer**: b ∈ C(A) (b must be in column space)

**General solution** (when it exists):
```
x = x_particular + x_null
```

where:
- **x_particular**: Any solution to Ax = b
- **x_null**: Any vector in N(A)

### Example: Consistent System

```python
# System with solution
A = np.array([[1, 2, 3],
              [2, 4, 6],
              [3, 6, 9]])

b = np.array([1, 2, 3])  # b = first column → in C(A)

# Particular solution
x_p = np.linalg.lstsq(A, b, rcond=None)[0]
print(f"Particular solution: {x_p}")

# Null space
N_A = null_space(A)
print(f"Null space dimension: {N_A.shape[1]}")  # 2

# General solution: x_p + c₁·n₁ + c₂·n₂
c1, c2 = 1, -0.5
x_general = x_p + c1 * N_A[:, 0] + c2 * N_A[:, 1]

# Verify both give same result
print(f"A @ x_p = {A @ x_p}")
print(f"A @ x_general = {A @ x_general}")
print(f"Both equal b? {np.allclose(A @ x_p, b) and np.allclose(A @ x_general, b)}")
```

### Example: Inconsistent System

```python
# b NOT in column space
b_bad = np.array([1, 2, 4])  # Not a multiple of [1, 2, 3]

# Check if solvable
residual = np.linalg.norm(A @ np.linalg.lstsq(A, b_bad, rcond=None)[0] - b_bad)
print(f"Residual: {residual}")  # Non-zero → inconsistent

# Least squares gives "closest" solution
x_ls = np.linalg.lstsq(A, b_bad, rcond=None)[0]
print(f"Least squares solution: {x_ls}")
print(f"A @ x_ls = {A @ x_ls}")
print(f"Original b = {b_bad}")
```

---

## 5. Orthogonal Complements

### Definition

Subspaces S and S⊥ are **orthogonal complements** if:
1. Every vector in S is orthogonal to every vector in S⊥
2. S ⊕ S⊥ = whole space (direct sum)

### Fundamental Orthogonalities

**In ℝⁿ**:
```
N(A) = (C(Aᵀ))⊥
```

Null space is orthogonal complement of row space!

**In ℝᵐ**:
```
N(Aᵀ) = (C(A))⊥
```

Left null space is orthogonal complement of column space!

### Proof Sketch

**Show N(A) ⊥ C(Aᵀ)**:

Let x ∈ N(A) and y ∈ C(Aᵀ).

Then:
- Ax = 0 (definition of null space)
- y = Aᵀz for some z (definition of row space)

Inner product:
```
⟨x, y⟩ = xᵀy = xᵀ(Aᵀz) = (Ax)ᵀz = 0ᵀz = 0
```

So x ⊥ y for all such x, y. ✓

### Verification

```python
A = np.array([[1, 2], [2, 4], [3, 6]])

# Compute subspaces
U, s, Vt = np.linalg.svd(A, full_matrices=True)
rank = np.sum(s > 1e-10)

C_AT = Vt[:rank, :].T      # Row space (in ℝ²)
N_A = Vt[rank:, :].T       # Null space (in ℝ²)

C_A = U[:, :rank]          # Column space (in ℝ³)
N_AT = U[:, rank:]         # Left null space (in ℝ³)

# Verify orthogonality
print("N(A) ⊥ C(Aᵀ)?")
for i in range(C_AT.shape[1]):
    for j in range(N_A.shape[1]):
        dot = np.dot(C_AT[:, i], N_A[:, j])
        print(f"  {dot:.10f}")  # Should be ~0

print("\nN(Aᵀ) ⊥ C(A)?")
for i in range(C_A.shape[1]):
    for j in range(N_AT.shape[1]):
        dot = np.dot(C_A[:, i], N_AT[:, j])
        print(f"  {dot:.10f}")  # Should be ~0
```

---

## 6. Projections onto Subspaces

### Projection onto Column Space

**Problem**: Given b ∉ C(A), find closest vector p ∈ C(A)

**Solution**: p = A(AᵀA)⁻¹Aᵀb

**Projection matrix**:
```
P = A(AᵀA)⁻¹Aᵀ
```

**Properties**:
- P² = P (idempotent)
- Pᵀ = P (symmetric)
- Px ∈ C(A) for any x
- Px = x if x ∈ C(A)

```python
def projection_matrix(A):
    """Compute projection onto C(A)"""
    return A @ np.linalg.inv(A.T @ A) @ A.T

A = np.array([[1, 0],
              [1, 1],
              [1, 2]])

P = projection_matrix(A)

# Project vector onto C(A)
b = np.array([1, 2, 4])
p = P @ b

print(f"Original b: {b}")
print(f"Projection p: {p}")
print(f"p is in C(A)? {np.allclose(A @ np.linalg.lstsq(A, p, rcond=None)[0], p)}")

# Verify perpendicularity
error = b - p
print(f"\nError: {error}")
print(f"Error ⊥ C(A)? {np.allclose(A.T @ error, 0)}")  # Should be True
```

### Projection onto Null Space

**Projection onto N(A)**:
```
P_null = I - A⁺A
```

where A⁺ is pseudoinverse.

---

## 7. ML Connections

### PCA (Principal Component Analysis)

**Goal**: Find directions of maximum variance

**Connection to subspaces**:
- Data matrix X: (n samples) × (d features)
- Center data: X_centered = X - mean
- Covariance: Σ = XᵀX / n
- PCA finds eigenvectors of Σ
- **Top k eigenvectors = k-dimensional subspace that captures most variance**

```python
def pca_via_subspaces(X, k):
    """
    PCA as subspace projection
    """
    # Center data
    X_centered = X - X.mean(axis=0)

    # SVD
    U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)

    # Principal subspace = span of top k right singular vectors
    principal_directions = Vt[:k, :].T

    # Project data onto this subspace
    X_reduced = X_centered @ principal_directions

    return X_reduced, principal_directions

# Example
X = np.random.randn(100, 10)  # 100 samples, 10 features
X_2d, directions = pca_via_subspaces(X, k=2)

print(f"Original shape: {X.shape}")
print(f"Reduced shape: {X_2d.shape}")
print(f"Principal directions shape: {directions.shape}")
```

### Regularization and Null Space

**Underdetermined systems** (more unknowns than equations):
- m < n: infinite solutions
- General solution: x = x_p + x_null
- **Regularization picks specific solution from solution space**

**L2 regularization**:
```
min ||Ax - b||² + λ||x||²
```

Picks solution with **minimum norm** (closest to origin in solution space).

**Solution**:
```
x = (AᵀA + λI)⁻¹Aᵀb
```

As λ → 0: approaches least squares
As λ → ∞: x → 0

### Rank and Model Capacity

**Neural network layer**: h = Wx

- If rank(W) < output_dim: **outputs live in lower-dimensional subspace**
- Null space N(W): inputs that produce zero output
- Large nullity = many inputs mapped to same output

**Bottleneck autoencoders**:
```
Encoder: ℝⁿ → ℝᵏ (k << n)
Decoder: ℝᵏ → ℝⁿ
```

- Encoding projects onto k-dimensional subspace
- Decoding reconstructs from that subspace
- Compression possible if data lives near lower-dimensional subspace!

### Feature Selection

**Collinear features** = features in same subspace direction

```python
# Bad: Redundant features
features = np.array([
    [1, 2, 3],   # feature 1
    [2, 4, 6],   # feature 2 = 2 × feature 1
    [1.5, 3, 4.5]  # feature 3 = 1.5 × feature 1
])

rank = np.linalg.matrix_rank(features.T)
print(f"Rank: {rank}")  # Only 1! Features are dependent

# Null space reveals dependency
N = null_space(features.T)
print(f"Null space:\n{N}")
# Shows which linear combination = 0
```

**Good practice**: Remove features in null space of others.

---

## 8. Practice Problems

### Problem 1: Identify Subspaces

For A = [[1, 2], [2, 4]], find dimensions of all four fundamental subspaces.

<details>
<summary>Solution</summary>

```python
A = np.array([[1, 2],
              [2, 4]])

rank = np.linalg.matrix_rank(A)  # r = 1
m, n = A.shape  # m=2, n=2

print(f"Rank: {rank}")
print(f"dim(C(A)) = {rank}")        # 1
print(f"dim(N(A)) = {n - rank}")    # 1
print(f"dim(C(Aᵀ)) = {rank}")       # 1
print(f"dim(N(Aᵀ)) = {m - rank}")   # 1

# Bases
print(f"\nC(A): span of column 1 = span([1, 2]ᵀ)")
print(f"N(A): span([2, -1]ᵀ)")  # Since [1,2][2,-1]ᵀ = 2-2 = 0
print(f"C(Aᵀ): span([1, 2])")
print(f"N(Aᵀ): span([2, -1]ᵀ)")  # Same as N(A) for symmetric rank-1
```
</details>

### Problem 2: Orthogonality Verification

Verify that N(A) ⊥ C(Aᵀ) for A = [[1, 1], [0, 0]].

<details>
<summary>Solution</summary>

```python
A = np.array([[1, 1],
              [0, 0]])

# C(Aᵀ) = span([1, 1]) (the row)
row_basis = np.array([1, 1])

# N(A) = {x : Ax = 0}
# [1,1][x,y]ᵀ = 0 → x + y = 0 → y = -x
# So N(A) = span([1, -1])
null_basis = np.array([1, -1])

# Check orthogonality
dot = np.dot(row_basis, null_basis)
print(f"⟨[1,1], [1,-1]⟩ = {dot}")  # 1 - 1 = 0 ✓

print("N(A) ⊥ C(Aᵀ) verified!")
```
</details>

### Problem 3: Complete Solution

Find all solutions to Ax = b where A = [[1, 2, 3], [2, 4, 6]] and b = [1, 2].

<details>
<summary>Solution</summary>

```python
A = np.array([[1, 2, 3],
              [2, 4, 6]])
b = np.array([1, 2])

# Check if solvable
rank_A = np.linalg.matrix_rank(A)  # 1
rank_Ab = np.linalg.matrix_rank(np.column_stack([A, b]))  # 1

print(f"rank(A) = rank([A|b]) = {rank_A} ✓ Consistent!")

# Particular solution
x_p = np.linalg.lstsq(A, b, rcond=None)[0]
print(f"Particular solution: {x_p}")

# Null space (n - r = 3 - 1 = 2 dimensional)
N_A = null_space(A)
print(f"\nNull space basis:\n{N_A}")

# General solution
print(f"\nGeneral solution:")
print(f"x = {x_p} + c₁{N_A[:, 0]} + c₂{N_A[:, 1]}")
print(f"where c₁, c₂ are any scalars")

# Verify a few solutions
for c1, c2 in [(0, 0), (1, 0), (0, 1), (2, -1)]:
    x = x_p + c1 * N_A[:, 0] + c2 * N_A[:, 1]
    print(f"  c₁={c1}, c₂={c2}: Ax = {A @ x} (should be [1, 2])")
```
</details>

---

## 9. Key Takeaways

### Conceptual
- ✅ Four fundamental subspaces completely describe matrix structure
- ✅ Pairs of subspaces are orthogonal complements
- ✅ Dimensions governed by rank-nullity theorem
- ✅ Solution space = particular + null space
- ✅ Column space = range, null space = kernel

### Practical
- ✅ Use SVD for robust subspace computation
- ✅ Check b ∈ C(A) for system solvability
- ✅ Null space dimension = degrees of freedom in solution
- ✅ Projection matrices for least squares

### ML-Specific
- ✅ PCA finds optimal subspace for data
- ✅ Regularization resolves null space ambiguity
- ✅ Low rank = outputs in lower-dimensional subspace
- ✅ Feature redundancy detectable via null space
- ✅ Autoencoders compress via subspace projection

---

## 10. Visualizations

- [Coming soon: 4 Fundamental Subspaces diagram]
- [Coming soon: Orthogonal complement visualization]

---

## 11. Additional Resources

- [Interactive Playground](/playground) - Compute subspaces
- Next: [Module 1.5 - Eigendecomposition](/module/1.5)

---

## Quick Reference

```python
# Compute all four subspaces via SVD
U, s, Vt = np.linalg.svd(A, full_matrices=True)
rank = np.sum(s > 1e-10)

C_A = U[:, :rank]           # Column space (m × r)
N_AT = U[:, rank:]          # Left null space (m × (m-r))
C_AT = Vt[:rank, :].T       # Row space (n × r)
N_A = Vt[rank:, :].T        # Null space (n × (n-r))

# Projection onto column space
P = A @ np.linalg.inv(A.T @ A) @ A.T

# Check consistency of Ax = b
solvable = (np.linalg.matrix_rank(A) ==
            np.linalg.matrix_rank(np.column_stack([A, b])))

# General solution
x_particular = np.linalg.lstsq(A, b, rcond=None)[0]
x_general = x_particular + null_space(A) @ c  # c = free parameters
```

---

**Ready for eigendecomposition?** The next module reveals how matrices can be "diagonalized" via their eigenvectors - one of the most powerful ideas in linear algebra.
