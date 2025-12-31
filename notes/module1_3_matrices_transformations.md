# Module 1.3: Matrices as Linear Transformations

## Overview

Matrices aren't just rectangular arrays of numbers - they are **linear transformations** that map vectors from one space to another. This perspective is fundamental to understanding neural networks, convolutions, and all ML model architectures.

---

## 🎯 Learning Objectives

- ✅ Understand matrices as functions (transformations)
- ✅ Master matrix multiplication perspectives
- ✅ Interpret determinant geometrically
- ✅ Compute and apply matrix inverses
- ✅ Recognize transformations in ML: batch operations, layers, attention
- ✅ Understand composition of transformations

---

## 1. Matrices as Functions

### The Fundamental Perspective

A matrix **A** ∈ ℝᵐˣⁿ is a **linear transformation**:

```
T: ℝⁿ → ℝᵐ
T(x) = Ax
```

**Key properties of linear transformations**:
1. **Additivity**: T(u + v) = T(u) + T(v)
2. **Homogeneity**: T(αv) = αT(v)

Combined: T(αu + βv) = αT(u) + βT(v)

### Example: 2D Rotation

```python
import numpy as np

# Rotate by 45 degrees
θ = np.pi/4
R = np.array([[np.cos(θ), -np.sin(θ)],
              [np.sin(θ),  np.cos(θ)]])

# Apply to vector
v = np.array([1, 0])
v_rotated = R @ v  # [0.707, 0.707]

print(f"Original: {v}")
print(f"Rotated:  {v_rotated}")
```

### Visualization

See [matrix_transformations.png](/visualizations/matrix_transformations.png) - shows how different matrices transform the unit square:
- **Rotation**: Preserves shape and area
- **Scaling**: Stretches along axes
- **Shear**: Slants while preserving area
- **Reflection**: Flips orientation

---

## 2. Matrix Multiplication Perspectives

### Perspective 1: Dot Products (Row × Column)

```
     [a₁₁ a₁₂]   [x]   [a₁₁x + a₁₂y]
AB = [a₂₁ a₂₂] × [y] = [a₂₁x + a₂₂y]
```

Each element (AB)ᵢⱼ = rowᵢ(A) · colⱼ(B)

### Perspective 2: Linear Combination of Columns

```
[a₁ a₂] [x]   = x[a₁] + y[a₂]
        [y]
```

**Ax is a linear combination of columns of A**, weighted by components of x.

**ML Application**: Neural network output is linear combination of weight matrix columns!

### Perspective 3: Linear Combination of Rows

```
[x y] [a₁ᵀ]   = xa₁ᵀ + ya₂ᵀ
      [a₂ᵀ]
```

Row vector times matrix = linear combination of rows.

### Perspective 4: Composition of Transformations

```
(AB)x = A(Bx)
```

Multiply AB means: **first apply B, then apply A**.

**Order matters!** AB ≠ BA in general.

### Example: All Perspectives

```python
A = np.array([[2, 0],
              [0, 3]])

B = np.array([[1, 1],
              [0, 1]])

# Perspective 1: Element-wise
C_elem = np.zeros((2, 2))
for i in range(2):
    for j in range(2):
        C_elem[i, j] = np.dot(A[i, :], B[:, j])

# Perspective 2: Column combination (for specific x)
x = np.array([2, 1])
result_col = 2*A[:, 0] + 1*A[:, 1]

# Perspective 4: Composition
C_compose = A @ B

print(f"AB =\n{C_compose}")
print(f"First scale, then shear")
```

---

## 3. Common Transformations

### Identity Matrix

```
I = [1 0]
    [0 1]
```

**Effect**: Ix = x (no change)

**Property**: AI = IA = A

### Scaling Matrix

```
S = [sₓ  0 ]
    [0  sᵧ]
```

**Effect**: Stretches by sₓ in x-direction, sᵧ in y-direction

```python
S = np.array([[2, 0],
              [0, 0.5]])

v = np.array([1, 1])
Sv = S @ v  # [2, 0.5] - stretched in x, compressed in y
```

### Rotation Matrix

```
R(θ) = [cos(θ)  -sin(θ)]
       [sin(θ)   cos(θ)]
```

**Effect**: Rotates counterclockwise by angle θ

**Properties**:
- Preserves lengths: ||Rv|| = ||v||
- Preserves angles
- det(R) = 1
- R⁻¹ = Rᵀ (orthogonal matrix)

### Reflection Matrix

**Reflect across x-axis**:
```
Rₓ = [1   0]
     [0  -1]
```

**Reflect across y-axis**:
```
Rᵧ = [-1  0]
     [ 0  1]
```

**Reflect across line y=x**:
```
R₄₅ = [0  1]
      [1  0]
```

### Shear Matrix

**Horizontal shear**:
```
Sₕ = [1  k]
     [0  1]
```

**Effect**: x' = x + ky, y' = y

**Vertical shear**:
```
Sᵥ = [1  0]
     [k  1]
```

### Projection Matrix

**Project onto x-axis**:
```
Pₓ = [1  0]
     [0  0]
```

**Effect**: Collapses y-component to zero

**General projection onto line through origin with direction u**:
```
P = (uuᵀ)/(uᵀu)
```

---

## 4. Determinant: The Scaling Factor

### Definition

For 2×2 matrix:
```
det([a b]) = ad - bc
   [c d]
```

For 3×3 matrix (cofactor expansion):
```
det([a b c]) = a·det([e f]) - b·det([d f]) + c·det([d e])
   [d e f]           [h i]           [g i]           [g h]
   [g h i]
```

### Geometric Interpretation

**Determinant = signed volume scaling factor**

```
det(A) = Volume(T(unit cube)) / Volume(unit cube)
```

**Key cases**:
- |det(A)| = 2: Transformation doubles area/volume
- det(A) = 0: Transformation collapses space (singular matrix)
- det(A) > 0: Preserves orientation
- det(A) < 0: Reverses orientation (mirror flip)

### Properties

1. **Multiplicative**: det(AB) = det(A)·det(B)
2. **Transpose**: det(Aᵀ) = det(A)
3. **Inverse**: det(A⁻¹) = 1/det(A)
4. **Scalar**: det(αA) = αⁿ·det(A) for n×n matrix
5. **Row operations**:
   - Swap rows: det → -det
   - Multiply row by k: det → k·det
   - Add multiple of one row to another: det unchanged

### Example

```python
# Scaling matrix
S = np.array([[2, 0],
              [0, 3]])

det_S = np.linalg.det(S)  # = 6
# Area scales by factor of 6

# Shear matrix
H = np.array([[1, 2],
              [0, 1]])

det_H = np.linalg.det(H)  # = 1
# Shear preserves area!
```

### Visualization

```python
def visualize_determinant():
    """Show area scaling via determinant"""
    # Unit square
    square = np.array([[0, 1, 1, 0, 0],
                       [0, 0, 1, 1, 0]])

    A = np.array([[2, 0.5],
                  [0, 1.5]])

    transformed = A @ square

    original_area = 1.0
    transformed_area = abs(np.linalg.det(A))

    print(f"Original area: {original_area}")
    print(f"Transformed area: {transformed_area}")
    print(f"det(A) = {transformed_area}")
```

---

## 5. Matrix Inverse

### Definition

Matrix **A** is **invertible** if there exists **A⁻¹** such that:

```
AA⁻¹ = A⁻¹A = I
```

**Equivalently**, A is invertible if:
- det(A) ≠ 0
- rank(A) = n (full rank)
- Columns are linearly independent
- Null space is {0}

### Computing Inverse (2×2)

```
A = [a b]     ⟹    A⁻¹ = (1/det(A)) [ d  -b]
    [c d]                            [-c   a]
```

**Formula**:
```
A⁻¹ = (1/(ad-bc)) [ d  -b]
                   [-c   a]
```

### Computing Inverse (General)

**Method 1: Gaussian elimination**
```
[A | I] → row operations → [I | A⁻¹]
```

**Method 2: Adjugate formula**
```
A⁻¹ = (1/det(A)) · adj(A)
```

**Method 3: NumPy**
```python
A = np.array([[2, 1],
              [1, 3]])

A_inv = np.linalg.inv(A)

# Verify
print(A @ A_inv)  # Should be identity
print(np.allclose(A @ A_inv, np.eye(2)))  # True
```

### Properties of Inverses

1. **(A⁻¹)⁻¹ = A**
2. **(AB)⁻¹ = B⁻¹A⁻¹** (reverse order!)
3. **(Aᵀ)⁻¹ = (A⁻¹)ᵀ**
4. **det(A⁻¹) = 1/det(A)**

### Solving Linear Systems

**Problem**: Ax = b

**Solution (if A invertible)**:
```
x = A⁻¹b
```

**Example**:
```python
# System: 2x + y = 5
#         x + 3y = 8

A = np.array([[2, 1],
              [1, 3]])

b = np.array([5, 8])

# Method 1: Matrix inverse
x1 = np.linalg.inv(A) @ b

# Method 2: Direct solve (more stable)
x2 = np.linalg.solve(A, b)

print(f"Solution: x = {x2}")  # [1, 3]
```

**Important**: Don't actually compute A⁻¹ in practice! Use `np.linalg.solve()` instead - it's faster and more numerically stable.

---

## 6. Matrix Rank

### Definition

**Rank** = dimension of column space = number of linearly independent columns

**Equivalently**:
- Dimension of row space
- Number of pivot positions in row echelon form
- Number of non-zero singular values

### Rank Properties

For m×n matrix A:
- **rank(A) ≤ min(m, n)**
- **Full rank**: rank(A) = min(m, n)
- **Rank deficient**: rank(A) < min(m, n)

### Computing Rank

```python
A = np.array([[1, 2, 3],
              [2, 4, 6],
              [1, 1, 1]])

rank = np.linalg.matrix_rank(A)  # = 2
# Third row is dependent on first two

print(f"Rank: {rank}")
print(f"Matrix is {'full rank' if rank == min(A.shape) else 'rank deficient'}")
```

### ML Significance

**Low rank = reduced capacity**:
- Weight matrix with rank r < n means output lives in r-dimensional subspace
- Neural network layer can only represent rank(W) distinct features
- Bottleneck layers intentionally use low rank for compression

---

## 7. Special Matrices

### Diagonal Matrix

```
D = [d₁  0   0 ]
    [0  d₂   0 ]
    [0   0  d₃]
```

**Properties**:
- Easy to invert: D⁻¹ = diag(1/d₁, 1/d₂, 1/d₃)
- Easy to power: Dᵏ = diag(d₁ᵏ, d₂ᵏ, d₃ᵏ)
- Multiplication is scaling along coordinate axes

### Symmetric Matrix

```
A = Aᵀ
```

**Properties**:
- Real eigenvalues
- Orthogonal eigenvectors
- Always diagonalizable
- Common in ML (covariance matrices, Hessians)

### Orthogonal Matrix

```
QᵀQ = QQᵀ = I  ⟺  Q⁻¹ = Qᵀ
```

**Properties**:
- Preserves lengths: ||Qx|| = ||x||
- Preserves angles
- det(Q) = ±1
- Columns/rows form orthonormal basis

**Examples**: Rotation matrices, Householder reflections

### Positive Definite Matrix

```
xᵀAx > 0  for all x ≠ 0
```

**Properties**:
- All eigenvalues > 0
- Has Cholesky decomposition: A = LLᵀ
- Common in optimization (Hessian at minimum)

---

## 8. ML Connections

### Neural Network Layers

**Fully connected layer**:
```
h = σ(Wx + b)
```

- **W** is transformation matrix
- Maps input space ℝⁿ → feature space ℝᵐ
- Rank of W determines expressiveness
- Low rank W = bottleneck layer (autoencoders)

```python
# PyTorch example
import torch.nn as nn

layer = nn.Linear(in_features=784, out_features=128)
# W shape: (128, 784)
# Transforms 784-dim input → 128-dim features
```

### Batch Matrix Operations

**Process multiple examples at once**:
```
X = [x₁ x₂ ... xₙ]  (each column is an example)
Y = WX + b
```

**Shapes**:
- X: (input_dim, batch_size)
- W: (output_dim, input_dim)
- Y: (output_dim, batch_size)

```python
# Batch of 32 images, each 784 pixels
X = np.random.randn(784, 32)

# Weight matrix
W = np.random.randn(128, 784)

# Process entire batch at once
Y = W @ X  # Shape: (128, 32)
```

### Attention Mechanisms

**Scaled dot-product attention uses matrix operations**:
```
Attention(Q, K, V) = softmax(QKᵀ/√dₖ) V
```

**Each component is a matrix**:
- Q (queries): (n, dₖ)
- K (keys): (m, dₖ)
- V (values): (m, dᵥ)
- QKᵀ: Matrix multiplication computes all query-key similarities
- Result: (n, dᵥ)

### Convolutional Layers

**Convolution as matrix multiplication**:
```
output = W_conv * input
```

Can be implemented as:
1. **im2col**: Unfold input patches into columns
2. **Matrix multiply**: W @ unfolded_input
3. **Reshape**: Back to spatial dimensions

**Toeplitz structure**: Convolution matrices have special repeating structure

### Covariance Matrices

**Sample covariance**:
```
Σ = (1/n) XXᵀ
```

where columns of X are centered data points.

**Properties**:
- Symmetric
- Positive semi-definite
- Eigenvalues = variances along principal components
- Used in PCA, whitening, Mahalanobis distance

---

## 9. Practice Problems

### Problem 1: Composition of Transformations

Apply rotation by 90° followed by scaling by (2, 0.5). What's the combined matrix?

<details>
<summary>Solution</summary>

```python
# Rotation by 90°
R = np.array([[0, -1],
              [1,  0]])

# Scaling
S = np.array([[2, 0],
              [0, 0.5]])

# Combined: first rotate, then scale
# So we compute S @ R (right-to-left!)
T = S @ R

print(f"Combined transformation:\n{T}")
# [[0, -2]
#  [0.5, 0]]

# Verify with example
v = np.array([1, 0])
v_rotated = R @ v      # [0, 1]
v_final = S @ v_rotated  # [0, 0.5]
v_direct = T @ v       # [0, 0.5] ✓
```
</details>

### Problem 2: Determinant and Area

A parallelogram has vertices at (0,0), (3,1), (4,4), (7,5). Find its area using determinant.

<details>
<summary>Solution</summary>

```python
# Parallelogram defined by two vectors
v1 = np.array([3, 1])  # From origin to (3,1)
v2 = np.array([4, 4])  # From origin to (4,4)

# Form matrix with vectors as columns
A = np.column_stack([v1, v2])

# Area = |det(A)|
area = abs(np.linalg.det(A))

print(f"Area = |det(A)| = {area}")
# = |3*4 - 1*4| = |12 - 4| = 8
```
</details>

### Problem 3: Matrix Inverse

Find the inverse of A = [[3, 1], [2, 4]] and verify.

<details>
<summary>Solution</summary>

```python
A = np.array([[3, 1],
              [2, 4]])

# Check if invertible
det_A = np.linalg.det(A)
print(f"det(A) = {det_A}")  # = 10 (non-zero, so invertible)

# Compute inverse using 2x2 formula
# A⁻¹ = (1/det) [[d, -b], [-c, a]]
A_inv_formula = (1/det_A) * np.array([[4, -1],
                                       [-2, 3]])

# Using NumPy
A_inv = np.linalg.inv(A)

print(f"A⁻¹ =\n{A_inv}")

# Verify: A @ A⁻¹ = I
identity = A @ A_inv
print(f"\nA @ A⁻¹ =\n{identity}")
print(f"Is identity? {np.allclose(identity, np.eye(2))}")  # True
```
</details>

### Problem 4: Rank and Linear Systems

For what value of k does the matrix A = [[1, 2, 3], [2, 4, 6], [1, k, 3]] have rank < 3?

<details>
<summary>Solution</summary>

```python
# Row 2 = 2 × Row 1 always
# So rank ≤ 2 for any k

# Rank < 3 when Row 3 is in span of Rows 1 and 2
# This happens when Row 3 is a linear combination of Row 1

# Row 3 = α × Row 1
# [1, k, 3] = α[1, 2, 3]
# So: α = 1, k = 2, α = 1 ✓

# Answer: k = 2

# Verify
A = np.array([[1, 2, 3],
              [2, 4, 6],
              [1, 2, 3]])

rank = np.linalg.matrix_rank(A)
print(f"When k=2: rank(A) = {rank}")  # = 1

A2 = np.array([[1, 2, 3],
               [2, 4, 6],
               [1, 5, 3]])

rank2 = np.linalg.matrix_rank(A2)
print(f"When k=5: rank(A) = {rank2}")  # = 2
```
</details>

---

## 10. Code Examples

### Transformation Composition

```python
def compose_transformations(v, *matrices):
    """
    Apply sequence of transformations to vector.
    Transformations applied right-to-left.
    """
    result = v.copy()
    for M in reversed(matrices):
        result = M @ result
    return result

# Example: Rotate, then scale, then shear
R = np.array([[0, -1], [1, 0]])      # 90° rotation
S = np.array([[2, 0], [0, 0.5]])     # Scaling
H = np.array([[1, 0.5], [0, 1]])     # Shear

v = np.array([1, 0])

# Apply sequence
result = compose_transformations(v, H, S, R)
print(f"Result: {result}")

# Equivalent to single matrix
T = H @ S @ R
result2 = T @ v
print(f"Direct: {result2}")
```

### Solving Linear Systems

```python
def solve_system(A, b):
    """
    Solve Ax = b with diagnostics
    """
    det = np.linalg.det(A)
    rank = np.linalg.matrix_rank(A)
    n = A.shape[0]

    print(f"System diagnostics:")
    print(f"  det(A) = {det:.6f}")
    print(f"  rank(A) = {rank}")

    if abs(det) < 1e-10:
        print("  ⚠️  Matrix is singular or near-singular!")
        return None

    if rank < n:
        print("  ⚠️  Matrix is rank deficient!")
        return None

    # Solve
    x = np.linalg.solve(A, b)

    # Verify
    residual = np.linalg.norm(A @ x - b)
    print(f"  ✓ Solution found, residual = {residual:.2e}")

    return x

# Example
A = np.array([[2, 1], [1, 3]])
b = np.array([5, 8])

x = solve_system(A, b)
print(f"Solution: x = {x}")
```

---

## 11. Key Takeaways

### Conceptual
- ✅ Matrices are linear transformations, not just number arrays
- ✅ Matrix multiplication = composition of transformations
- ✅ Determinant measures volume scaling (and orientation)
- ✅ Inverse "undoes" transformation
- ✅ Rank measures dimensionality of output space

### Practical
- ✅ Use `np.linalg.solve()` instead of computing A⁻¹
- ✅ Check det(A) ≠ 0 before inverting
- ✅ Rank deficiency = information loss
- ✅ Order matters: AB ≠ BA

### ML-Specific
- ✅ Neural network layers are matrix transformations
- ✅ Batch processing uses matrix multiplication
- ✅ Low rank = reduced model capacity
- ✅ Attention uses matrix products for similarity
- ✅ Convolutions can be expressed as matrix multiplies

---

## 12. Visualizations

- [Matrix Transformations](/visualizations/matrix_transformations.png) - Rotation, scaling, shear, reflection

---

## 13. Additional Resources

- [Implementation Code](/implementations/matrices_transformations.py)
- [Interactive Playground](/playground) - Try transformations
- Next: [Module 1.4 - Fundamental Subspaces](/module/1.4)

---

## Quick Reference

```python
# Matrix operations
C = A @ B              # Matrix multiplication
A_inv = np.linalg.inv(A)   # Inverse (if exists)
det = np.linalg.det(A)     # Determinant
rank = np.linalg.matrix_rank(A)  # Rank

# Solve Ax = b
x = np.linalg.solve(A, b)  # Preferred method
x = np.linalg.inv(A) @ b   # Avoid in practice

# Common transformations (2D)
R = np.array([[np.cos(θ), -np.sin(θ)],
              [np.sin(θ),  np.cos(θ)]])  # Rotation

S = np.array([[sx, 0], [0, sy]])  # Scaling

# Check invertibility
invertible = (abs(np.linalg.det(A)) > 1e-10)

# Composition (apply B then A)
T = A @ B
```

---

**Ready for subspaces?** Continue to Module 1.4 to learn about null space, column space, row space, and left null space - the four fundamental subspaces of linear algebra.
