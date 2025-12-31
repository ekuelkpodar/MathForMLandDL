# Module 1.1: Vectors and Vector Spaces

## Overview

This module introduces the fundamental concept of vector spaces - the mathematical framework that underlies all of machine learning. You'll learn what vectors really are (beyond just "lists of numbers"), understand the algebraic structure they live in, and see how this connects to everything from word embeddings to neural network layers.

---

## 🎯 Learning Objectives

By the end of this module, you will be able to:

- ✅ Explain the dual nature of vectors (geometric and algebraic)
- ✅ Verify if a set forms a vector space
- ✅ Test if a subset is a subspace
- ✅ Determine linear independence of vectors
- ✅ Find basis and dimension of vector spaces
- ✅ Understand how these concepts apply to ML (embeddings, features, model capacity)

---

## 1. What is a Vector?

### Two Essential Perspectives

**Geometric Perspective (Arrows in Space)**
- A vector is a directed line segment
- Has magnitude (length) and direction
- Lives in ℝ², ℝ³, or higher-dimensional spaces
- Operations have visual meaning

**Algebraic Perspective (Lists of Numbers)**
- A vector is an ordered tuple: **v** = [v₁, v₂, ..., vₙ]
- Each number is a component/coordinate
- Operations are numerical (component-wise)

### Critical Insight

These perspectives are **equivalent**! The "list of numbers" represents coordinates relative to some basis vectors (usually the standard basis).

### Example

```python
import numpy as np

# Vector as array (algebraic)
v = np.array([3, 4])

# Geometric properties
magnitude = np.linalg.norm(v)  # ||v|| = 5
direction = v / magnitude       # Unit vector

print(f"Vector: {v}")
print(f"Magnitude: {magnitude}")
print(f"Direction: {direction}")
```

### Visualization

See: [vector_dual_perspective.png](/visualizations/vector_dual_perspective.png)

---

## 2. Vector Spaces (The Formal Definition)

### What is a Vector Space?

A **vector space** V over field 𝔽 (usually ℝ or ℂ) is a set equipped with:
1. **Vector addition**: + : V × V → V
2. **Scalar multiplication**: · : 𝔽 × V → V

### The Eight Axioms

These operations must satisfy:

**Addition Properties:**
1. **Closure**: u, v ∈ V ⟹ u + v ∈ V
2. **Commutativity**: u + v = v + u
3. **Associativity**: (u + v) + w = u + (v + w)
4. **Identity**: ∃ **0** ∈ V such that v + **0** = v
5. **Inverse**: ∀v ∈ V, ∃(−v) such that v + (−v) = **0**

**Scalar Multiplication Properties:**
6. **Closure**: α ∈ 𝔽, v ∈ V ⟹ αv ∈ V
7. **Distributivity (scalar)**: α(u + v) = αu + αv
8. **Distributivity (vector)**: (α + β)v = αv + βv

### Why Do We Care?

Vector spaces provide the **algebraic structure** that makes linear algebra work. All the operations we do in ML (adding gradients, scaling weights, computing linear combinations) are valid because we're working in vector spaces.

### Examples of Vector Spaces

✅ **ℝⁿ** - n-dimensional real vectors (most common in ML)
✅ **Matrices** - m×n matrices form a vector space
✅ **Polynomials** - polynomials of degree ≤ n
✅ **Functions** - continuous functions form a vector space

### Non-Examples (What's NOT a Vector Space?)

❌ **Upper half-plane** {(x,y) : y ≥ 0} - Fails scalar multiplication (negative scalars)
❌ **Positive reals** ℝ₊ - No additive inverse
❌ **Integer vectors** ℤⁿ - Not closed under scalar multiplication (½v ∉ ℤⁿ)

---

## 3. Subspaces

### Definition

A **subspace** S of vector space V is a subset that is itself a vector space under the same operations.

### Simplified Test

Instead of checking all 8 axioms, just verify:
1. **Contains zero**: **0** ∈ S
2. **Closed under addition**: u, v ∈ S ⟹ u + v ∈ S
3. **Closed under scalar multiplication**: v ∈ S, α ∈ 𝔽 ⟹ αv ∈ S

### Examples

✅ **Lines through origin** in ℝ³
✅ **Planes through origin** in ℝ³
✅ **{0}** (trivial subspace)
✅ **Entire space** V
✅ **Null space** N(A) = {x : Ax = **0**}
✅ **Column space** C(A) = {Ax : x ∈ ℝⁿ}

### Non-Examples

❌ **Lines NOT through origin** - Missing zero vector
❌ **Unit sphere** {v : ||v|| = 1} - Not closed under addition or scaling
❌ **Union of coordinate planes** - Not closed under addition

### Test Example

**Question**: Is S = {(x, y, z) : x + y + z = 0} a subspace of ℝ³?

**Solution**:
1. Zero vector: (0,0,0) satisfies 0+0+0=0 ✓
2. Closure under addition: If x₁+y₁+z₁=0 and x₂+y₂+z₂=0, then (x₁+x₂)+(y₁+y₂)+(z₁+z₂)=0 ✓
3. Closure under scalar mult: If x+y+z=0, then αx+αy+αz=α(x+y+z)=0 ✓

**Answer**: Yes! S is a plane through the origin.

---

## 4. Linear Combinations, Span, and Basis

### Linear Combination

A **linear combination** of vectors v₁, v₂, ..., vₖ is:

```
α₁v₁ + α₂v₂ + ... + αₖvₖ
```

where α₁, α₂, ..., αₖ are scalars.

### Span

The **span** of vectors is the set of all possible linear combinations:

```
span(v₁, v₂, ..., vₖ) = {α₁v₁ + α₂v₂ + ... + αₖvₖ : αᵢ ∈ 𝔽}
```

**Key Fact**: span(v₁, ..., vₖ) is always a subspace!

### Geometric Intuition

In ℝ³:
- span of 1 non-zero vector → **line** through origin
- span of 2 non-parallel vectors → **plane** through origin
- span of 3 non-coplanar vectors → **all of ℝ³**

### Basis

Vectors {v₁, v₂, ..., vₙ} form a **basis** for V if:
1. They **span** V (every vector in V can be written as linear combination)
2. They are **linearly independent** (no redundancy)

### Dimension

**Dimension** = number of vectors in any basis = dim(V)

**Important**: All bases of the same vector space have the same number of vectors!

### Standard Basis for ℝⁿ

```
e₁ = [1, 0, 0, ..., 0]
e₂ = [0, 1, 0, ..., 0]
...
eₙ = [0, 0, 0, ..., 1]
```

Any vector v = [v₁, v₂, ..., vₙ] can be written as: v = v₁e₁ + v₂e₂ + ... + vₙeₙ

---

## 5. Linear Independence

### Definition

Vectors v₁, v₂, ..., vₖ are **linearly independent** if:

```
α₁v₁ + α₂v₂ + ... + αₖvₖ = 0  ⟹  α₁ = α₂ = ... = αₖ = 0
```

Only the **trivial solution** (all zeros) makes the combination equal zero.

### Equivalently (Contrapositive)

They are **linearly dependent** if there exists a non-trivial combination that equals zero.

### Geometric Meaning

**In ℝ²:**
- Independent: Not parallel
- Dependent: Parallel (one is scalar multiple of other)

**In ℝ³:**
- 2 vectors dependent: Parallel
- 3 vectors dependent: Coplanar (lie in same plane)

**General:**
- Dependent = Redundancy
- One vector can be written as combination of others

### Testing Linear Independence

**Method 1: Rank**
Form matrix A = [v₁ | v₂ | ... | vₖ] with vectors as columns.
Vectors are independent ⟺ rank(A) = k

**Method 2: Determinant (square matrices only)**
If k = n and A is n×n: independent ⟺ det(A) ≠ 0

**Method 3: Solve homogeneous system**
Solve Ax = 0. Independent ⟺ only solution is x = 0

### Example

```python
import numpy as np

v1 = np.array([1, 2, 3])
v2 = np.array([4, 5, 6])
v3 = np.array([7, 8, 9])

# Form matrix
A = np.column_stack([v1, v2, v3])

# Check rank
rank = np.linalg.matrix_rank(A)
num_vectors = A.shape[1]

if rank == num_vectors:
    print("Linearly independent ✓")
else:
    print(f"Linearly dependent: rank={rank} < {num_vectors}")

# Check determinant
det = np.linalg.det(A)
print(f"Determinant: {det:.6f}")
# If det ≈ 0, vectors are dependent
```

### Visualization

See: [linear_dependence.png](/visualizations/linear_dependence.png)

---

## 6. ML Connections

### Word Embeddings

**Vectors in semantic space**:
- Each word → vector in ℝᵈ (typically d=300-1024)
- The vector space captures semantic relationships
- Linear combinations have meaning!

**Famous example**:
```
king - man + woman ≈ queen
```

This works because embeddings preserve semantic direction vectors (e.g., gender direction).

### Feature Vectors

**Each data point is a vector**:
- x = [age, income, credit_score, ...]
- Lives in feature space ℝⁿ
- The span of training data determines what model can learn

**Linear independence in features**:
```python
# BAD: Dependent features
features = [
    'num_bedrooms',
    'num_bathrooms',
    'total_rooms'  # = bedrooms + bathrooms (dependent!)
]
```

Dependent features cause:
- Numerical instability
- Large condition numbers
- Unreliable coefficient estimates

### Neural Network Layers

**Each layer is a linear transformation** (before non-linearity):
```
h = σ(Wx + b)
```

- W is a matrix (linear transformation)
- Rank of W determines output subspace dimension
- If rank(W) < output_dim, model has reduced capacity

### Model Capacity and Rank

**Underdetermined systems**:
- More parameters than training examples
- rank(X) < num_parameters
- Infinitely many solutions exist
- Related to overfitting

---

## 7. Common Pitfalls

### ❌ Mistake: "Vectors are just lists"

**Wrong thinking**: Vectors are containers for numbers

**Right thinking**: Vectors are elements of structured algebraic systems. The structure (vector space axioms) is what makes linear algebra work.

### ❌ Mistake: Confusing span with set

**Wrong**: span({v₁, v₂}) = {v₁, v₂}

**Right**: span({v₁, v₂}) = {α₁v₁ + α₂v₂ : α₁, α₂ ∈ ℝ}

The span is ALL linear combinations, not just the original vectors.

### ❌ Mistake: Thinking dependent features are okay

**Impact on ML**:
```python
# This will cause problems!
X = np.column_stack([
    area,
    bedrooms,
    bathrooms,
    bedrooms + bathrooms  # Dependent!
])

# Results in:
# - High condition number
# - Unstable coefficients
# - Numerical errors
```

### ❌ Mistake: Forgetting zero vector requirement

**Non-subspace example**:
S = {(x, y) : x + y = 1}  # A line NOT through origin

This is NOT a subspace because (0, 0) ∉ S.

---

## 8. Practice Problems

### Problem 1: Vector Space Verification

Is V = {(x, y) : x, y ≥ 0} (first quadrant) a vector space?

<details>
<summary>Click for solution</summary>

**No!** Fails scalar multiplication.

Counterexample: Let v = (1, 1) ∈ V and α = -1.
Then αv = (-1, -1) ∉ V (not in first quadrant).

Violates axiom 6 (closure under scalar multiplication).
</details>

### Problem 2: Subspace Testing

Is S = {(x, 2x, 3x) : x ∈ ℝ} a subspace of ℝ³?

<details>
<summary>Click for solution</summary>

**Yes!**

1. Contains zero: x=0 gives (0,0,0) ✓
2. Closure under addition:
   (x₁,2x₁,3x₁) + (x₂,2x₂,3x₂) = (x₁+x₂, 2(x₁+x₂), 3(x₁+x₂)) ✓
3. Closure under scalar mult:
   α(x,2x,3x) = (αx, 2αx, 3αx) has same form ✓

S is a line through the origin with direction [1,2,3].
</details>

### Problem 3: Linear Independence

Are v₁=[1,2], v₂=[2,4], v₃=[3,6] linearly independent?

<details>
<summary>Click for solution</summary>

**No!** They're dependent.

Observation: v₂ = 2v₁ and v₃ = 3v₁

All three vectors are parallel (same direction).

Verification:
```python
A = np.array([[1,2,3], [2,4,6]])
rank = np.linalg.matrix_rank(A)  # = 1
# rank < num_vectors ⟹ dependent
```

Dependency: 2v₁ - v₂ = 0 (non-trivial combination)
</details>

---

## 9. Interactive Examples

### Try in Playground

Go to [Code Playground](/playground) and try:

```python
import numpy as np

# Test linear independence
v1 = np.array([1, 2, 3])
v2 = np.array([4, 5, 6])
v3 = np.array([7, 8, 9])

A = np.column_stack([v1, v2, v3])
rank = np.linalg.matrix_rank(A)

print(f"Rank: {rank}")
print(f"Number of vectors: {A.shape[1]}")
print(f"Independent? {rank == A.shape[1]}")

# Find the dependency
# Hint: v3 = 2v2 - v1
print(f"\nVerify: 2v2 - v1 = {2*v2 - v1}")
print(f"Should equal v3 = {v3}")
```

---

## 10. Key Takeaways

### Conceptual
- ✅ Vectors have dual nature: geometric (arrows) and algebraic (lists)
- ✅ Vector spaces provide the algebraic structure for linear algebra
- ✅ Subspaces are "flat" through the origin
- ✅ Linear independence = no redundancy
- ✅ Basis = minimal spanning set = maximal independent set

### Practical
- ✅ Use rank to test independence: rank(A) = # vectors
- ✅ Dependent features cause numerical problems in ML
- ✅ Span of training data limits model capacity
- ✅ Dimension measures "degrees of freedom"

### ML-Specific
- ✅ Word embeddings live in vector spaces
- ✅ Feature engineering should avoid dependencies
- ✅ Neural network rank affects expressiveness
- ✅ Understanding span helps debug model limitations

---

## 11. Additional Resources

### Visualizations
- [Vector Dual Perspective](/visualizations/vector_dual_perspective.png)
- [Vector Addition](/visualizations/vector_addition.png)
- [Span in 2D](/visualizations/span_2d.png)
- [Span in 3D](/visualizations/span_3d.png)
- [Linear Dependence](/visualizations/linear_dependence.png)
- [Word Embeddings](/visualizations/word_embeddings.png)

### Code
- [Full Implementation](/implementations/vectors_and_spaces.py)
- [Exercises](/exercises/ex1_vectors_and_spaces.py)
- [Solutions](/solutions/sol1_vectors_and_spaces.py)

### Next Module
Continue to [Module 1.2: Norms and Inner Products](/module/1.2)

---

## Quick Reference

```python
# Linear independence
A = np.column_stack([v1, v2, v3])
independent = (np.linalg.matrix_rank(A) == A.shape[1])

# Find span dimension
dimension = np.linalg.matrix_rank(A)

# Test if w in span(v1, v2, ...)
coeffs = np.linalg.lstsq(A, w, rcond=None)[0]
in_span = np.allclose(A @ coeffs, w)

# Detect numerical issues
condition_number = np.linalg.cond(A)
# Large (>1e10) = trouble!
```

---

**Master this module before moving on!** Everything in linear algebra builds on these foundations.
