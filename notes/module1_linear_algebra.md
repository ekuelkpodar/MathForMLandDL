# Module 1: Linear Algebra - The Skeleton of ML

## 1.1 Vectors and Vector Spaces

### What is a Vector? Two Essential Perspectives

A vector is **not** just "a list of numbers" or "an arrow in space" — it's both, and understanding this duality is critical for machine learning.

#### Perspective 1: Geometric (Arrows)
- A vector is a directed line segment with **magnitude** and **direction**
- Lives in some geometric space (ℝ², ℝ³, or higher dimensions)
- Operations have geometric meaning:
  - Addition: Tip-to-tail rule (parallelogram law)
  - Scalar multiplication: Stretching/shrinking and flipping

#### Perspective 2: Algebraic (Lists of Numbers)
- A vector is an ordered tuple of numbers: **v** = [v₁, v₂, ..., vₙ]
- Each number is a **component** or **coordinate**
- Operations are numerical:
  - Addition: Component-wise sum
  - Scalar multiplication: Multiply each component

**Critical Insight**: These perspectives are equivalent. The "list of numbers" represents coordinates relative to some basis vectors.

---

### Vector Spaces (Formal Definition)

A **vector space** V over a field F (usually ℝ or ℂ) is a set equipped with two operations:
1. **Vector addition**: V × V → V
2. **Scalar multiplication**: F × V → V

These operations must satisfy **8 axioms**:

1. **Closure under addition**: u + v ∈ V for all u, v ∈ V
2. **Commutativity**: u + v = v + u
3. **Associativity**: (u + v) + w = u + (v + w)
4. **Identity element**: ∃ 0 ∈ V such that v + 0 = v
5. **Inverse element**: ∀v ∈ V, ∃(-v) such that v + (-v) = 0
6. **Closure under scalar multiplication**: αv ∈ V for all α ∈ F, v ∈ V
7. **Distributivity (scalar)**: α(u + v) = αu + αv
8. **Distributivity (vector)**: (α + β)v = αv + βv

**Why We Care**: Machine learning operates in vector spaces. Your data points, model weights, gradients — all vectors in some space. Understanding the space structure tells us what operations are valid and what properties hold.

---

### Subspaces

A **subspace** S of vector space V is a subset that is itself a vector space (under the same operations).

**Test for Subspace** (much simpler than checking all 8 axioms):
1. **0** ∈ S (contains zero vector)
2. Closed under addition: u, v ∈ S ⟹ u + v ∈ S
3. Closed under scalar multiplication: v ∈ S, α ∈ F ⟹ αv ∈ S

**Examples**:
- Lines through the origin in ℝ³
- Planes through the origin in ℝ³
- {0} (trivial subspace)
- The whole space V

**Non-examples** (why they fail):
- A line NOT through origin (no zero vector)
- A circle (not closed under addition or scalar multiplication)

---

### Linear Combinations, Span, and Basis

#### Linear Combination
A **linear combination** of vectors v₁, v₂, ..., vₖ is:
```
α₁v₁ + α₂v₂ + ... + αₖvₖ
```
where α₁, α₂, ..., αₖ are scalars.

#### Span
The **span** of vectors {v₁, v₂, ..., vₖ} is the set of **all possible linear combinations**:
```
span(v₁, v₂, ..., vₖ) = {α₁v₁ + α₂v₂ + ... + αₖvₖ : αᵢ ∈ F}
```

**Key Fact**: span(v₁, ..., vₖ) is always a subspace.

**Geometric Intuition**:
- span of 1 non-zero vector in ℝ³: a line through origin
- span of 2 non-parallel vectors in ℝ³: a plane through origin
- span of 3 non-coplanar vectors in ℝ³: all of ℝ³

#### Basis
A set of vectors {v₁, v₂, ..., vₙ} is a **basis** for V if:
1. They **span** V (can reach any vector in V)
2. They are **linearly independent** (no redundancy)

**Dimension**: The number of vectors in a basis = dim(V)

**Standard Basis** in ℝⁿ:
```
e₁ = [1, 0, 0, ..., 0]
e₂ = [0, 1, 0, ..., 0]
...
eₙ = [0, 0, 0, ..., 1]
```

---

### Linear Independence

Vectors v₁, v₂, ..., vₖ are **linearly independent** if:
```
α₁v₁ + α₂v₂ + ... + αₖvₖ = 0  ⟹  α₁ = α₂ = ... = αₖ = 0
```

In other words: The **only** solution to the equation is the **trivial solution** (all zeros).

**Equivalently** (contrapositive): They are **linearly dependent** if ∃ some non-trivial combination that equals zero.

**Geometric Meaning**:
- In ℝ²: Two vectors are dependent ⟺ they're parallel (one is a scalar multiple of the other)
- In ℝ³: Three vectors are dependent ⟺ they're coplanar
- General: Dependent = redundancy, one vector can be written as combination of others

**Why This Matters in ML**:
- **Feature redundancy**: Dependent features add no information
- **Model capacity**: Basis size determines representational power
- **Numerical issues**: Near-dependence causes ill-conditioning

---

### ML Connections

1. **Word Embeddings**: Each word → vector in ℝᵈ (typically d=300-1024)
   - The vector space captures semantic relationships
   - Linear combinations have meaning: king - man + woman ≈ queen

2. **Feature Vectors**: Each data point → vector in ℝⁿ (n = number of features)
   - The span of your training data determines what your model can learn
   - More diverse training data = larger span = better coverage

3. **Neural Network Layers**: Each layer applies a linear transformation (matrix multiply) then non-linearity
   - The layer's output space is a subspace (if no non-linearity)
   - Rank of weight matrix = dimension of output subspace

4. **Overfitting**: More parameters than training examples → underdetermined system
   - Related to linear independence and basis size
   - Infinitely many solutions exist

---

## Code Demonstrations

See accompanying Python files in `/implementations/` for:
- Verifying vector space axioms numerically
- Visualizing span in 2D and 3D
- Detecting linear dependence
- Edge cases with numerical precision

---

## 1.2 Norms and Inner Products

### Norms: Measuring Vector Size

**L1 Norm** (Manhattan): ||v||₁ = Σ|vᵢ| - Promotes sparsity in ML  
**L2 Norm** (Euclidean): ||v||₂ = √(Σvᵢ²) - Standard distance  
**L∞ Norm** (Max): ||v||∞ = max|vᵢ| - Maximum component  

**ML Connection**: L1 regularization → sparsity, L2 regularization → weight decay

### Inner Products: Measuring Similarity

⟨u, v⟩ = Σuᵢvᵢ = ||u|| · ||v|| · cos(θ)

**Cauchy-Schwarz**: |⟨u, v⟩| ≤ ||u|| · ||v||

**ML Applications**:
- Attention mechanisms: QK^T computes inner products
- Cosine similarity for document/image retrieval
- Kernel methods in SVMs

---

## 1.3 Matrices as Linear Transformations

Matrices represent linear transformations. Determinant = volume scaling factor.

**ML Connection**: Understanding transformations helps debug neural network layers.

---

## 1.5 Eigendecomposition

Av = λv (eigenvector v, eigenvalue λ)

**ML Applications**:
- PCA: Eigenvectors of covariance matrix
- Graph neural networks: Spectral methods
- Stability analysis: |λ| < 1 for convergence

---

See implementations in `/implementations/` directory.
