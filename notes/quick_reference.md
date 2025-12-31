# Quick Reference: Mathematics for ML/DL

## Module 1.1: Vectors and Vector Spaces

### Core Definitions

**Vector Space**: Set V with addition (+) and scalar multiplication (·) satisfying 8 axioms:
1. Closure under +
2. Commutativity: u + v = v + u
3. Associativity: (u+v)+w = u+(v+w)
4. Identity: ∃0 such that v+0 = v
5. Inverse: ∃(-v) such that v+(-v) = 0
6. Closure under scalar ·
7. Distributivity: α(u+v) = αu + αv
8. Distributivity: (α+β)v = αv + βv

**Subspace Test** (only need 3 conditions):
1. Contains **0**
2. Closed under addition
3. Closed under scalar multiplication

**Linear Independence**: v₁, ..., vₖ independent ⟺ α₁v₁ + ... + αₖvₖ = 0 implies all αᵢ = 0

**Span**: span(v₁, ..., vₖ) = {all linear combinations of v₁, ..., vₖ}

**Basis**: Linearly independent set that spans the space

**Dimension**: Number of vectors in any basis = dim(V)

### Quick Tests

| Check | Method |
|-------|--------|
| Independence | rank(A) = # of vectors (where A = [v₁\|v₂\|...\|vₖ]) |
| Dimension | dim(span) = rank(A) |
| Subspace | Contains 0? Closed under + and ·? |

### ML Connections

| Concept | ML Application |
|---------|----------------|
| Vectors | Feature vectors, embeddings, gradients |
| Vector space | Space of all possible inputs/outputs |
| Subspace | Span of training data, model hypothesis class |
| Linear independence | Non-redundant features |
| Rank | Effective dimension of data |
| Basis | Minimal set of features needed |

### Common Pitfalls

❌ **NOT vector spaces**:
- Upper half-plane {(x,y): y ≥ 0} — fails scalar multiplication
- Any set NOT containing origin
- Positive reals ℝ₊ — no additive inverse

❌ **NOT subspaces**:
- Planes/lines not through origin
- Unions of subspaces (e.g., coordinate planes in ℝ³)
- Sets defined by inequalities

✅ **ARE subspaces**:
- Null space: {x : Ax = 0}
- Column space: {Ax : x ∈ ℝⁿ}
- Any line/plane through origin
- Span of any vectors

### Code Snippets

```python
import numpy as np

# Test linear independence
A = np.column_stack([v1, v2, v3])
independent = np.linalg.matrix_rank(A) == A.shape[1]

# Find dimension of span
dimension = np.linalg.matrix_rank(A)

# Check if w is in span(v1, v2, ...)
# Solve: A @ coeffs = w
coeffs, residuals, rank, s = np.linalg.lstsq(A, w, rcond=None)
in_span = np.allclose(A @ coeffs, w)

# Detect numerical issues
condition_number = np.linalg.cond(A)  # Large (>1e10) = trouble
```

---

## Coming Soon

- **Module 1.2**: Norms and Inner Products
- **Module 1.3**: Matrices as Linear Transformations
- **Module 1.4**: Eigendecomposition
- **Module 1.5**: SVD
