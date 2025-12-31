# Module 1.2: Norms and Inner Products

## Overview

Learn how to **measure** vectors - their size (norms) and similarity (inner products). These concepts are fundamental to understanding regularization, attention mechanisms, and similarity metrics in ML.

---

## 🎯 Learning Objectives

- ✅ Understand different types of norms (L1, L2, Lp, L∞)
- ✅ Compute and interpret inner products
- ✅ Apply Cauchy-Schwarz inequality
- ✅ Implement Gram-Schmidt orthogonalization
- ✅ Connect to ML: regularization, attention, cosine similarity

---

## 1. Norms: Measuring Vector Size

### What is a Norm?

A **norm** assigns a non-negative length to vectors.

**Formal requirements:**
1. ||v|| ≥ 0, and ||v|| = 0 ⟺ v = 0
2. ||αv|| = |α| · ||v||
3. ||u + v|| ≤ ||u|| + ||v|| (triangle inequality)

### Common Norms

**L1 Norm (Manhattan Distance)**
```
||v||₁ = |v₁| + |v₂| + ... + |vₙ| = Σᵢ |vᵢ|
```
- Sum of absolute values
- Named after Manhattan city blocks
- **ML**: Promotes sparsity in regularization

**L2 Norm (Euclidean Distance)**
```
||v||₂ = √(v₁² + v₂² + ... + vₙ²) = √(Σᵢ vᵢ²)
```
- Straight-line distance
- Most common norm
- **ML**: Standard regularization (weight decay)

**L∞ Norm (Maximum Norm)**
```
||v||∞ = max{|v₁|, |v₂|, ..., |vₙ|}
```
- Largest component in absolute value
- **ML**: Used in adversarial robustness

**Lp Norm (General)**
```
||v||_p = (|v₁|ᵖ + |v₂|ᵖ + ... + |vₙ|ᵖ)^(1/p)
```
- Generalizes L1, L2, L∞
- As p → ∞, Lp → L∞

### Visual Comparison

See [unit_balls.png](/visualizations/unit_balls.png) - shows unit balls for different norms:
- L1: Diamond shape
- L2: Circle
- L4: Rounded square
- L∞: Square

**Key Insight**: L1's diamond shape touches coordinate axes → sparse solutions!

---

## 2. Inner Products: Measuring Similarity

### Definition

Inner product ⟨u, v⟩ measures angle/similarity between vectors.

**Standard inner product (dot product)**:
```
⟨u, v⟩ = u · v = u₁v₁ + u₂v₂ + ... + uₙvₙ = Σᵢ uᵢvᵢ
```

### Geometric Interpretation

```
⟨u, v⟩ = ||u|| · ||v|| · cos(θ)
```

where θ is the angle between vectors.

**Key cases:**
- ⟨u, v⟩ > 0: Acute angle (similar direction)
- ⟨u, v⟩ = 0: Orthogonal (perpendicular)
- ⟨u, v⟩ < 0: Obtuse angle (opposite directions)

### Orthogonality

**Definition**: u and v are **orthogonal** if ⟨u, v⟩ = 0

**Properties:**
- Orthogonal vectors are independent
- Form "coordinate axes" in that space
- Pythagorean theorem: ||u + v||² = ||u||² + ||v||²

---

## 3. Cauchy-Schwarz Inequality

### Theorem

```
|⟨u, v⟩| ≤ ||u|| · ||v||
```

Equality holds ⟺ vectors are parallel.

### Proof Sketch

Consider ||u - tv||² ≥ 0 for all t. This is a quadratic in t.
- Expand: ||u||² - 2t⟨u,v⟩ + t²||v||² ≥ 0
- For non-negative quadratic: discriminant ≤ 0
- This gives: 4⟨u,v⟩² - 4||u||²||v||² ≤ 0
- Therefore: |⟨u,v⟩| ≤ ||u|| · ||v|| ✓

### Application

Enables definition of angle between vectors:
```
cos(θ) = ⟨u,v⟩ / (||u|| · ||v||)
```

This is well-defined because |cos(θ)| ≤ 1 (by Cauchy-Schwarz).

---

## 4. Cosine Similarity

### Definition

```
cos_sim(u, v) = ⟨u,v⟩ / (||u|| · ||v||)
```

**Range**: [-1, 1]
- +1: Same direction (identical)
- 0: Orthogonal (unrelated)
- -1: Opposite direction (negatives)

### ML Applications

**Document Similarity**:
```python
# TF-IDF vectors
doc1 = [0.5, 0.3, 0.0, 0.8]  # Feature frequencies
doc2 = [0.4, 0.2, 0.0, 0.9]  # Similar document
doc3 = [0.0, 0.0, 1.0, 0.0]  # Different topic

cos_sim(doc1, doc2) ≈ 0.98  # High similarity
cos_sim(doc1, doc3) ≈ 0.00  # No similarity
```

**Image Similarity**:
- Deep learning features as vectors
- Cosine similarity for retrieval

**Recommendation Systems**:
- User/item embeddings
- Find similar users/items

---

## 5. Gram-Schmidt Orthogonalization

### Problem

Given: Linearly independent vectors {v₁, v₂, ..., vₙ}

Want: Orthonormal vectors {u₁, u₂, ..., uₙ} spanning same space

### Algorithm

```
Step 1: Normalize first vector
    u₁ = v₁ / ||v₁||

Step 2-n: For each subsequent vector
    For k = 2, 3, ..., n:
        # Remove components parallel to previous u's
        w_k = v_k - Σⱼ₌₁ᵏ⁻¹ ⟨v_k, u_j⟩ u_j

        # Normalize
        u_k = w_k / ||w_k||
```

### Example

**Input**: v₁ = [3, 1], v₂ = [2, 2]

**Step 1**: Normalize v₁
```
u₁ = v₁/||v₁|| = [3,1]/√10 = [0.9487, 0.3162]
```

**Step 2**: Orthogonalize v₂
```
proj = ⟨v₂, u₁⟩ u₁ = 8/√10 · u₁ = [2.4, 0.8]
w₂ = v₂ - proj = [2,2] - [2.4,0.8] = [-0.4, 1.2]
u₂ = w₂/||w₂|| = [-0.3162, 0.9487]
```

**Verify**:
```
⟨u₁, u₂⟩ = 0.9487·(-0.3162) + 0.3162·0.9487 = 0 ✓
||u₁|| = ||u₂|| = 1 ✓
```

### Visualization

See [gram_schmidt.png](/visualizations/gram_schmidt.png)

### ML Application

**Orthogonal weight initialization**: Initialize neural network weights to be orthogonal for better gradient flow.

```python
# Initialize with Gram-Schmidt
W = np.random.randn(n, m)
Q, R = np.linalg.qr(W)  # QR decomposition uses Gram-Schmidt
# Q is now orthogonal
```

---

## 6. ML Connections

### Regularization

**L1 Regularization (Lasso)**
```
Loss = MSE + λ||w||₁
```

**Why it promotes sparsity:**
- L1 unit ball is diamond-shaped
- Corners lie on coordinate axes
- Optimal solution often at corners → sparse w

**L2 Regularization (Ridge/Weight Decay)**
```
Loss = MSE + λ||w||₂²
```

**Why it shrinks weights:**
- L2 unit ball is circle
- Uniformly penalizes all directions
- Shrinks weights toward zero

**Bayesian interpretation:**
- L2 = Gaussian prior: p(w) ∝ exp(-||w||₂²/(2σ²))
- L1 = Laplace prior: p(w) ∝ exp(-λ||w||₁)

### Attention Mechanisms

**Scaled dot-product attention:**
```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

**QK^T computes inner products:**
- Each element (QK^T)ᵢⱼ = ⟨query_i, key_j⟩
- Measures similarity between query and key
- Higher inner product = more attention

**Why divide by √d_k:**
- Variance of dot product grows with dimension
- Scaling prevents saturation of softmax

### Distance Metrics

**Euclidean distance**: L2 norm of difference
```
d(u, v) = ||u - v||₂
```

**Manhattan distance**: L1 norm of difference
```
d(u, v) = ||u - v||₁
```

**Cosine distance**: Based on angle
```
d(u, v) = 1 - cos_sim(u, v)
```

---

## 7. Practice Problems

### Problem 1: Compute Norms

For v = [3, -4], compute:
- L1 norm
- L2 norm
- L∞ norm

<details>
<summary>Solution</summary>

```python
import numpy as np
v = np.array([3, -4])

L1 = np.linalg.norm(v, ord=1)     # = 7
L2 = np.linalg.norm(v, ord=2)     # = 5
Linf = np.linalg.norm(v, ord=np.inf)  # = 4

print(f"L1: {L1}, L2: {L2}, L∞: {Linf}")
```
</details>

### Problem 2: Cauchy-Schwarz

Verify Cauchy-Schwarz for u = [1, 2, 3] and v = [4, 5, 6]

<details>
<summary>Solution</summary>

```python
u = np.array([1, 2, 3])
v = np.array([4, 5, 6])

inner = abs(np.dot(u, v))  # = 32
product = np.linalg.norm(u) * np.linalg.norm(v)  # ≈ 32.49

print(f"|⟨u,v⟩| = {inner}")
print(f"||u|| · ||v|| = {product:.2f}")
print(f"Inequality holds: {inner <= product} ✓")
```
</details>

### Problem 3: Gram-Schmidt

Orthonormalize v₁ = [1, 1, 0] and v₂ = [1, 0, 1]

<details>
<summary>Solution</summary>

```python
v1 = np.array([1, 1, 0])
v2 = np.array([1, 0, 1])

# Step 1
u1 = v1 / np.linalg.norm(v1)  # [0.707, 0.707, 0]

# Step 2
proj = np.dot(v2, u1) * u1    # [0.5, 0.5, 0]
w2 = v2 - proj                # [0.5, -0.5, 1]
u2 = w2 / np.linalg.norm(w2)  # [0.408, -0.408, 0.816]

# Verify
print(f"⟨u1, u2⟩ = {np.dot(u1, u2):.10f}")  # ≈ 0
print(f"||u1|| = {np.linalg.norm(u1)}")      # = 1
print(f"||u2|| = {np.linalg.norm(u2)}")      # = 1
```
</details>

---

## 8. Code Examples

### Cosine Similarity

```python
def cosine_similarity(u, v):
    """Compute cosine similarity between two vectors"""
    return np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))

# Document vectors (TF-IDF)
doc1 = np.array([0.5, 0.3, 0.0, 0.8])
doc2 = np.array([0.4, 0.2, 0.0, 0.9])
doc3 = np.array([0.0, 0.0, 1.0, 0.0])

print(f"sim(doc1, doc2) = {cosine_similarity(doc1, doc2):.3f}")
print(f"sim(doc1, doc3) = {cosine_similarity(doc1, doc3):.3f}")
```

### Gram-Schmidt Implementation

```python
def gram_schmidt(V):
    """
    Orthonormalize columns of V

    Args:
        V: matrix with vectors as columns (n × k)
    Returns:
        U: matrix with orthonormal vectors as columns
    """
    V = V.astype(float)
    n, k = V.shape
    U = np.zeros((n, k))

    for i in range(k):
        # Start with current vector
        u_i = V[:, i].copy()

        # Subtract projections onto previous vectors
        for j in range(i):
            u_i -= np.dot(U[:, j], V[:, i]) * U[:, j]

        # Normalize
        U[:, i] = u_i / np.linalg.norm(u_i)

    return U

# Test
V = np.array([[3, 1], [1, 2]]).T  # Columns are vectors
U = gram_schmidt(V)

print("Orthonormality check:")
print(f"U^T U =\n{U.T @ U}")  # Should be identity
```

---

## 9. Key Takeaways

### Conceptual
- ✅ Norms measure size; inner products measure similarity
- ✅ Different norms capture different notions of "length"
- ✅ Cauchy-Schwarz enables angle definition
- ✅ Gram-Schmidt creates orthonormal bases

### Practical
- ✅ L1 promotes sparsity (diamond geometry)
- ✅ L2 shrinks uniformly (circular geometry)
- ✅ Cosine similarity: range [-1, 1], robust to magnitude
- ✅ Orthogonal vectors are independent and simplify computations

### ML-Specific
- ✅ Regularization = geometric constraint on weights
- ✅ Attention uses inner products for similarity
- ✅ Cosine similarity for embeddings/retrieval
- ✅ Orthogonal initialization improves training

---

## 10. Visualizations

- [Unit Balls](/visualizations/unit_balls.png) - L1, L2, L4, L∞ comparison
- [Gram-Schmidt Process](/visualizations/gram_schmidt.png) - Orthogonalization visualization

---

## 11. Additional Resources

- [Implementation Code](/implementations/norms_and_inner_products.py)
- [Interactive Playground](/playground) - Try norm computations
- Next: [Module 1.3 - Matrices as Transformations](/module/1.3)

---

**Quick Reference**

```python
# Norms
L1 = np.linalg.norm(v, ord=1)
L2 = np.linalg.norm(v, ord=2)  # or just np.linalg.norm(v)
Linf = np.linalg.norm(v, ord=np.inf)

# Inner product
inner = np.dot(u, v)

# Cosine similarity
cos_sim = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))

# Orthogonality test
orthogonal = (abs(np.dot(u, v)) < 1e-10)

# Gram-Schmidt (via QR)
Q, R = np.linalg.qr(V)  # Q is orthonormal
```
