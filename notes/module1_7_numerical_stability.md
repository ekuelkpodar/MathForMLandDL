# Module 1.7: Numerical Stability and Conditioning

## Overview

Real computers use **finite precision** arithmetic, leading to roundoff errors that can accumulate catastrophically. Understanding numerical stability is critical for implementing robust ML algorithms, avoiding numerical disasters, and choosing appropriate algorithms.

---

## 🎯 Learning Objectives

- ✅ Understand floating-point representation and machine epsilon
- ✅ Identify sources of numerical instability
- ✅ Compute and interpret condition numbers
- ✅ Choose numerically stable algorithms
- ✅ Apply to ML: avoid matrix inversion, use QR/SVD, numerical gradient checking
- ✅ Recognize when results are numerically unreliable

---

## 1. Floating-Point Arithmetic

### IEEE 754 Standard

**Double precision (64-bit)**:
```
Number = (-1)^sign × (1 + mantissa) × 2^exponent

- Sign: 1 bit
- Exponent: 11 bits
- Mantissa: 52 bits
```

**Key properties**:
- **Machine epsilon** (ε): Smallest number where 1 + ε ≠ 1
- Double precision: ε ≈ 2.22 × 10⁻¹⁶
- Single precision: ε ≈ 1.19 × 10⁻⁷

```python
import numpy as np

# Machine epsilon
eps_double = np.finfo(np.float64).eps
eps_single = np.finfo(np.float32).eps

print(f"Double precision epsilon: {eps_double:.3e}")
print(f"Single precision epsilon: {eps_single:.3e}")

# Demonstration
print(f"\n1.0 + eps/2 == 1.0? {1.0 + eps_double/2 == 1.0}")  # True
print(f"1.0 + eps == 1.0? {1.0 + eps_double == 1.0}")      # False

# Representable range
info = np.finfo(np.float64)
print(f"\nSmallest positive: {info.tiny:.3e}")
print(f"Largest: {info.max:.3e}")
```

### Roundoff Errors

**Basic operations** introduce error:

```
fl(a + b) = (a + b)(1 + δ),  |δ| ≤ ε
```

**Example**: Catastrophic cancellation

```python
# Bad: Loss of precision
a = 1.0
b = 1e-16
c = 1e-16

result_bad = (a + b) - a  # = 0.0 (should be b)
print(f"(1 + 10⁻¹⁶) - 1 = {result_bad}")  # Lost b!

# Better: Reorder operations
result_good = b + (a - a)  # = b
print(f"10⁻¹⁶ + (1 - 1) = {result_good}")

# Catastrophic cancellation
x = 1.0
y = 1.0 + 1e-8

# Bad
diff_bad = (y**2 - x**2) / (y - x)  # Cancellation in numerator

# Good: Factor first
diff_good = y + x

print(f"\nBad:  {diff_bad}")
print(f"Good: {diff_good}")
print(f"True: {2.0 + 1e-8}")
```

---

## 2. Condition Number

### Definition

**Condition number** measures sensitivity of output to input perturbations:

```
κ(problem) = (relative change in output) / (relative change in input)
```

**For linear systems Ax = b**:

```
κ(A) = ||A|| · ||A⁻¹||
```

**Using singular values**:

```
κ(A) = σ_max / σ_min
```

### Interpretation

- **κ ≈ 1**: Well-conditioned (robust to errors)
- **κ ≈ 10³**: Moderately conditioned (lose ~3 digits)
- **κ ≈ 10⁶**: Ill-conditioned (lose ~6 digits)
- **κ ≈ 1/ε**: Very ill-conditioned (unreliable)
- **κ = ∞**: Singular (no solution)

```python
def analyze_conditioning(A):
    """
    Analyze conditioning of matrix
    """
    cond = np.linalg.cond(A)

    print(f"Condition number: {cond:.2e}")

    digits_lost = np.log10(cond)
    print(f"Expected digits lost: {digits_lost:.1f}")

    if cond < 10:
        status = "✓ Well-conditioned"
    elif cond < 1e3:
        status = "⚠️  Moderately conditioned"
    elif cond < 1e6:
        status = "⚠️⚠️  Ill-conditioned"
    elif cond < 1/np.finfo(float).eps:
        status = "❌ Severely ill-conditioned"
    else:
        status = "❌❌ Essentially singular"

    print(status)

    return cond

# Examples
print("Well-conditioned matrix:")
A_good = np.eye(3)
analyze_conditioning(A_good)

print("\nIll-conditioned matrix (Hilbert):")
n = 5
A_bad = np.array([[1/(i+j+1) for j in range(n)] for i in range(n)])
analyze_conditioning(A_bad)
```

### Example: Solving Linear Systems

```python
def test_conditioning_effect():
    """
    Show effect of conditioning on solution accuracy
    """
    # Well-conditioned
    A_good = np.array([[1, 0], [0, 1]])
    b = np.array([1, 1])

    x_good = np.linalg.solve(A_good, b)
    print(f"Well-conditioned:")
    print(f"  True solution: {b}")
    print(f"  Computed: {x_good}")
    print(f"  Error: {np.linalg.norm(x_good - b):.2e}")

    # Ill-conditioned
    A_bad = np.array([[1, 1], [1, 1 + 1e-10]])
    b_bad = np.array([2, 2])

    x_bad = np.linalg.solve(A_bad, b_bad)
    x_true = np.array([1, 1])  # One of infinitely many solutions

    print(f"\nIll-conditioned (κ ≈ {np.linalg.cond(A_bad):.2e}):")
    print(f"  Expected solution region: near [1, 1]")
    print(f"  Computed: {x_bad}")
    print(f"  Distance from expected: {np.linalg.norm(x_bad - x_true):.2e}")

    # Small perturbation in b
    b_perturbed = b_bad + 1e-12 * np.random.randn(2)
    x_perturbed = np.linalg.solve(A_bad, b_perturbed)

    print(f"  Perturbation in b: {np.linalg.norm(b_perturbed - b_bad):.2e}")
    print(f"  Change in x: {np.linalg.norm(x_perturbed - x_bad):.2e}")
    print(f"  Amplification: {np.linalg.norm(x_perturbed - x_bad) / np.linalg.norm(b_perturbed - b_bad):.2e}")

test_conditioning_effect()
```

---

## 3. Sources of Instability

### 1. Subtractive Cancellation

**Problem**: Subtracting nearly equal numbers loses precision

```python
# Bad: Quadratic formula (b² ≈ 4ac)
def quadratic_bad(a, b, c):
    """Numerically unstable for b² >> 4ac"""
    discriminant = np.sqrt(b**2 - 4*a*c)
    x1 = (-b + discriminant) / (2*a)  # Cancellation!
    x2 = (-b - discriminant) / (2*a)
    return x1, x2

# Good: Use Vieta's formulas
def quadratic_good(a, b, c):
    """Numerically stable"""
    discriminant = np.sqrt(b**2 - 4*a*c)

    if b > 0:
        x1 = (-b - discriminant) / (2*a)
    else:
        x1 = (-b + discriminant) / (2*a)

    x2 = c / (a * x1)  # Vieta: x₁x₂ = c/a

    return x1, x2

# Test with b² >> 4ac
a, b, c = 1, 1e6, 1

x1_bad, x2_bad = quadratic_bad(a, b, c)
x1_good, x2_good = quadratic_good(a, b, c)

print(f"Bad method:  x₁ = {x1_bad}, x₂ = {x2_bad}")
print(f"Good method: x₁ = {x1_good}, x₂ = {x2_good}")

# True solutions
x_true = np.roots([a, b, c])
print(f"True (NumPy): {x_true}")
```

### 2. Massive Intermediate Results

**Problem**: Overflow/underflow in intermediate steps

```python
# Bad: Direct computation of variance
def variance_bad(x):
    """Numerically unstable (two-pass)"""
    n = len(x)
    mean = np.sum(x) / n
    var = np.sum((x - mean)**2) / n  # Could overflow
    return var

# Good: Welford's online algorithm
def variance_good(x):
    """Numerically stable (one-pass)"""
    n = len(x)
    mean = 0
    M2 = 0

    for i, xi in enumerate(x, 1):
        delta = xi - mean
        mean += delta / i
        M2 += delta * (xi - mean)

    return M2 / n

# Test
x = np.array([1e9, 1e9 + 1, 1e9 + 2])

var_bad = variance_bad(x)
var_good = variance_good(x)
var_true = np.var(x)

print(f"Bad:  {var_bad}")
print(f"Good: {var_good}")
print(f"True: {var_true}")
```

### 3. Division by Small Numbers

```python
# Bad: Normal equations Ax = b via (AᵀA)⁻¹Aᵀb
def solve_normal_equations(A, b):
    """Squares condition number!"""
    ATA = A.T @ A  # κ(AᵀA) = κ(A)²
    ATb = A.T @ b
    x = np.linalg.solve(ATA, ATb)
    return x

# Good: QR decomposition
def solve_qr(A, b):
    """Preserves conditioning"""
    Q, R = np.linalg.qr(A)
    x = np.linalg.solve(R, Q.T @ b)
    return x

# Test on ill-conditioned problem
A = np.array([[1, 1], [1, 1 + 1e-7], [1, 1 + 2e-7]])
b = np.array([2, 2, 2])

print(f"κ(A) = {np.linalg.cond(A):.2e}")
print(f"κ(AᵀA) = {np.linalg.cond(A.T @ A):.2e}")

x_normal = solve_normal_equations(A, b)
x_qr = solve_qr(A, b)
x_svd = np.linalg.lstsq(A, b, rcond=None)[0]

print(f"\nNormal equations: {x_normal}")
print(f"QR decomposition: {x_qr}")
print(f"SVD (most stable): {x_svd}")
```

---

## 4. Numerically Stable Algorithms

### Matrix Inversion: Don't Do It!

**❌ Never compute A⁻¹ explicitly**

```python
# BAD
A_inv = np.linalg.inv(A)
x = A_inv @ b

# GOOD
x = np.linalg.solve(A, b)
```

**Why?**
- Inversion is 3× slower
- Less accurate (more roundoff error)
- Less stable (amplifies condition number)

### Least Squares: QR or SVD, Not Normal Equations

**Rank by stability**:
1. **SVD** (most stable, slowest): `np.linalg.lstsq()`
2. **QR decomposition** (stable, fast)
3. **Normal equations** (unstable, fast): AᵀAx = Aᵀb

```python
def compare_least_squares_methods(A, b):
    """
    Compare different least squares methods
    """
    # True solution (SVD, most stable)
    x_svd = np.linalg.lstsq(A, b, rcond=None)[0]

    # QR decomposition
    Q, R = np.linalg.qr(A)
    x_qr = np.linalg.solve(R, Q.T @ b)

    # Normal equations (unstable)
    x_normal = np.linalg.solve(A.T @ A, A.T @ b)

    print(f"Condition number κ(A) = {np.linalg.cond(A):.2e}")
    print(f"Condition number κ(AᵀA) = {np.linalg.cond(A.T @ A):.2e}\n")

    print(f"SVD solution:    {x_svd}")
    print(f"QR solution:     {x_qr}")
    print(f"Normal eqs:      {x_normal}")

    # Residuals
    print(f"\nResiduals:")
    print(f"  SVD:    {np.linalg.norm(A @ x_svd - b):.2e}")
    print(f"  QR:     {np.linalg.norm(A @ x_qr - b):.2e}")
    print(f"  Normal: {np.linalg.norm(A @ x_normal - b):.2e}")

# Test
np.random.seed(42)
A = np.random.randn(10, 5)
A[:, 4] = A[:, 3] + 1e-10 * np.random.randn(10)  # Nearly dependent
b = np.random.randn(10)

compare_least_squares_methods(A, b)
```

### Eigenvalues: Use Specialized Algorithms

```python
# For symmetric matrices
A_symmetric = A + A.T

# BAD: Generic eigendecomposition
eigenvalues_bad = np.linalg.eigvals(A_symmetric)

# GOOD: Exploit symmetry
eigenvalues_good = np.linalg.eigvalsh(A_symmetric)

print(f"Generic: {eigenvalues_bad}")
print(f"Symmetric: {eigenvalues_good}")
```

---

## 5. ML Applications

### Gradient Checking

**Numerical gradient** to verify backprop:

```python
def numerical_gradient(f, x, eps=1e-5):
    """
    Compute gradient numerically using finite differences
    """
    grad = np.zeros_like(x)

    for i in range(len(x)):
        x_plus = x.copy()
        x_minus = x.copy()

        x_plus[i] += eps
        x_minus[i] -= eps

        grad[i] = (f(x_plus) - f(x_minus)) / (2 * eps)

    return grad

# Example: Check gradient of simple function
def f(x):
    return np.sum(x**2)

def f_grad(x):
    return 2 * x

x = np.array([1.0, 2.0, 3.0])

grad_analytical = f_grad(x)
grad_numerical = numerical_gradient(f, x)

print(f"Analytical gradient: {grad_analytical}")
print(f"Numerical gradient:  {grad_numerical}")
print(f"Difference: {np.linalg.norm(grad_analytical - grad_numerical):.2e}")
```

**Choose ε carefully**:
- Too large: Truncation error
- Too small: Roundoff error
- Sweet spot: ε ≈ √ε_machine ≈ 1e-8 for double precision

### Covariance Matrix Computation

**Numerically stable** computation:

```python
def covariance_stable(X):
    """
    Numerically stable covariance computation

    X: (n_samples, n_features)
    """
    n, p = X.shape

    # Method 1: Via SVD (most stable)
    X_centered = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)

    # Cov = (1/(n-1)) × XᵀX = (1/(n-1)) × VΣ²Vᵀ
    Sigma_sq = np.diag(s**2 / (n - 1))
    cov_svd = Vt.T @ Sigma_sq @ Vt

    # Method 2: Centered data (stable)
    cov_centered = (X_centered.T @ X_centered) / (n - 1)

    # Method 3: Naive (unstable if mean is large)
    # cov = (XᵀX)/n - mean × meanᵀ  ← DON'T USE

    return cov_svd

# Test
np.random.seed(42)
X = np.random.randn(100, 5) + 1e6  # Large mean

cov_stable = covariance_stable(X)
cov_numpy = np.cov(X.T)

print(f"Stable method:\n{cov_stable[:2, :2]}")
print(f"\nNumPy (stable):\n{cov_numpy[:2, :2]}")
print(f"\nDifference: {np.linalg.norm(cov_stable - cov_numpy):.2e}")
```

### Avoiding Matrix Inversion in Regularization

**Ridge regression**: (XᵀX + λI)⁻¹Xᵀy

```python
# BAD: Invert explicitly
def ridge_bad(X, y, lam):
    XTX_reg = X.T @ X + lam * np.eye(X.shape[1])
    beta = np.linalg.inv(XTX_reg) @ X.T @ y  # Don't invert!
    return beta

# GOOD: Use solve
def ridge_good(X, y, lam):
    XTX_reg = X.T @ X + lam * np.eye(X.shape[1])
    beta = np.linalg.solve(XTX_reg, X.T @ y)
    return beta

# BEST: Use Cholesky (exploit symmetry)
def ridge_best(X, y, lam):
    XTX_reg = X.T @ X + lam * np.eye(X.shape[1])
    L = np.linalg.cholesky(XTX_reg)

    # Solve LL^T β = X^T y via forward/back substitution
    z = np.linalg.solve(L, X.T @ y)
    beta = np.linalg.solve(L.T, z)

    return beta

# Test
np.random.seed(42)
X = np.random.randn(100, 10)
y = np.random.randn(100)
lam = 1.0

beta_bad = ridge_bad(X, y, lam)
beta_good = ridge_good(X, y, lam)
beta_best = ridge_best(X, y, lam)

print(f"Bad:  {beta_bad[:3]}")
print(f"Good: {beta_good[:3]}")
print(f"Best: {beta_best[:3]}")
print(f"\nAll equal? {np.allclose(beta_bad, beta_good) and np.allclose(beta_good, beta_best)}")
```

### Log-Sum-Exp Trick

**Problem**: Computing softmax causes overflow/underflow

```python
# BAD: Direct computation
def softmax_bad(x):
    """Numerically unstable"""
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)

# GOOD: Log-sum-exp trick
def softmax_good(x):
    """Numerically stable"""
    max_x = np.max(x)
    exp_x = np.exp(x - max_x)  # Shift by max
    return exp_x / np.sum(exp_x)

# Test with large values
x = np.array([1000, 1001, 1002])

print("Unstable method:")
try:
    result_bad = softmax_bad(x)
    print(f"  Result: {result_bad}")
except:
    print("  Overflow!")

print("\nStable method:")
result_good = softmax_good(x)
print(f"  Result: {result_good}")
print(f"  Sum: {np.sum(result_good)}")
```

---

## 6. Detecting Numerical Problems

### Warning Signs

**1. Large condition number**
```python
if np.linalg.cond(A) > 1/np.finfo(float).eps:
    print("⚠️  Matrix is ill-conditioned!")
```

**2. Residual checks**
```python
x = np.linalg.solve(A, b)
residual = np.linalg.norm(A @ x - b)

if residual > 1e-10:
    print(f"⚠️  Large residual: {residual:.2e}")
```

**3. Inconsistent results**
```python
# Solve same system with different methods
x1 = np.linalg.solve(A, b)
x2 = np.linalg.lstsq(A, b, rcond=None)[0]

if not np.allclose(x1, x2):
    print("⚠️  Different methods give different results!")
```

**4. Unrealistic magnitudes**
```python
if np.max(np.abs(x)) > 1e10:
    print("⚠️  Solution has very large values!")
```

### Monitoring Training

```python
def check_training_stability(loss_history, gradients):
    """
    Check for numerical issues during training
    """
    # Loss exploding
    if np.any(np.isnan(loss_history)) or np.any(np.isinf(loss_history)):
        print("❌ NaN or Inf in loss!")
        return False

    # Gradient explosion
    grad_norm = np.linalg.norm(gradients)
    if grad_norm > 1e6:
        print(f"⚠️  Gradient explosion: ||∇|| = {grad_norm:.2e}")
        return False

    # Gradient vanishing
    if grad_norm < 1e-10:
        print(f"⚠️  Gradient vanishing: ||∇|| = {grad_norm:.2e}")
        return False

    return True
```

---

## 7. Practice Problems

### Problem 1: Identify Instability

Which computation is numerically unstable and why?

```python
# Version A
x = 1.0
y = 1.0 + 1e-8
result_A = (y - x) / 1e-8

# Version B
x = 1.0
y = 1.0 + 1e-16
result_B = (y - x) / 1e-16
```

<details>
<summary>Solution</summary>

```python
# Version A: Relatively stable
x = 1.0
y = 1.0 + 1e-8
result_A = (y - x) / 1e-8
print(f"A: {result_A}")  # ≈ 1.0 ✓

# Version B: UNSTABLE - subtractive cancellation
x = 1.0
y = 1.0 + 1e-16  # Below machine epsilon!
result_B = (y - x) / 1e-16
print(f"B: {result_B}")  # 0.0 ❌ (should be 1.0)

# Reason: y - x loses precision due to cancellation
# When difference is near machine epsilon, result is unreliable
```
</details>

### Problem 2: Choose Stable Method

Compute x = (AᵀA + λI)⁻¹v. Which method is best?

<details>
<summary>Solution</summary>

```python
A = np.random.randn(100, 10)
v = np.random.randn(10)
lam = 1.0

# Method 1: Invert AᵀA + λI (BAD)
M = A.T @ A + lam * np.eye(10)
x1 = np.linalg.inv(M) @ v

# Method 2: Solve directly (GOOD)
M = A.T @ A + lam * np.eye(10)
x2 = np.linalg.solve(M, v)

# Method 3: Cholesky (BEST - exploits symmetry)
M = A.T @ A + lam * np.eye(10)
L = np.linalg.cholesky(M)
z = np.linalg.solve(L, v)
x3 = np.linalg.solve(L.T, z)

print(f"Method 1 (inv):      {x1[:3]}")
print(f"Method 2 (solve):    {x2[:3]}")
print(f"Method 3 (Cholesky): {x3[:3]}")

# Answer: Method 3 (Cholesky) is best
# - Faster than general solve (2× speedup)
# - More stable than inversion
# - Exploits positive definite structure
```
</details>

---

## 8. Key Takeaways

### Conceptual
- ✅ Floating-point has limited precision (~16 digits)
- ✅ Condition number measures sensitivity to errors
- ✅ Ill-conditioned problems amplify roundoff errors
- ✅ Some mathematically equivalent formulas differ numerically

### Practical
- ✅ **NEVER** compute matrix inverse explicitly
- ✅ Use QR/SVD for least squares, not normal equations
- ✅ Exploit structure (symmetric → `eigh`, Cholesky)
- ✅ Check condition numbers before solving
- ✅ Use log-sum-exp trick for softmax

### ML-Specific
- ✅ Numerical gradient checking validates backprop
- ✅ Monitor gradient norms during training
- ✅ Covariance via SVD, not naive formula
- ✅ Regularization stabilizes ill-conditioned problems
- ✅ Batch normalization improves conditioning

---

## 9. Additional Resources

- [Interactive Playground](/playground) - Test numerical stability
- [Quick Reference](/quick-reference) - Stable algorithm cheat sheet

---

## Quick Reference

```python
# ✓ DO THIS
x = np.linalg.solve(A, b)                # Not inv(A) @ b
x = np.linalg.lstsq(A, b, rcond=None)[0] # For overdetermined
Q, R = np.linalg.qr(A)                   # For least squares
eigenvalues = np.linalg.eigvalsh(A)      # For symmetric A
L = np.linalg.cholesky(A)                # For pos. definite

# ❌ DON'T DO THIS
A_inv = np.linalg.inv(A)                 # Avoid inversion
x = solve(A.T @ A, A.T @ b)              # Normal equations
exp(x) / sum(exp(x))                     # Softmax overflow

# Numerical checks
cond = np.linalg.cond(A)                 # Check conditioning
residual = norm(A @ x - b)               # Verify solution
assert not (np.isnan(x).any() or np.isinf(x).any())
```

---

**Congratulations!** You've completed Module 1: Linear Algebra. You now have a solid foundation in the mathematical structures that underpin all of machine learning and deep learning.

**Next**: [Module 2: Calculus for Optimization](/module/2.1) - Learn the mathematics of gradient descent, backpropagation, and optimization landscapes.
