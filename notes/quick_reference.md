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

## Module 2: Calculus for Optimization

### Core Derivatives

**Derivative**: Rate of change of f(x) with respect to x

$$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

**Gradient**: Vector of partial derivatives

$$\nabla f = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \frac{\partial f}{\partial x_2} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix}$$

**Directional Derivative**: Rate of change in direction v

$$D_v f(x) = \nabla f(x) \cdot v$$

**Hessian**: Matrix of second partial derivatives

$$H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$$

### Essential Rules

| Rule | Formula |
|------|---------|
| Power rule | $\frac{d}{dx}x^n = nx^{n-1}$ |
| Product rule | $(fg)' = f'g + fg'$ |
| Chain rule | $\frac{d}{dx}f(g(x)) = f'(g(x)) \cdot g'(x)$ |
| Sum rule | $(f+g)' = f' + g'$ |

**Multivariate Chain Rule**:

$$\frac{\partial f}{\partial x_i} = \sum_j \frac{\partial f}{\partial u_j} \frac{\partial u_j}{\partial x_i}$$

### Optimization Fundamentals

**Critical Points**: Where $\nabla f = 0$ or undefined

**Second Derivative Test** (1D):
- $f''(x^*) > 0$ → local minimum
- $f''(x^*) < 0$ → local maximum
- $f''(x^*) = 0$ → inconclusive

**Second Derivative Test** (multivariate):
- Hessian positive definite → local minimum
- Hessian negative definite → local maximum
- Hessian indefinite → saddle point

**Convexity**: f is convex if $f(\lambda x + (1-\lambda)y) \leq \lambda f(x) + (1-\lambda)f(y)$
- Equivalent: Hessian is positive semidefinite everywhere

### Gradient Descent Algorithm

**Update Rule**:

$$x_{t+1} = x_t - \alpha \nabla f(x_t)$$

where $\alpha$ is the learning rate

**Variants**:

| Method | Update Rule |
|--------|-------------|
| Vanilla GD | $x_{t+1} = x_t - \alpha \nabla f(x_t)$ |
| Momentum | $v_{t+1} = \beta v_t + \nabla f(x_t)$<br>$x_{t+1} = x_t - \alpha v_{t+1}$ |
| Adam | Combines momentum + adaptive learning rates |

### ML Connections

| Concept | ML Application |
|---------|----------------|
| Gradient | Direction of steepest ascent in loss landscape |
| Chain rule | Backpropagation algorithm |
| Hessian | Second-order optimization, Newton's method |
| Convexity | Guarantees global optimum (e.g., linear regression) |
| Partial derivatives | How each parameter affects loss |

### Common Derivatives for ML

**Activation Functions**:

| Function | f(x) | f'(x) |
|----------|------|-------|
| Sigmoid | $\frac{1}{1+e^{-x}}$ | $\sigma(x)(1-\sigma(x))$ |
| Tanh | $\frac{e^x - e^{-x}}{e^x + e^{-x}}$ | $1 - \tanh^2(x)$ |
| ReLU | $\max(0, x)$ | $\mathbb{1}_{x>0}$ |
| Softmax | $\frac{e^{x_i}}{\sum_j e^{x_j}}$ | $s_i(\delta_{ij} - s_j)$ |

**Loss Functions**:

| Loss | Formula | Gradient |
|------|---------|----------|
| MSE | $\frac{1}{n}\sum(y_i - \hat{y}_i)^2$ | $\frac{2}{n}(y - \hat{y})$ |
| Cross-entropy | $-\sum y_i \log(\hat{y}_i)$ | $-\frac{y}{\hat{y}}$ |
| Hinge | $\max(0, 1-y\hat{y})$ | $-y$ if $y\hat{y} < 1$, else 0 |

### Code Snippets

```python
import numpy as np

# Numerical gradient (for testing)
def numerical_gradient(f, x, eps=1e-5):
    grad = np.zeros_like(x)
    for i in range(len(x)):
        x_plus = x.copy()
        x_plus[i] += eps
        x_minus = x.copy()
        x_minus[i] -= eps
        grad[i] = (f(x_plus) - f(x_minus)) / (2 * eps)
    return grad

# Gradient descent
def gradient_descent(f, grad_f, x0, lr=0.01, max_iter=1000, tol=1e-6):
    x = x0
    for i in range(max_iter):
        grad = grad_f(x)
        x_new = x - lr * grad
        if np.linalg.norm(x_new - x) < tol:
            break
        x = x_new
    return x

# Check convexity via Hessian
def is_convex(hessian_func, x_samples):
    for x in x_samples:
        H = hessian_func(x)
        eigvals = np.linalg.eigvals(H)
        if np.any(eigvals < -1e-10):  # negative eigenvalue
            return False
    return True
```

---

## Module 3: Probability Theory

### Probability Axioms

For probability measure P on sample space Ω:

1. **Non-negativity**: $P(A) \geq 0$ for all events A
2. **Normalization**: $P(\Omega) = 1$
3. **Additivity**: If A ∩ B = ∅, then $P(A \cup B) = P(A) + P(B)$

### Fundamental Concepts

**Conditional Probability**:

$$P(A|B) = \frac{P(A \cap B)}{P(B)}$$

**Bayes' Theorem**:

$$P(A|B) = \frac{P(B|A)P(A)}{P(B)}$$

**Law of Total Probability**:

$$P(B) = \sum_i P(B|A_i)P(A_i)$$

**Independence**: A ⊥ B if $P(A \cap B) = P(A)P(B)$

### Random Variables

**Expectation**:

$$E[X] = \sum_x x \cdot P(X=x) \text{ (discrete)}$$

$$E[X] = \int x \cdot f_X(x) \, dx \text{ (continuous)}$$

**Variance**:

$$\text{Var}(X) = E[(X - E[X])^2] = E[X^2] - (E[X])^2$$

**Linearity of Expectation**:

$$E[aX + bY] = aE[X] + bE[Y]$$

(holds even if X and Y are dependent!)

**Properties**:
- If X ⊥ Y: $E[XY] = E[X]E[Y]$
- If X ⊥ Y: $\text{Var}(X+Y) = \text{Var}(X) + \text{Var}(Y)$

### Common Distributions

**Discrete**:

| Distribution | PMF P(X=k) | Mean | Variance |
|--------------|------------|------|----------|
| Bernoulli(p) | $p^k(1-p)^{1-k}$ | p | p(1-p) |
| Binomial(n,p) | $\binom{n}{k}p^k(1-p)^{n-k}$ | np | np(1-p) |
| Poisson(λ) | $\frac{\lambda^k e^{-\lambda}}{k!}$ | λ | λ |
| Categorical(p) | $p_k$ | - | - |

**Continuous**:

| Distribution | PDF f(x) | Mean | Variance |
|--------------|----------|------|----------|
| Uniform(a,b) | $\frac{1}{b-a}$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ |
| Normal(μ,σ²) | $\frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x-\mu)^2}{2\sigma^2}}$ | μ | σ² |
| Exponential(λ) | $\lambda e^{-\lambda x}$ | $\frac{1}{\lambda}$ | $\frac{1}{\lambda^2}$ |
| Beta(α,β) | $\frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)}$ | $\frac{\alpha}{\alpha+\beta}$ | $\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$ |

### Multivariate Distributions

**Joint PDF**: $f_{X,Y}(x,y)$

**Marginal**: $f_X(x) = \int f_{X,Y}(x,y) \, dy$

**Conditional**: $f_{X|Y}(x|y) = \frac{f_{X,Y}(x,y)}{f_Y(y)}$

**Covariance**:

$$\text{Cov}(X,Y) = E[(X-E[X])(Y-E[Y])] = E[XY] - E[X]E[Y]$$

**Correlation**:

$$\rho(X,Y) = \frac{\text{Cov}(X,Y)}{\sqrt{\text{Var}(X)\text{Var}(Y)}}$$

**Multivariate Normal**: $X \sim \mathcal{N}(\mu, \Sigma)$

$$f(x) = \frac{1}{\sqrt{(2\pi)^d|\Sigma|}} \exp\left(-\frac{1}{2}(x-\mu)^T\Sigma^{-1}(x-\mu)\right)$$

### Central Limit Theorem

If $X_1, X_2, \ldots, X_n$ are i.i.d. with mean μ and variance σ², then:

$$\frac{\bar{X} - \mu}{\sigma/\sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1)$$

**Practical Impact**: Sum of many independent random variables ≈ Normal

### ML Connections

| Concept | ML Application |
|---------|----------------|
| Bayes' theorem | Bayesian inference, naive Bayes classifier |
| Expectation | Loss function = expected loss |
| Variance | Uncertainty quantification |
| Normal distribution | Prior/posterior in Gaussian processes, noise model |
| Bernoulli | Binary classification labels |
| Categorical | Multi-class classification |
| Covariance | Feature correlation, PCA |
| Independence | Naive Bayes assumption |

### Code Snippets

```python
import numpy as np
from scipy import stats

# Bayes' theorem example
def bayes_theorem(prior, likelihood, evidence):
    """
    P(hypothesis|data) = P(data|hypothesis) * P(hypothesis) / P(data)
    """
    posterior = (likelihood * prior) / evidence
    return posterior

# Sample from common distributions
normal_samples = np.random.normal(loc=0, scale=1, size=1000)
uniform_samples = np.random.uniform(low=0, high=1, size=1000)
bernoulli_samples = np.random.binomial(n=1, p=0.5, size=1000)

# Compute statistics
mean = np.mean(normal_samples)
variance = np.var(normal_samples)
std = np.std(normal_samples)

# Covariance and correlation
X = np.random.randn(1000, 2)
cov_matrix = np.cov(X.T)
corr_matrix = np.corrcoef(X.T)

# Central Limit Theorem demonstration
n_samples = 1000
sample_size = 30
sample_means = [np.mean(np.random.uniform(0, 1, sample_size))
                for _ in range(n_samples)]
# sample_means will be approximately normal!

# Multivariate normal
mu = np.array([0, 0])
Sigma = np.array([[1, 0.5], [0.5, 1]])
mvn_samples = np.random.multivariate_normal(mu, Sigma, size=1000)
```

---

## Module 4: Statistics & Estimation

### Descriptive Statistics

**Measures of Central Tendency**:
- **Mean**: $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$
- **Median**: Middle value when sorted
- **Mode**: Most frequent value

**Measures of Spread**:
- **Sample Variance**: $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$
- **Standard Deviation**: $s = \sqrt{s^2}$
- **Interquartile Range (IQR)**: Q3 - Q1

**Note**: Sample variance uses n-1 (Bessel's correction) for unbiased estimate

### Point Estimation

**Estimator**: Function of data that estimates parameter θ

$$\hat{\theta} = g(X_1, \ldots, X_n)$$

**Bias**: $\text{Bias}(\hat{\theta}) = E[\hat{\theta}] - \theta$

**Mean Squared Error**:

$$\text{MSE}(\hat{\theta}) = E[(\hat{\theta} - \theta)^2] = \text{Var}(\hat{\theta}) + \text{Bias}^2(\hat{\theta})$$

**Consistency**: $\hat{\theta}_n \xrightarrow{P} \theta$ as $n \to \infty$

### Maximum Likelihood Estimation (MLE)

**Likelihood Function**: $L(\theta) = P(data | \theta) = \prod_{i=1}^n f(x_i | \theta)$

**Log-Likelihood**: $\ell(\theta) = \log L(\theta) = \sum_{i=1}^n \log f(x_i | \theta)$

**MLE**: $\hat{\theta}_{MLE} = \arg\max_\theta \ell(\theta)$

**Recipe**:
1. Write likelihood $L(\theta)$
2. Take log: $\ell(\theta) = \log L(\theta)$
3. Differentiate: $\frac{d\ell}{d\theta} = 0$
4. Solve for θ

**Common MLEs**:

| Distribution | Parameter | MLE |
|--------------|-----------|-----|
| Normal(μ,σ²) | μ | $\bar{x} = \frac{1}{n}\sum x_i$ |
| Normal(μ,σ²) | σ² | $\frac{1}{n}\sum(x_i - \bar{x})^2$ |
| Bernoulli(p) | p | $\frac{1}{n}\sum x_i$ |
| Exponential(λ) | λ | $\frac{1}{\bar{x}}$ |

### Bayesian Estimation

**Posterior Distribution**:

$$P(\theta | data) = \frac{P(data | \theta) \cdot P(\theta)}{P(data)}$$

**Components**:
- **Prior**: $P(\theta)$ — belief before seeing data
- **Likelihood**: $P(data | \theta)$ — how likely data is given θ
- **Posterior**: $P(\theta | data)$ — updated belief after seeing data

**Maximum A Posteriori (MAP)**:

$$\hat{\theta}_{MAP} = \arg\max_\theta P(\theta | data) = \arg\max_\theta [P(data | \theta) \cdot P(\theta)]$$

**Conjugate Priors**: Prior and posterior have same family

| Likelihood | Prior | Posterior |
|------------|-------|-----------|
| Bernoulli(p) | Beta(α,β) | Beta(α+k, β+n-k) |
| Normal(μ,σ²) | Normal(μ₀,σ₀²) | Normal(...) |
| Poisson(λ) | Gamma(α,β) | Gamma(α+Σxᵢ, β+n) |

### Hypothesis Testing

**Null Hypothesis (H₀)**: Default assumption (e.g., no effect)
**Alternative (H₁)**: What we want to prove

**p-value**: Probability of observing data this extreme if H₀ is true

**Decision Rule**: Reject H₀ if p-value < α (significance level)

**Errors**:
- **Type I Error**: Reject H₀ when true (false positive) — probability = α
- **Type II Error**: Fail to reject H₀ when false (false negative) — probability = β
- **Power**: 1 - β = probability of correctly rejecting H₀

### Confidence Intervals

**95% Confidence Interval for mean** (Normal, known σ):

$$\bar{x} \pm 1.96 \cdot \frac{\sigma}{\sqrt{n}}$$

**Interpretation**: If we repeat sampling, 95% of intervals will contain true μ

### Bias-Variance Tradeoff

**Expected Test Error**:

$$E[(y - \hat{f}(x))^2] = \text{Bias}^2(\hat{f}) + \text{Var}(\hat{f}) + \sigma^2$$

**Components**:
- **Bias²**: Error from model assumptions (underfitting)
- **Variance**: Error from sensitivity to training data (overfitting)
- **σ²**: Irreducible error (noise)

**Tradeoff**:
- Complex models: Low bias, high variance
- Simple models: High bias, low variance

### ML Connections

| Concept | ML Application |
|---------|----------------|
| MLE | Training neural networks (minimize negative log-likelihood) |
| MAP | Regularized learning (prior = regularization) |
| Bias-variance | Model selection, overfitting vs underfitting |
| Confidence intervals | Uncertainty quantification, confidence bands |
| Hypothesis testing | A/B testing, model comparison |
| Bayesian inference | Bayesian neural networks, Gaussian processes |

### Code Snippets

```python
import numpy as np
from scipy import stats

# Descriptive statistics
data = np.random.randn(100)
mean = np.mean(data)
median = np.median(data)
std = np.std(data, ddof=1)  # ddof=1 for sample std
variance = np.var(data, ddof=1)

# MLE for normal distribution
def normal_mle(data):
    mu_hat = np.mean(data)
    sigma2_hat = np.mean((data - mu_hat)**2)  # MLE (biased)
    return mu_hat, sigma2_hat

# Bayesian update (Beta-Bernoulli conjugate)
def beta_bernoulli_update(prior_alpha, prior_beta, successes, trials):
    posterior_alpha = prior_alpha + successes
    posterior_beta = prior_beta + (trials - successes)
    return posterior_alpha, posterior_beta

# Example: coin flip with Beta(2,2) prior
prior_a, prior_b = 2, 2
successes, trials = 7, 10
post_a, post_b = beta_bernoulli_update(prior_a, prior_b, successes, trials)
# Posterior is Beta(9, 5)

# Confidence interval for mean
def confidence_interval(data, confidence=0.95):
    n = len(data)
    mean = np.mean(data)
    se = stats.sem(data)  # standard error
    ci = se * stats.t.ppf((1 + confidence) / 2, n - 1)  # t-distribution
    return mean - ci, mean + ci

# Hypothesis test (t-test)
sample1 = np.random.randn(100)
sample2 = np.random.randn(100) + 0.5
t_stat, p_value = stats.ttest_ind(sample1, sample2)
print(f"p-value: {p_value}")
if p_value < 0.05:
    print("Reject null hypothesis")

# Bias-variance decomposition (simulation)
def bias_variance_decomposition(model_train, X_train, y_train, X_test, y_test, n_iter=100):
    predictions = []
    for _ in range(n_iter):
        # Resample training data
        indices = np.random.choice(len(X_train), len(X_train), replace=True)
        model = model_train(X_train[indices], y_train[indices])
        predictions.append(model.predict(X_test))

    predictions = np.array(predictions)
    bias_squared = np.mean((np.mean(predictions, axis=0) - y_test)**2)
    variance = np.mean(np.var(predictions, axis=0))

    return bias_squared, variance
```

---

## Coming Soon

- **Module 1.2**: Norms and Inner Products
- **Module 1.3**: Matrices as Linear Transformations
- **Module 1.4**: Eigendecomposition
- **Module 1.5**: SVD
