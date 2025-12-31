"""
EXERCISE 1: Vectors and Vector Spaces
Module 1.1 - Test Your Understanding

Complete the following exercises. Solutions are in solutions/sol1_vectors_and_spaces.py
but try solving them yourself first!

Difficulty: ⭐ = Easy, ⭐⭐ = Medium, ⭐⭐⭐ = Hard
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

np.set_printoptions(precision=6, suppress=True)
np.random.seed(42)

print("="*70)
print("EXERCISE 1: VECTORS AND VECTOR SPACES")
print("="*70)

#==============================================================================
# EXERCISE 1.1: Vector Space Axioms (⭐)
#==============================================================================

print("\n" + "="*70)
print("EXERCISE 1.1: Verify Vector Space Axioms")
print("="*70)
print("""
Consider the set V = {(x, y) : x, y ∈ ℝ, y ≥ 0} (upper half-plane including x-axis)
with standard vector addition and scalar multiplication.

Question: Is V a vector space? If not, which axiom(s) fail?

TODO: Write code to test this numerically and explain your reasoning.
""")

# YOUR CODE HERE:
def test_upper_half_plane():
    """
    Test if the upper half-plane is a vector space
    """
    # HINT: Check if it's closed under addition and scalar multiplication
    # HINT: Test with specific examples
    pass

# Uncomment to test:
# test_upper_half_plane()

#==============================================================================
# EXERCISE 1.2: Subspace Testing (⭐⭐)
#==============================================================================

print("\n" + "="*70)
print("EXERCISE 1.2: Subspace Testing")
print("="*70)
print("""
For each of the following subsets of ℝ³, determine if it's a subspace.
If yes, prove it. If no, show which property fails.

a) S₁ = {(x, y, z) : x + y + z = 0}
b) S₂ = {(x, y, z) : x + y + z = 1}
c) S₃ = {(x, y, z) : xy = 0}
d) S₄ = {(x, 2x, 3x) : x ∈ ℝ}

TODO: Implement tests for each subset
""")

# YOUR CODE HERE:
def test_subspace_1():
    """Test S₁ = {(x, y, z) : x + y + z = 0}"""
    # HINT: This is the plane through origin perpendicular to [1,1,1]
    pass

def test_subspace_2():
    """Test S₂ = {(x, y, z) : x + y + z = 1}"""
    # HINT: Does it contain the zero vector?
    pass

def test_subspace_3():
    """Test S₃ = {(x, y, z) : xy = 0}"""
    # HINT: This is the union of three coordinate planes
    pass

def test_subspace_4():
    """Test S₄ = {(x, 2x, 3x) : x ∈ ℝ}"""
    # HINT: This is a line through the origin
    pass

#==============================================================================
# EXERCISE 1.3: Linear Independence (⭐⭐)
#==============================================================================

print("\n" + "="*70)
print("EXERCISE 1.3: Determine Linear Independence")
print("="*70)
print("""
Given vectors:
v₁ = [1, 2, 3]
v₂ = [4, 5, 6]
v₃ = [7, 8, 9]

a) Are these vectors linearly independent?
b) If dependent, express one as a linear combination of the others
c) What is the dimension of span(v₁, v₂, v₃)?

TODO: Solve this both algebraically and using numpy
""")

# YOUR CODE HERE:
def analyze_independence():
    """
    Determine independence and find dependencies
    """
    v1 = np.array([1, 2, 3])
    v2 = np.array([4, 5, 6])
    v3 = np.array([7, 8, 9])

    # TODO:
    # 1. Form matrix A = [v1 | v2 | v3]
    # 2. Compute rank
    # 3. If dependent, find the dependency relationship
    # HINT: Try to find α, β, γ such that αv₁ + βv₂ + γv₃ = 0

    pass

# Uncomment to test:
# analyze_independence()

#==============================================================================
# EXERCISE 1.4: Span and Basis (⭐⭐)
#==============================================================================

print("\n" + "="*70)
print("EXERCISE 1.4: Span and Basis")
print("="*70)
print("""
Given vectors in ℝ⁴:
v₁ = [1, 0, 1, 0]
v₂ = [0, 1, 0, 1]
v₃ = [1, 1, 1, 1]

a) Find a basis for span(v₁, v₂, v₃)
b) What is dim(span(v₁, v₂, v₃))?
c) Is [1, 2, 1, 2] in span(v₁, v₂, v₃)? If yes, express it as a linear combination
d) Find a vector in ℝ⁴ that is NOT in span(v₁, v₂, v₃)

TODO: Implement functions to answer these questions
""")

# YOUR CODE HERE:
def find_basis():
    """Find basis for the span"""
    v1 = np.array([1, 0, 1, 0])
    v2 = np.array([0, 1, 0, 1])
    v3 = np.array([1, 1, 1, 1])

    # TODO: Use rank to find dimension
    # TODO: Identify which vectors form a basis

    pass

def test_membership():
    """Test if [1, 2, 1, 2] is in the span"""
    # TODO: Solve the system [v1 | v2 | v3] * x = [1, 2, 1, 2]
    pass

def find_orthogonal_vector():
    """Find a vector NOT in the span"""
    # HINT: Use the null space of A^T where A = [v1 | v2 | v3]
    pass

#==============================================================================
# EXERCISE 1.5: Geometric Interpretation (⭐⭐⭐)
#==============================================================================

print("\n" + "="*70)
print("EXERCISE 1.5: Geometric Understanding")
print("="*70)
print("""
In ℝ³, consider:
- L₁: Line through origin with direction [1, 1, 0]
- L₂: Line through origin with direction [1, -1, 0]
- P: Plane through origin with normal [0, 0, 1]

a) Express L₁, L₂, and P as spans of vectors
b) Show that L₁ and L₂ are subspaces of P
c) Is L₁ + L₂ = P? (where L₁ + L₂ = {u + v : u ∈ L₁, v ∈ L₂})
d) Find L₁ ∩ L₂ (intersection)
e) Visualize all these in 3D

TODO: Implement and visualize
""")

# YOUR CODE HERE:
def geometric_analysis():
    """Analyze geometric relationships between subspaces"""
    # TODO: Define L1, L2, P as spans
    # TODO: Verify L1, L2 ⊆ P
    # TODO: Show L1 + L2 = P by showing dimensions
    # TODO: Find intersection (only origin for non-parallel lines)
    pass

def visualize_subspaces():
    """3D visualization of lines and plane"""
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # TODO: Plot L1 (line)
    # TODO: Plot L2 (line)
    # TODO: Plot P (plane)
    # TODO: Show that L1 and L2 lie in P

    pass

#==============================================================================
# EXERCISE 1.6: ML Application (⭐⭐⭐)
#==============================================================================

print("\n" + "="*70)
print("EXERCISE 1.6: Linear Dependence in Features")
print("="*70)
print("""
You're training a linear regression model with the following features:
- f₁: Area of house (sq ft)
- f₂: Number of bedrooms
- f₃: Number of bathrooms
- f₄: Total number of rooms (bedrooms + bathrooms)

Question: Will you encounter numerical issues? Why?

TODO:
a) Explain why having f₄ causes problems
b) Simulate a dataset with these features
c) Try to fit a linear regression and show the issue
d) Remove the dependent feature and show improvement
""")

# YOUR CODE HERE:
def demonstrate_feature_dependence():
    """Show problems with dependent features in ML"""
    from sklearn.linear_model import LinearRegression

    # Generate synthetic house data
    n_samples = 100
    np.random.seed(42)

    # Independent features
    f1_area = np.random.uniform(500, 3000, n_samples)
    f2_bedrooms = np.random.randint(1, 6, n_samples)
    f3_bathrooms = np.random.randint(1, 4, n_samples)

    # Dependent feature!
    f4_total_rooms = f2_bedrooms + f3_bathrooms

    # TODO: Create feature matrix with all 4 features
    # TODO: Check rank
    # TODO: Show condition number is large
    # TODO: Try fitting regression and show instability
    # TODO: Remove f4 and show improvement

    pass

# Uncomment to test:
# demonstrate_feature_dependence()

#==============================================================================
# CHALLENGE PROBLEM: Gram-Schmidt Orthogonalization (⭐⭐⭐)
#==============================================================================

print("\n" + "="*70)
print("CHALLENGE: Implement Gram-Schmidt")
print("="*70)
print("""
Given linearly independent vectors v₁, v₂, ..., vₙ, the Gram-Schmidt process
produces orthonormal vectors u₁, u₂, ..., uₙ that span the same space.

Algorithm:
    u₁ = v₁ / ||v₁||

    For k = 2, 3, ..., n:
        w_k = v_k - Σⱼ₌₁ᵏ⁻¹ ⟨v_k, u_j⟩ u_j  (remove components parallel to previous u's)
        u_k = w_k / ||w_k||                 (normalize)

TODO: Implement this from scratch (no scipy.linalg.orth!)
TODO: Verify that output vectors are orthonormal
TODO: Verify they span the same space as input vectors
""")

def gram_schmidt(vectors):
    """
    Perform Gram-Schmidt orthogonalization

    Args:
        vectors: list of numpy arrays or matrix with vectors as columns

    Returns:
        orthonormal_vectors: matrix with orthonormal vectors as columns
    """
    # YOUR CODE HERE
    pass

# Test cases:
def test_gram_schmidt():
    # Test 1: Standard basis (should return identity)
    I = np.eye(3)
    result = gram_schmidt(I)
    print("Test 1 - Identity matrix:")
    print(result)
    print(f"Orthonormal? {np.allclose(result.T @ result, np.eye(3))}")

    # Test 2: Random vectors
    V = np.array([[1, 1, 0],
                  [0, 1, 1],
                  [1, 0, 1]]).T

    result = gram_schmidt(V)
    print("\nTest 2 - Random vectors:")
    print("Original:")
    print(V)
    print("\nOrthonormal:")
    print(result)
    print(f"\nOrthonormal? {np.allclose(result.T @ result, np.eye(3))}")

    # Verify same span
    print(f"Same span? rank(V) = {np.linalg.matrix_rank(V)}, rank(result) = {np.linalg.matrix_rank(result)}")

# Uncomment to test:
# test_gram_schmidt()

print("\n" + "="*70)
print("END OF EXERCISES")
print("="*70)
print("\nOnce you've attempted these, check solutions/sol1_vectors_and_spaces.py")
print("Remember: Struggling with the problems is how you learn!")
print("="*70 + "\n")
