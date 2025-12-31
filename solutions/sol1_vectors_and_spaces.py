"""
SOLUTIONS: Exercise 1 - Vectors and Vector Spaces
Module 1.1

These are complete solutions with detailed explanations.
Make sure you attempted the exercises first!
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.linear_model import LinearRegression

np.set_printoptions(precision=6, suppress=True)
np.random.seed(42)

#==============================================================================
# SOLUTION 1.1: Vector Space Axioms
#==============================================================================

print("\n" + "="*70)
print("SOLUTION 1.1: Upper Half-Plane")
print("="*70)

def test_upper_half_plane():
    """
    Test if V = {(x, y) : y ≥ 0} is a vector space
    """
    print("\nTesting if V = {(x, y) : y ≥ 0} is a vector space\n")

    # Test 1: Does it contain zero vector?
    print("Test 1: Zero vector")
    print("  (0, 0) has y = 0 ≥ 0 ✓")
    print("  Zero vector IS in V")

    # Test 2: Closed under addition?
    print("\nTest 2: Closure under addition")
    v1 = np.array([1, 2])
    v2 = np.array([3, 4])
    sum_v = v1 + v2
    print(f"  v₁ = {v1} (y = {v1[1]} ≥ 0) ✓")
    print(f"  v₂ = {v2} (y = {v2[1]} ≥ 0) ✓")
    print(f"  v₁ + v₂ = {sum_v} (y = {sum_v[1]} ≥ 0) ✓")

    # Test 3: Closed under scalar multiplication?
    print("\nTest 3: Closure under scalar multiplication")
    print("  CRITICAL TEST: What about negative scalars?")
    v = np.array([1, 3])
    alpha = -2
    result = alpha * v
    print(f"  v = {v} (y = {v[1]} ≥ 0) ✓")
    print(f"  α = {alpha} (negative!)")
    print(f"  αv = {result} (y = {result[1]} < 0) ✗")
    print("\n  FAILS! αv is NOT in V when α < 0")

    print("\n" + "="*70)
    print("CONCLUSION: V is NOT a vector space")
    print("Reason: Fails closure under scalar multiplication (Axiom 6)")
    print("Counterexample: v = (1, 3) ∈ V, but -1·v = (-1, -3) ∉ V")
    print("="*70)

test_upper_half_plane()

#==============================================================================
# SOLUTION 1.2: Subspace Testing
#==============================================================================

print("\n" + "="*70)
print("SOLUTION 1.2: Subspace Testing")
print("="*70)

def test_subspace_1():
    """Test S₁ = {(x, y, z) : x + y + z = 0}"""
    print("\nS₁ = {(x, y, z) : x + y + z = 0}")
    print("This is a plane through the origin")

    # Test 1: Contains zero?
    print("\n1. Zero vector: 0 + 0 + 0 = 0 ✓")

    # Test 2: Closed under addition?
    print("\n2. Closure under addition:")
    v1 = np.array([1, -2, 1])
    v2 = np.array([2, 1, -3])
    print(f"   Let v₁ = {v1}, sum = {v1.sum()} ✓")
    print(f"   Let v₂ = {v2}, sum = {v2.sum()} ✓")
    v_sum = v1 + v2
    print(f"   v₁ + v₂ = {v_sum}, sum = {v_sum.sum()} ✓")

    # Test 3: Closed under scalar multiplication?
    print("\n3. Closure under scalar multiplication:")
    alpha = 3.5
    v_scaled = alpha * v1
    print(f"   α = {alpha}")
    print(f"   αv₁ = {v_scaled}, sum = {v_scaled.sum():.1f} ✓")

    print("\n✓ S₁ IS A SUBSPACE")
    print("  (It's the plane perpendicular to normal vector [1, 1, 1])")

def test_subspace_2():
    """Test S₂ = {(x, y, z) : x + y + z = 1}"""
    print("\nS₂ = {(x, y, z) : x + y + z = 1}")
    print("This is a plane NOT through the origin")

    print("\n1. Zero vector test:")
    print("   (0, 0, 0): 0 + 0 + 0 = 0 ≠ 1 ✗")
    print("\n✗ S₂ IS NOT A SUBSPACE")
    print("  Reason: Doesn't contain zero vector")

def test_subspace_3():
    """Test S₃ = {(x, y, z) : xy = 0}"""
    print("\nS₃ = {(x, y, z) : xy = 0}")
    print("This is the union of: yz-plane (x=0), xz-plane (y=0), z-axis (x=y=0)")

    print("\n1. Zero vector: 0·0 = 0 ✓")

    print("\n2. Closure under addition test:")
    v1 = np.array([0, 5, 3])  # x = 0
    v2 = np.array([7, 0, 2])  # y = 0
    v_sum = v1 + v2
    print(f"   v₁ = {v1} (x·y = {v1[0]*v1[1]}) ✓")
    print(f"   v₂ = {v2} (x·y = {v2[0]*v2[1]}) ✓")
    print(f"   v₁ + v₂ = {v_sum}")
    print(f"   x·y = {v_sum[0]} · {v_sum[1]} = {v_sum[0]*v_sum[1]} ≠ 0 ✗")

    print("\n✗ S₃ IS NOT A SUBSPACE")
    print("  Reason: NOT closed under addition")

def test_subspace_4():
    """Test S₄ = {(x, 2x, 3x) : x ∈ ℝ}"""
    print("\nS₄ = {(x, 2x, 3x) : x ∈ ℝ}")
    print("This is a line through the origin with direction [1, 2, 3]")

    print("\n1. Zero vector: x=0 gives (0, 0, 0) ✓")

    print("\n2. Closure under addition:")
    print("   (x₁, 2x₁, 3x₁) + (x₂, 2x₂, 3x₂) = (x₁+x₂, 2(x₁+x₂), 3(x₁+x₂))")
    print("   This has the form (x, 2x, 3x) where x = x₁+x₂ ✓")

    print("\n3. Closure under scalar multiplication:")
    print("   α(x, 2x, 3x) = (αx, 2αx, 3αx)")
    print("   This has the form (y, 2y, 3y) where y = αx ✓")

    print("\n✓ S₄ IS A SUBSPACE")
    print("  (It's the span of vector [1, 2, 3])")

test_subspace_1()
test_subspace_2()
test_subspace_3()
test_subspace_4()

#==============================================================================
# SOLUTION 1.3: Linear Independence
#==============================================================================

print("\n" + "="*70)
print("SOLUTION 1.3: Linear Independence")
print("="*70)

def analyze_independence():
    v1 = np.array([1, 2, 3])
    v2 = np.array([4, 5, 6])
    v3 = np.array([7, 8, 9])

    print(f"\nv₁ = {v1}")
    print(f"v₂ = {v2}")
    print(f"v₃ = {v3}")

    # Form matrix
    A = np.column_stack([v1, v2, v3])
    print(f"\nMatrix A = [v₁ | v₂ | v₃]:")
    print(A)

    # Compute rank
    rank = np.linalg.matrix_rank(A)
    print(f"\nrank(A) = {rank}")
    print(f"Number of vectors = {A.shape[1]}")
    print(f"\nrank < # vectors ⟹ DEPENDENT")

    # Find dependency
    print("\n" + "="*70)
    print("Finding the dependency relationship:")
    print("="*70)

    # Observation: Each row is an arithmetic sequence
    print("\nObservation:")
    print("  v₂ - v₁ = [3, 3, 3]")
    print("  v₃ - v₂ = [3, 3, 3]")
    print("\nSo: v₂ - v₁ = v₃ - v₂")
    print("   2v₂ = v₁ + v₃")
    print("   v₁ - 2v₂ + v₃ = 0")

    # Verify
    combo = v1 - 2*v2 + v3
    print(f"\nVerification: v₁ - 2v₂ + v₃ = {combo} ✓")

    # Alternative: v3 in terms of v1, v2
    print("\nExpress v₃ as linear combination:")
    print("  v₃ = 2v₂ - v₁")

    v3_reconstructed = 2*v2 - v1
    print(f"  2v₂ - v₁ = {v3_reconstructed}")
    print(f"  Matches v₃? {np.allclose(v3, v3_reconstructed)} ✓")

    # Dimension of span
    print(f"\ndim(span(v₁, v₂, v₃)) = rank(A) = {rank}")
    print("The span is a 2D plane in ℝ³")

analyze_independence()

#==============================================================================
# SOLUTION 1.4: Span and Basis
#==============================================================================

print("\n" + "="*70)
print("SOLUTION 1.4: Span and Basis")
print("="*70)

def find_basis():
    v1 = np.array([1, 0, 1, 0])
    v2 = np.array([0, 1, 0, 1])
    v3 = np.array([1, 1, 1, 1])

    print(f"v₁ = {v1}")
    print(f"v₂ = {v2}")
    print(f"v₃ = {v3}")

    A = np.column_stack([v1, v2, v3])
    rank = np.linalg.matrix_rank(A)

    print(f"\nrank(A) = {rank}")
    print(f"dim(span) = {rank}")

    # Notice: v3 = v1 + v2
    print("\nObservation: v₃ = v₁ + v₂")
    print(f"Check: v₁ + v₂ = {v1 + v2} = v₃ ✓")

    print("\nBasis for span(v₁, v₂, v₃): {v₁, v₂}")
    print("(Any two of them work, but v₁ and v₂ are simplest)")

def test_membership():
    v1 = np.array([1, 0, 1, 0])
    v2 = np.array([0, 1, 0, 1])
    target = np.array([1, 2, 1, 2])

    print(f"\nIs {target} in span(v₁, v₂, v₃)?")

    # Solve: α₁v₁ + α₂v₂ = target
    # [1 0] [α₁]   [1]
    # [0 1] [α₂] = [2]
    # [1 0]        [1]
    # [0 1]        [2]

    A = np.column_stack([v1, v2])
    # Use least squares (overdetermined system)
    coeffs, residuals, rank, s = np.linalg.lstsq(A, target, rcond=None)

    print(f"\nSolving: α₁v₁ + α₂v₂ = {target}")
    print(f"Solution: α₁ = {coeffs[0]:.6f}, α₂ = {coeffs[1]:.6f}")

    reconstruction = coeffs[0]*v1 + coeffs[1]*v2
    print(f"\nReconstruction: {coeffs[0]:.1f}v₁ + {coeffs[1]:.1f}v₂ = {reconstruction}")
    print(f"Target:         {target}")
    print(f"Match? {np.allclose(reconstruction, target)} ✓")

    print("\nYES, it's in the span: [1, 2, 1, 2] = 1·v₁ + 2·v₂")

def find_orthogonal_vector():
    v1 = np.array([1, 0, 1, 0])
    v2 = np.array([0, 1, 0, 1])

    print("\nFinding vector NOT in span(v₁, v₂):")

    # The span is 2D in ℝ⁴, so we have a 2D orthogonal complement
    # One approach: Find null space of A^T

    A = np.column_stack([v1, v2])

    # Vectors orthogonal to span
    # Try some simple ones
    candidates = [
        np.array([1, 0, -1, 0]),   # Orthogonal to v1
        np.array([0, 1, 0, -1]),   # Orthogonal to v2
        np.array([1, -1, 0, 0]),
        np.array([0, 0, 1, -1])
    ]

    print("\nCandidate vectors orthogonal to the span:")
    for i, w in enumerate(candidates, 1):
        dot1 = np.dot(w, v1)
        dot2 = np.dot(w, v2)
        print(f"  w{i} = {w}")
        print(f"      w{i}·v₁ = {dot1}, w{i}·v₂ = {dot2}")
        if dot1 == 0 and dot2 == 0:
            print(f"      ✓ Orthogonal to span!")

    print("\nExample: w = [1, 0, -1, 0] is NOT in span(v₁, v₂)")

find_basis()
test_membership()
find_orthogonal_vector()

#==============================================================================
# SOLUTION 1.5: Geometric Interpretation
#==============================================================================

print("\n" + "="*70)
print("SOLUTION 1.5: Geometric Understanding")
print("="*70)

def geometric_analysis():
    # Define subspaces
    d1 = np.array([1, 1, 0])   # Direction of L1
    d2 = np.array([1, -1, 0])  # Direction of L2
    n = np.array([0, 0, 1])    # Normal to P

    print("L₁: Line through origin, direction [1, 1, 0]")
    print("L₂: Line through origin, direction [1, -1, 0]")
    print("P: Plane through origin, normal [0, 0, 1] (the xy-plane)")

    # a) Express as spans
    print("\na) As spans:")
    print("   L₁ = span([1, 1, 0])")
    print("   L₂ = span([1, -1, 0])")
    print("   P = span([1, 0, 0], [0, 1, 0])  or  {(x,y,z) : z=0}")

    # b) Check L1, L2 in P
    print("\nb) Are L₁, L₂ subspaces of P?")
    print(f"   Direction of L₁: {d1}, z-component = {d1[2]} ✓")
    print(f"   Direction of L₂: {d2}, z-component = {d2[2]} ✓")
    print("   Both have z=0, so YES, L₁ ⊆ P and L₂ ⊆ P")

    # c) Is L1 + L2 = P?
    print("\nc) Is L₁ + L₂ = P?")
    # Check if d1 and d2 span the xy-plane
    A = np.column_stack([d1[:2], d2[:2]])  # Only xy components
    rank = np.linalg.matrix_rank(A)
    print(f"   rank([d₁, d₂] in xy-plane) = {rank}")
    print(f"   dim(xy-plane) = 2")
    print("   YES, L₁ + L₂ = P (the entire xy-plane)")

    # Verify by showing [1,0,0] and [0,1,0] can be written as combinations
    print("\n   Verification:")
    print("   [1,0,0] = 0.5·[1,1,0] + 0.5·[1,-1,0] ✓")
    print("   [0,1,0] = 0.5·[1,1,0] - 0.5·[1,-1,0] ✓")

    # d) Intersection
    print("\nd) L₁ ∩ L₂ = ?")
    print("   L₁ ∩ L₂ = {0} (only the origin)")
    print("   Reason: [1,1,0] and [1,-1,0] are not parallel")

geometric_analysis()

def visualize_subspaces():
    """3D visualization"""
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Plot the xy-plane (P)
    x = np.linspace(-2, 2, 10)
    y = np.linspace(-2, 2, 10)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)

    ax.plot_surface(X, Y, Z, alpha=0.2, color='lightblue', label='Plane P (z=0)')

    # Plot L1
    t1 = np.linspace(-2, 2, 100)
    L1 = np.array([t1, t1, np.zeros_like(t1)])
    ax.plot(L1[0], L1[1], L1[2], 'r-', linewidth=3, label='L₁: direction [1,1,0]')

    # Plot L2
    t2 = np.linspace(-2, 2, 100)
    L2 = np.array([t2, -t2, np.zeros_like(t2)])
    ax.plot(L2[0], L2[1], L2[2], 'g-', linewidth=3, label='L₂: direction [1,-1,0]')

    # Origin
    ax.scatter([0], [0], [0], color='black', s=100, zorder=5, label='Origin (intersection)')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_zlim(-1, 1)
    ax.legend(loc='upper left')
    ax.set_title('Geometric Relationships: Lines L₁, L₂ in Plane P', fontsize=13, fontweight='bold')

    plt.savefig('/Users/ekuekpodar/ml_math/visualizations/geometric_subspaces.png', dpi=150, bbox_inches='tight')
    print("\n✓ Saved: geometric_subspaces.png")
    plt.close()

visualize_subspaces()

#==============================================================================
# SOLUTION 1.6: ML Application - Feature Dependence
#==============================================================================

print("\n" + "="*70)
print("SOLUTION 1.6: Feature Dependence in ML")
print("="*70)

def demonstrate_feature_dependence():
    """Show problems with dependent features"""
    np.random.seed(42)
    n_samples = 100

    # Generate features
    f1_area = np.random.uniform(500, 3000, n_samples)
    f2_bedrooms = np.random.randint(1, 6, n_samples)
    f3_bathrooms = np.random.randint(1, 4, n_samples)
    f4_total_rooms = f2_bedrooms + f3_bathrooms  # DEPENDENT!

    # True relationship for price
    noise = np.random.normal(0, 10000, n_samples)
    price = 100*f1_area + 50000*f2_bedrooms + 30000*f3_bathrooms + noise

    print("\na) Why f₄ = bedrooms + bathrooms causes problems:")
    print("="*70)
    print("f₄ is a LINEAR COMBINATION of f₂ and f₃:")
    print("  f₄ = 1·f₂ + 1·f₃")
    print("\nThis means columns of feature matrix are LINEARLY DEPENDENT")
    print("Result: Matrix is rank-deficient, not invertible")
    print("Impact: Infinitely many solutions to regression problem!")

    # Case 1: With dependent feature
    print("\n" + "="*70)
    print("CASE 1: Including dependent feature f₄")
    print("="*70)

    X_dependent = np.column_stack([f1_area, f2_bedrooms, f3_bathrooms, f4_total_rooms])

    print(f"\nFeature matrix shape: {X_dependent.shape}")
    print(f"Rank: {np.linalg.matrix_rank(X_dependent)}")
    print(f"Expected rank (if independent): {X_dependent.shape[1]}")
    print(f"Rank-deficient? {np.linalg.matrix_rank(X_dependent) < X_dependent.shape[1]} ⚠")

    # Condition number
    cond = np.linalg.cond(X_dependent)
    print(f"\nCondition number: {cond:.2e}")
    print(f"Very large! (>1e10) ⟹ NUMERICAL INSTABILITY")

    # Try regression
    model1 = LinearRegression()
    model1.fit(X_dependent, price)

    print(f"\nFitted coefficients:")
    print(f"  Area:      {model1.coef_[0]:.2f}")
    print(f"  Bedrooms:  {model1.coef_[1]:.2f}")
    print(f"  Bathrooms: {model1.coef_[2]:.2f}")
    print(f"  Total:     {model1.coef_[3]:.2f}")

    print("\nPROBLEM: Coefficients are unstable!")
    print("Tiny changes in data ⟹ huge changes in coefficients")

    # Case 2: Without dependent feature
    print("\n" + "="*70)
    print("CASE 2: Removing dependent feature f₄")
    print("="*70)

    X_independent = np.column_stack([f1_area, f2_bedrooms, f3_bathrooms])

    print(f"\nFeature matrix shape: {X_independent.shape}")
    print(f"Rank: {np.linalg.matrix_rank(X_independent)}")
    print(f"Full rank? {np.linalg.matrix_rank(X_independent) == X_independent.shape[1]} ✓")

    cond2 = np.linalg.cond(X_independent)
    print(f"\nCondition number: {cond2:.2e}")
    print(f"Much better! ({cond2/cond:.0e}x improvement)")

    model2 = LinearRegression()
    model2.fit(X_independent, price)

    print(f"\nFitted coefficients:")
    print(f"  Area:      {model2.coef_[0]:.2f} (true: 100)")
    print(f"  Bedrooms:  {model2.coef_[1]:.2f} (true: 50000)")
    print(f"  Bathrooms: {model2.coef_[2]:.2f} (true: 30000)")

    print("\nMuch more stable and interpretable!")

    # Compare predictions
    from sklearn.metrics import r2_score

    pred1 = model1.predict(X_dependent)
    pred2 = model2.predict(X_independent)

    r2_1 = r2_score(price, pred1)
    r2_2 = r2_score(price, pred2)

    print(f"\nR² scores:")
    print(f"  With f₄:    {r2_1:.6f}")
    print(f"  Without f₄: {r2_2:.6f}")
    print("\nPredictions are similar, but second model is more stable!")

    print("\n" + "="*70)
    print("KEY LESSON:")
    print("Linear dependence in features ⟹ ILL-CONDITIONED problem")
    print("Always check for and remove redundant features!")
    print("="*70)

demonstrate_feature_dependence()

#==============================================================================
# CHALLENGE: Gram-Schmidt Orthogonalization
#==============================================================================

print("\n" + "="*70)
print("CHALLENGE SOLUTION: Gram-Schmidt")
print("="*70)

def gram_schmidt(V):
    """
    Gram-Schmidt orthogonalization

    Args:
        V: matrix with input vectors as columns (n × k)

    Returns:
        U: matrix with orthonormal vectors as columns (n × k)
    """
    # Convert to float to avoid integer division issues
    V = V.astype(float)

    n, k = V.shape
    U = np.zeros((n, k))

    for i in range(k):
        # Start with current vector
        u_i = V[:, i].copy()

        # Subtract projections onto all previous orthonormal vectors
        for j in range(i):
            projection = np.dot(U[:, j], V[:, i]) * U[:, j]
            u_i = u_i - projection

        # Normalize
        norm = np.linalg.norm(u_i)
        if norm < 1e-10:
            raise ValueError(f"Vector {i} is in span of previous vectors!")

        U[:, i] = u_i / norm

    return U

def test_gram_schmidt():
    print("\nTest 1: Identity matrix (already orthonormal)")
    print("="*70)
    I = np.eye(3)
    result = gram_schmidt(I)
    print("Input:")
    print(I)
    print("\nOutput (should be identical):")
    print(result)
    print(f"\nOrthonormal? {np.allclose(result.T @ result, np.eye(3))} ✓")

    print("\n\nTest 2: Random vectors")
    print("="*70)
    V = np.array([[1, 1, 0],
                  [0, 1, 1],
                  [1, 0, 1]]).T

    print("Input vectors:")
    print(V)

    result = gram_schmidt(V)

    print("\nOrthonormal vectors:")
    print(result)

    # Verify orthonormality
    print("\nVerification:")
    print("U^T U (should be identity):")
    print(result.T @ result)

    is_orthonormal = np.allclose(result.T @ result, np.eye(3))
    print(f"\nOrthonormal? {is_orthonormal} ✓")

    # Verify same span (check rank)
    same_rank = np.linalg.matrix_rank(V) == np.linalg.matrix_rank(result)
    print(f"Same rank? {same_rank} ✓")

    print("\n" + "="*70)
    print("HOW IT WORKS:")
    print("="*70)
    print("For each new vector v_i:")
    print("  1. Remove components parallel to all previous u_j")
    print("     (This makes it orthogonal)")
    print("  2. Divide by its length")
    print("     (This makes it unit length)")
    print("\nResult: Orthonormal basis for same span!")
    print("="*70)

test_gram_schmidt()

print("\n" + "="*70)
print("ALL SOLUTIONS COMPLETE!")
print("="*70)
print("\nKey Takeaways:")
print("1. Not every set with vectors is a vector space")
print("2. Subspaces must contain 0, closed under + and scalar ·")
print("3. Linear dependence ⟹ redundancy ⟹ numerical issues in ML")
print("4. Rank tells you the 'true' dimension of your data")
print("5. Gram-Schmidt: Recipe for orthonormal bases")
print("="*70 + "\n")
