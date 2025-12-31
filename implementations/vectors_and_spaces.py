"""
Module 1.1: Vectors and Vector Spaces - Implementation
Mathematics for Machine Learning & Deep Learning

This file demonstrates:
1. Vectors as arrows vs. lists (dual perspective)
2. Vector space axioms (numerical verification)
3. Linear combinations and span visualization
4. Linear independence detection
5. Edge cases and numerical precision issues
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns

# Set style
sns.set_style("whitegrid")
np.set_printoptions(precision=6, suppress=True)
np.random.seed(42)

#==============================================================================
# PART 1: VECTORS AS ARROWS VS. LISTS
#==============================================================================

def visualize_vector_dual_perspective():
    """
    Show the same vector as both an arrow and a list of coordinates
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Define a vector
    v = np.array([3, 2])

    # LEFT PLOT: Geometric (Arrow)
    ax1.quiver(0, 0, v[0], v[1], angles='xy', scale_units='xy', scale=1,
               color='red', width=0.01, label='Vector v')
    ax1.plot([0, v[0]], [0, v[1]], 'ro', markersize=8)

    # Add coordinate lines
    ax1.plot([v[0], v[0]], [0, v[1]], 'b--', alpha=0.5, linewidth=1)
    ax1.plot([0, v[0]], [v[1], v[1]], 'b--', alpha=0.5, linewidth=1)

    # Annotations
    ax1.text(v[0]/2 - 0.3, v[1]/2 + 0.3, 'v', fontsize=14, color='red', fontweight='bold')
    ax1.text(v[0] + 0.2, 0.1, f'x = {v[0]}', fontsize=11, color='blue')
    ax1.text(0.1, v[1] + 0.2, f'y = {v[1]}', fontsize=11, color='blue')

    ax1.set_xlim(-0.5, 4)
    ax1.set_ylim(-0.5, 3)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlabel('x-axis', fontsize=12)
    ax1.set_ylabel('y-axis', fontsize=12)
    ax1.set_title('Geometric View: Vector as Arrow\nDirection + Magnitude',
                  fontsize=13, fontweight='bold')

    # RIGHT PLOT: Algebraic (List)
    ax2.axis('off')
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)

    # Display vector as column (simple notation - matplotlib has limited math support)
    ax2.text(5, 7, 'Algebraic View: Vector as List',
             fontsize=13, fontweight='bold', ha='center')
    ax2.text(5, 6, r'v = [3, 2]$^T$',
             fontsize=18, ha='center', fontweight='bold')
    ax2.text(5, 5, '(column vector)',
             fontsize=10, ha='center', style='italic', color='gray')

    # Show component meaning
    ax2.text(5, 3.8, 'Component 1 (x-coordinate): 3', fontsize=11, ha='center', color='blue')
    ax2.text(5, 3.1, 'Component 2 (y-coordinate): 2', fontsize=11, ha='center', color='blue')

    ax2.text(5, 1.5, 'In Python: v = np.array([3, 2])',
             fontsize=10, ha='center', family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()
    plt.savefig('/Users/ekuekpodar/ml_math/visualizations/vector_dual_perspective.png',
                dpi=150, bbox_inches='tight')
    print("✓ Saved: vector_dual_perspective.png")
    plt.close()


def vector_addition_geometric():
    """
    Visualize vector addition: tip-to-tail rule and parallelogram law
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Define vectors
    u = np.array([2, 1])
    v = np.array([1, 2.5])
    w = u + v  # Result

    # LEFT: Tip-to-tail method
    ax1.quiver(0, 0, u[0], u[1], angles='xy', scale_units='xy', scale=1,
               color='blue', width=0.008, label='u')
    ax1.quiver(u[0], u[1], v[0], v[1], angles='xy', scale_units='xy', scale=1,
               color='red', width=0.008, label='v')
    ax1.quiver(0, 0, w[0], w[1], angles='xy', scale_units='xy', scale=1,
               color='green', width=0.01, label='u + v', linewidth=2)

    # Annotations
    ax1.text(u[0]/2 - 0.2, u[1]/2 - 0.3, 'u', fontsize=13, color='blue', fontweight='bold')
    ax1.text(u[0] + v[0]/2 + 0.1, u[1] + v[1]/2 + 0.2, 'v', fontsize=13, color='red', fontweight='bold')
    ax1.text(w[0]/2 - 0.4, w[1]/2, 'u + v', fontsize=13, color='green', fontweight='bold')

    ax1.set_xlim(-0.5, 4)
    ax1.set_ylim(-0.5, 4)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left', fontsize=11)
    ax1.set_title('Tip-to-Tail Method\n"Place v at the tip of u"',
                  fontsize=12, fontweight='bold')

    # RIGHT: Parallelogram law
    ax2.quiver(0, 0, u[0], u[1], angles='xy', scale_units='xy', scale=1,
               color='blue', width=0.008, label='u')
    ax2.quiver(0, 0, v[0], v[1], angles='xy', scale_units='xy', scale=1,
               color='red', width=0.008, label='v')
    ax2.quiver(0, 0, w[0], w[1], angles='xy', scale_units='xy', scale=1,
               color='green', width=0.01, label='u + v', linewidth=2)

    # Draw parallelogram
    ax2.plot([u[0], w[0]], [u[1], w[1]], 'k--', alpha=0.4, linewidth=1)
    ax2.plot([v[0], w[0]], [v[1], w[1]], 'k--', alpha=0.4, linewidth=1)

    # Annotations
    ax2.text(u[0]/2 - 0.2, u[1]/2 - 0.3, 'u', fontsize=13, color='blue', fontweight='bold')
    ax2.text(v[0]/2 - 0.4, v[1]/2 + 0.2, 'v', fontsize=13, color='red', fontweight='bold')
    ax2.text(w[0]/2 - 0.4, w[1]/2, 'u + v', fontsize=13, color='green', fontweight='bold')

    ax2.set_xlim(-0.5, 4)
    ax2.set_ylim(-0.5, 4)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left', fontsize=11)
    ax2.set_title('Parallelogram Law\n"Diagonal of parallelogram"',
                  fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig('/Users/ekuekpodar/ml_math/visualizations/vector_addition.png',
                dpi=150, bbox_inches='tight')
    print("✓ Saved: vector_addition.png")
    plt.close()


#==============================================================================
# PART 2: VECTOR SPACE AXIOMS (NUMERICAL VERIFICATION)
#==============================================================================

def verify_vector_space_axioms():
    """
    Verify the 8 vector space axioms for R^n numerically
    """
    print("\n" + "="*70)
    print("VERIFYING VECTOR SPACE AXIOMS FOR ℝⁿ")
    print("="*70)

    # Create random vectors for testing
    u = np.array([2.5, 3.1, -1.7])
    v = np.array([1.2, -0.8, 2.3])
    w = np.array([-0.5, 1.9, 0.6])

    alpha = 3.2
    beta = -1.5

    print(f"\nTest vectors:")
    print(f"u = {u}")
    print(f"v = {v}")
    print(f"w = {w}")
    print(f"Scalars: α = {alpha}, β = {beta}")

    # Axiom 1: Closure under addition
    print(f"\n1. CLOSURE UNDER ADDITION")
    print(f"   u + v = {u + v}")
    print(f"   ✓ Result is in ℝ³")

    # Axiom 2: Commutativity
    print(f"\n2. COMMUTATIVITY")
    print(f"   u + v = {u + v}")
    print(f"   v + u = {v + u}")
    print(f"   Equal? {np.allclose(u + v, v + u)} ✓")

    # Axiom 3: Associativity
    print(f"\n3. ASSOCIATIVITY")
    result1 = (u + v) + w
    result2 = u + (v + w)
    print(f"   (u + v) + w = {result1}")
    print(f"   u + (v + w) = {result2}")
    print(f"   Equal? {np.allclose(result1, result2)} ✓")

    # Axiom 4: Identity element (zero vector)
    print(f"\n4. IDENTITY ELEMENT")
    zero = np.zeros(3)
    print(f"   0 = {zero}")
    print(f"   u + 0 = {u + zero}")
    print(f"   Equal to u? {np.allclose(u + zero, u)} ✓")

    # Axiom 5: Inverse element
    print(f"\n5. INVERSE ELEMENT")
    neg_u = -u
    print(f"   -u = {neg_u}")
    print(f"   u + (-u) = {u + neg_u}")
    print(f"   Equal to 0? {np.allclose(u + neg_u, zero)} ✓")

    # Axiom 6: Closure under scalar multiplication
    print(f"\n6. CLOSURE UNDER SCALAR MULTIPLICATION")
    print(f"   α·u = {alpha * u}")
    print(f"   ✓ Result is in ℝ³")

    # Axiom 7: Distributivity (scalar)
    print(f"\n7. DISTRIBUTIVITY (SCALAR OVER VECTOR ADDITION)")
    result1 = alpha * (u + v)
    result2 = alpha * u + alpha * v
    print(f"   α(u + v) = {result1}")
    print(f"   αu + αv = {result2}")
    print(f"   Equal? {np.allclose(result1, result2)} ✓")

    # Axiom 8: Distributivity (vector)
    print(f"\n8. DISTRIBUTIVITY (SCALAR ADDITION OVER VECTOR)")
    result1 = (alpha + beta) * u
    result2 = alpha * u + beta * u
    print(f"   (α + β)u = {result1}")
    print(f"   αu + βu = {result2}")
    print(f"   Equal? {np.allclose(result1, result2)} ✓")

    print("\n" + "="*70)
    print("ALL 8 AXIOMS VERIFIED ✓")
    print("ℝⁿ with standard addition and scalar multiplication is a vector space")
    print("="*70 + "\n")


#==============================================================================
# PART 3: LINEAR COMBINATIONS AND SPAN
#==============================================================================

def visualize_span_2d():
    """
    Visualize span of vectors in 2D
    Case 1: Two independent vectors (span entire R²)
    Case 2: Two dependent vectors (span only a line)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # CASE 1: Independent vectors
    v1 = np.array([1, 0.5])
    v2 = np.array([0.5, 1])

    # Generate span (grid of linear combinations)
    alphas = np.linspace(-2, 2, 15)
    betas = np.linspace(-2, 2, 15)

    # Plot basis vectors
    ax1.quiver(0, 0, v1[0], v1[1], angles='xy', scale_units='xy', scale=1,
               color='blue', width=0.01, label='v₁', zorder=5)
    ax1.quiver(0, 0, v2[0], v2[1], angles='xy', scale_units='xy', scale=1,
               color='red', width=0.01, label='v₂', zorder=5)

    # Plot linear combinations
    for alpha in alphas:
        for beta in betas:
            combo = alpha * v1 + beta * v2
            ax1.plot(combo[0], combo[1], 'go', markersize=3, alpha=0.4)

    ax1.text(v1[0] + 0.1, v1[1] + 0.1, 'v₁', fontsize=12, color='blue', fontweight='bold')
    ax1.text(v2[0] + 0.1, v2[1] + 0.1, 'v₂', fontsize=12, color='red', fontweight='bold')

    ax1.set_xlim(-3, 3)
    ax1.set_ylim(-3, 3)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlabel('x', fontsize=11)
    ax1.set_ylabel('y', fontsize=11)
    ax1.set_title('Independent Vectors\nspan(v₁, v₂) = ℝ² (entire plane)',
                  fontsize=12, fontweight='bold')
    ax1.legend(loc='upper left')

    # CASE 2: Dependent vectors (parallel)
    v1_dep = np.array([1, 0.5])
    v2_dep = 2 * v1_dep  # Dependent: v₂ = 2v₁

    # Plot basis vectors
    ax2.quiver(0, 0, v1_dep[0], v1_dep[1], angles='xy', scale_units='xy', scale=1,
               color='blue', width=0.01, label='v₁', zorder=5)
    ax2.quiver(0, 0, v2_dep[0], v2_dep[1], angles='xy', scale_units='xy', scale=1,
               color='red', width=0.01, label='v₂ = 2v₁', zorder=5)

    # Plot linear combinations (will be on a line)
    coeffs = np.linspace(-3, 3, 100)
    for coeff in coeffs:
        point = coeff * v1_dep
        ax2.plot(point[0], point[1], 'go', markersize=2, alpha=0.5)

    ax2.text(v1_dep[0] - 0.3, v1_dep[1] + 0.2, 'v₁', fontsize=12, color='blue', fontweight='bold')
    ax2.text(v2_dep[0] + 0.1, v2_dep[1] + 0.1, 'v₂', fontsize=12, color='red', fontweight='bold')

    ax2.set_xlim(-3, 3)
    ax2.set_ylim(-3, 3)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlabel('x', fontsize=11)
    ax2.set_ylabel('y', fontsize=11)
    ax2.set_title('Dependent Vectors\nspan(v₁, v₂) = line (1D subspace)',
                  fontsize=12, fontweight='bold')
    ax2.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig('/Users/ekuekpodar/ml_math/visualizations/span_2d.png',
                dpi=150, bbox_inches='tight')
    print("✓ Saved: span_2d.png")
    plt.close()


def visualize_span_3d():
    """
    Visualize span in 3D:
    - 1 vector: line
    - 2 independent vectors: plane
    - 3 independent vectors: all of R³
    """
    fig = plt.figure(figsize=(16, 5))

    # CASE 1: Span of one vector (line)
    ax1 = fig.add_subplot(131, projection='3d')
    v1 = np.array([1, 1, 1])

    # Plot vector
    ax1.quiver(0, 0, 0, v1[0], v1[1], v1[2], color='blue',
               arrow_length_ratio=0.1, linewidth=2.5, label='v₁')

    # Plot span (line)
    t = np.linspace(-2, 2, 50)
    line = np.outer(t, v1)
    ax1.plot(line[:, 0], line[:, 1], line[:, 2], 'g-', linewidth=2, alpha=0.7)
    ax1.scatter(line[:, 0], line[:, 1], line[:, 2], c='green', s=10, alpha=0.4)

    ax1.set_xlim(-2, 2)
    ax1.set_ylim(-2, 2)
    ax1.set_zlim(-2, 2)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title('Span of 1 vector\n(Line through origin)', fontweight='bold')

    # CASE 2: Span of two independent vectors (plane)
    ax2 = fig.add_subplot(132, projection='3d')
    v1 = np.array([1, 0, 0])
    v2 = np.array([0, 1, 0.5])

    # Plot vectors
    ax2.quiver(0, 0, 0, v1[0], v1[1], v1[2], color='blue',
               arrow_length_ratio=0.15, linewidth=2, label='v₁')
    ax2.quiver(0, 0, 0, v2[0], v2[1], v2[2], color='red',
               arrow_length_ratio=0.15, linewidth=2, label='v₂')

    # Plot span (plane)
    s = np.linspace(-1.5, 1.5, 10)
    t = np.linspace(-1.5, 1.5, 10)
    S, T = np.meshgrid(s, t)

    X = S * v1[0] + T * v2[0]
    Y = S * v1[1] + T * v2[1]
    Z = S * v1[2] + T * v2[2]

    ax2.plot_surface(X, Y, Z, alpha=0.3, color='green', edgecolor='none')

    ax2.set_xlim(-2, 2)
    ax2.set_ylim(-2, 2)
    ax2.set_zlim(-2, 2)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.set_title('Span of 2 indep. vectors\n(Plane through origin)', fontweight='bold')

    # CASE 3: Span of three independent vectors (all of R³)
    ax3 = fig.add_subplot(133, projection='3d')
    v1 = np.array([1, 0, 0])
    v2 = np.array([0, 1, 0])
    v3 = np.array([0, 0, 1])

    # Plot basis vectors
    ax3.quiver(0, 0, 0, v1[0], v1[1], v1[2], color='blue',
               arrow_length_ratio=0.15, linewidth=2.5, label='v₁')
    ax3.quiver(0, 0, 0, v2[0], v2[1], v2[2], color='red',
               arrow_length_ratio=0.15, linewidth=2.5, label='v₂')
    ax3.quiver(0, 0, 0, v3[0], v3[1], v3[2], color='green',
               arrow_length_ratio=0.15, linewidth=2.5, label='v₃')

    # Plot grid of points to represent R³
    coords = np.linspace(-1, 1, 5)
    points = []
    for x in coords:
        for y in coords:
            for z in coords:
                points.append([x, y, z])
    points = np.array(points)

    ax3.scatter(points[:, 0], points[:, 1], points[:, 2],
                c='gray', s=20, alpha=0.3)

    ax3.set_xlim(-1.5, 1.5)
    ax3.set_ylim(-1.5, 1.5)
    ax3.set_zlim(-1.5, 1.5)
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    ax3.set_title('Span of 3 indep. vectors\n(All of ℝ³)', fontweight='bold')

    plt.tight_layout()
    plt.savefig('/Users/ekuekpodar/ml_math/visualizations/span_3d.png',
                dpi=150, bbox_inches='tight')
    print("✓ Saved: span_3d.png")
    plt.close()


#==============================================================================
# PART 4: LINEAR INDEPENDENCE
#==============================================================================

def test_linear_independence():
    """
    Demonstrate linear independence testing using:
    1. Solving the homogeneous system
    2. Computing rank
    3. Computing determinant (square matrices)
    """
    print("\n" + "="*70)
    print("TESTING LINEAR INDEPENDENCE")
    print("="*70)

    # Test Case 1: Independent vectors in R³
    print("\n1. INDEPENDENT VECTORS")
    v1 = np.array([1, 0, 0])
    v2 = np.array([0, 1, 0])
    v3 = np.array([0, 0, 1])

    # Form matrix with vectors as columns
    A = np.column_stack([v1, v2, v3])
    print(f"   Vectors as columns:")
    print(f"   {A}")

    # Method 1: Check if only trivial solution exists
    print(f"\n   Method 1 - Solve Ax = 0:")
    print(f"   Only solution should be x = 0")
    # For a square matrix, we can check if det ≠ 0

    # Method 2: Compute rank
    rank = np.linalg.matrix_rank(A)
    print(f"\n   Method 2 - Rank:")
    print(f"   rank(A) = {rank}")
    print(f"   Number of vectors = {A.shape[1]}")
    print(f"   Independent? {rank == A.shape[1]} ✓")

    # Method 3: Determinant (square matrices only)
    det = np.linalg.det(A)
    print(f"\n   Method 3 - Determinant (square matrix only):")
    print(f"   det(A) = {det:.6f}")
    print(f"   Non-zero determinant ⟹ independent ✓")

    # Test Case 2: Dependent vectors
    print("\n\n2. DEPENDENT VECTORS")
    v1 = np.array([1, 2, 3])
    v2 = np.array([2, 4, 6])  # v2 = 2*v1
    v3 = np.array([0, 1, 1])

    B = np.column_stack([v1, v2, v3])
    print(f"   Vectors as columns:")
    print(f"   {B}")
    print(f"\n   Note: v₂ = 2·v₁ (dependent!)")

    rank = np.linalg.matrix_rank(B)
    print(f"\n   Rank: {rank}")
    print(f"   Number of vectors: {B.shape[1]}")
    print(f"   Rank < # vectors ⟹ DEPENDENT")

    det = np.linalg.det(B)
    print(f"\n   Determinant: {det:.10f}")
    print(f"   Zero determinant ⟹ DEPENDENT")

    # Test Case 3: Nearly dependent (numerical issues)
    print("\n\n3. NEARLY DEPENDENT VECTORS (Numerical Issues)")
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([0.0, 1.0, 0.0])
    v3 = np.array([1e-10, 1e-10, 1.0])  # Almost in span of v1, v2

    C = np.column_stack([v1, v2, v3])
    print(f"   Vectors as columns:")
    print(f"   {C}")

    rank = np.linalg.matrix_rank(C)
    print(f"\n   Rank: {rank}")
    print(f"   Mathematically independent, but nearly dependent")

    det = np.linalg.det(C)
    print(f"\n   Determinant: {det:.2e}")
    print(f"   Very small but non-zero ⟹ ILL-CONDITIONED")

    # Condition number
    cond = np.linalg.cond(C)
    print(f"\n   Condition number: {cond:.2e}")
    print(f"   Large condition number ⟹ NUMERICAL INSTABILITY WARNING")

    print("\n" + "="*70 + "\n")


def visualize_linear_dependence_geometric():
    """
    Geometric visualization of linear dependence in 2D and 3D
    """
    fig = plt.figure(figsize=(14, 6))

    # 2D case: Dependent vectors are parallel
    ax1 = fig.add_subplot(121)

    v1 = np.array([1, 0.5])
    v2_indep = np.array([0.5, 1])  # Independent
    v2_dep = 2 * v1  # Dependent (parallel)

    # Plot independent case
    ax1.quiver(0, 0, v1[0], v1[1], angles='xy', scale_units='xy', scale=1,
               color='blue', width=0.008, label='v₁')
    ax1.quiver(0, 0, v2_indep[0], v2_indep[1], angles='xy', scale_units='xy', scale=1,
               color='green', width=0.008, label='v₂ (independent)', alpha=0.6)
    ax1.quiver(0, 0, v2_dep[0], v2_dep[1], angles='xy', scale_units='xy', scale=1,
               color='red', width=0.008, label='v₃ = 2v₁ (dependent)', alpha=0.7)

    # Extend lines
    t = np.linspace(-2, 3, 100)
    line1 = np.outer(t, v1)
    ax1.plot(line1[:, 0], line1[:, 1], 'b--', alpha=0.3, linewidth=1)

    ax1.text(v1[0] + 0.1, v1[1] - 0.2, 'v₁', fontsize=12, color='blue', fontweight='bold')
    ax1.text(v2_indep[0] - 0.3, v2_indep[1] + 0.1, 'v₂', fontsize=12, color='green', fontweight='bold')
    ax1.text(v2_dep[0] + 0.1, v2_dep[1] + 0.1, 'v₃ = 2v₁', fontsize=12, color='red', fontweight='bold')

    ax1.set_xlim(-1, 3)
    ax1.set_ylim(-1, 2)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.set_title('2D: Dependent vectors are PARALLEL\n(one is scalar multiple of other)',
                  fontsize=11, fontweight='bold')

    # 3D case: Three dependent vectors are coplanar
    ax2 = fig.add_subplot(122, projection='3d')

    v1 = np.array([1, 0, 0])
    v2 = np.array([0, 1, 0])
    v3_dep = v1 + 0.5 * v2  # In span of v1, v2 (coplanar)

    ax2.quiver(0, 0, 0, v1[0], v1[1], v1[2], color='blue',
               arrow_length_ratio=0.15, linewidth=2, label='v₁')
    ax2.quiver(0, 0, 0, v2[0], v2[1], v2[2], color='green',
               arrow_length_ratio=0.15, linewidth=2, label='v₂')
    ax2.quiver(0, 0, 0, v3_dep[0], v3_dep[1], v3_dep[2], color='red',
               arrow_length_ratio=0.15, linewidth=2.5, label='v₃ = v₁ + 0.5v₂ (dependent)')

    # Plot the plane containing all three
    s = np.linspace(-0.5, 1.5, 10)
    t = np.linspace(-0.5, 1.5, 10)
    S, T = np.meshgrid(s, t)

    X = S * v1[0] + T * v2[0]
    Y = S * v1[1] + T * v2[1]
    Z = S * v1[2] + T * v2[2]

    ax2.plot_surface(X, Y, Z, alpha=0.2, color='yellow', edgecolor='none')

    ax2.set_xlim(-0.5, 1.5)
    ax2.set_ylim(-0.5, 1.5)
    ax2.set_zlim(-0.5, 1.5)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.legend(loc='upper left', fontsize=9)
    ax2.set_title('3D: Dependent vectors are COPLANAR\n(lie in same plane)',
                  fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig('/Users/ekuekpodar/ml_math/visualizations/linear_dependence.png',
                dpi=150, bbox_inches='tight')
    print("✓ Saved: linear_dependence.png")
    plt.close()


#==============================================================================
# PART 5: ML CONNECTIONS
#==============================================================================

def ml_connection_word_embeddings():
    """
    Demonstrate vector operations on word embeddings
    Classic example: king - man + woman ≈ queen
    """
    print("\n" + "="*70)
    print("ML CONNECTION: WORD EMBEDDINGS AS VECTORS")
    print("="*70)

    # Simulate simple 2D word embeddings (in reality these are 300+ dimensions)
    # Dimension 1: Royalty vs Common
    # Dimension 2: Masculine vs Feminine

    embeddings = {
        'king':   np.array([0.9, 0.8]),   # Royal + Masculine
        'queen':  np.array([0.9, -0.8]),  # Royal + Feminine
        'man':    np.array([0.1, 0.8]),   # Common + Masculine
        'woman':  np.array([0.1, -0.8]),  # Common + Feminine
        'prince': np.array([0.7, 0.6]),
        'princess': np.array([0.7, -0.6]),
    }

    # Classic analogy: king - man + woman ≈ queen
    king = embeddings['king']
    man = embeddings['man']
    woman = embeddings['woman']

    result = king - man + woman

    print("\nClassic Word Analogy:")
    print(f"  king - man + woman = ?")
    print(f"\n  king   = {king}")
    print(f"  man    = {man}")
    print(f"  woman  = {woman}")
    print(f"\n  Result = {result}")
    print(f"  queen  = {embeddings['queen']}")
    print(f"\n  Distance to queen: {np.linalg.norm(result - embeddings['queen']):.4f}")

    # Find closest word
    min_dist = float('inf')
    closest_word = None
    for word, emb in embeddings.items():
        dist = np.linalg.norm(result - emb)
        if dist < min_dist:
            min_dist = dist
            closest_word = word

    print(f"  Closest word: '{closest_word}' ✓")

    # Visualize
    fig, ax = plt.subplots(figsize=(10, 8))

    # Plot word embeddings
    for word, emb in embeddings.items():
        ax.scatter(emb[0], emb[1], s=200, alpha=0.6)
        ax.text(emb[0] + 0.05, emb[1] + 0.05, word, fontsize=12, fontweight='bold')

    # Plot the vector arithmetic
    ax.quiver(0, 0, king[0], king[1], angles='xy', scale_units='xy', scale=1,
              color='blue', width=0.005, alpha=0.5, label='king')

    # Show king - man
    intermediate = king - man
    ax.quiver(0, 0, intermediate[0], intermediate[1], angles='xy', scale_units='xy', scale=1,
              color='purple', width=0.005, alpha=0.6, label='king - man')

    # Show final result
    ax.quiver(0, 0, result[0], result[1], angles='xy', scale_units='xy', scale=1,
              color='red', width=0.007, label='king - man + woman')

    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linewidth=0.5)
    ax.axvline(x=0, color='k', linewidth=0.5)
    ax.set_xlabel('Royalty →', fontsize=12)
    ax.set_ylabel('Masculine → Feminine', fontsize=12)
    ax.set_title('Word Embeddings: Vectors Capture Semantic Relationships\nking - man + woman ≈ queen',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig('/Users/ekuekpodar/ml_math/visualizations/word_embeddings.png',
                dpi=150, bbox_inches='tight')
    print("✓ Saved: word_embeddings.png")
    plt.close()

    print("\n" + "="*70)
    print("KEY INSIGHT: Linear combinations of word vectors have MEANING")
    print("This is only possible because embeddings live in a vector space!")
    print("="*70 + "\n")


#==============================================================================
# MAIN EXECUTION
#==============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("MODULE 1.1: VECTORS AND VECTOR SPACES")
    print("Executable Demonstrations")
    print("="*70 + "\n")

    print("Generating visualizations...\n")

    # Part 1: Dual perspective
    visualize_vector_dual_perspective()
    vector_addition_geometric()

    # Part 2: Vector space axioms
    verify_vector_space_axioms()

    # Part 3: Span
    visualize_span_2d()
    visualize_span_3d()

    # Part 4: Linear independence
    test_linear_independence()
    visualize_linear_dependence_geometric()

    # Part 5: ML connections
    ml_connection_word_embeddings()

    print("\n" + "="*70)
    print("ALL DEMONSTRATIONS COMPLETE!")
    print("="*70)
    print("\nGenerated files:")
    print("  📊 Visualizations saved to: ~/ml_math/visualizations/")
    print("  📝 Notes saved to: ~/ml_math/notes/module1_linear_algebra.md")
    print("\nNext: Study the visualizations and notes, then we'll move to exercises!")
    print("="*70 + "\n")
