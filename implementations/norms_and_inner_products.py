"""
Module 1.2: Norms and Inner Products - Implementation
Mathematics for Machine Learning & Deep Learning

This file demonstrates:
1. Different types of norms (L1, L2, Lp, L∞)
2. Inner products and orthogonality
3. Cauchy-Schwarz inequality
4. Cosine similarity
5. Gram-Schmidt orthogonalization
6. ML connections: regularization, attention, similarity metrics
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
# PART 1: NORMS - MEASURING VECTOR SIZE
#==============================================================================

def demonstrate_norms():
    """
    Show different types of norms and their properties
    """
    print("\n" + "="*70)
    print("NORMS: MEASURING VECTOR SIZE")
    print("="*70)

    v = np.array([3, -4])

    # L1 norm (Manhattan/Taxicab)
    l1_norm = np.linalg.norm(v, ord=1)
    print(f"\nVector: v = {v}")
    print(f"\nL1 norm (Manhattan): ||v||₁ = |3| + |-4| = {l1_norm}")

    # L2 norm (Euclidean)
    l2_norm = np.linalg.norm(v, ord=2)
    print(f"L2 norm (Euclidean): ||v||₂ = √(3² + 4²) = {l2_norm}")

    # L∞ norm (Maximum)
    linf_norm = np.linalg.norm(v, ord=np.inf)
    print(f"L∞ norm (Maximum):   ||v||∞ = max(|3|, |-4|) = {linf_norm}")

    # General Lp norm
    for p in [1, 2, 3, 10]:
        lp_norm = np.linalg.norm(v, ord=p)
        print(f"L{p} norm:              ||v||_{p} = {lp_norm:.4f}")

    print("\n" + "="*70)
    print("KEY INSIGHT: As p → ∞, Lp norm → max(|vᵢ|)")
    print("="*70)


def visualize_unit_balls():
    """
    Visualize unit balls for different norms in 2D
    """
    print("\n✓ Generating visualization: unit_balls.png")

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Generate points on unit circle for each norm
    theta = np.linspace(0, 2*np.pi, 1000)

    norms = [
        (1, 'L1 (Manhattan)', axes[0, 0]),
        (2, 'L2 (Euclidean)', axes[0, 1]),
        (4, 'L4', axes[1, 0]),
        (np.inf, 'L∞ (Max)', axes[1, 1])
    ]

    for p, title, ax in norms:
        if p == np.inf:
            # L∞: Square
            x = np.array([-1, 1, 1, -1, -1])
            y = np.array([-1, -1, 1, 1, -1])
        else:
            # Compute unit ball for Lp norm
            # For Lp norm: |x|^p + |y|^p = 1
            t = np.linspace(0, 2*np.pi, 1000)
            x = np.sign(np.cos(t)) * np.abs(np.cos(t))**(2/p)
            y = np.sign(np.sin(t)) * np.abs(np.sin(t))**(2/p)

        ax.plot(x, y, 'b-', linewidth=2.5, label=f'{title} unit ball')
        ax.fill(x, y, alpha=0.2, color='blue')

        # Add example vector
        v = np.array([0.6, 0.8])
        ax.arrow(0, 0, v[0], v[1], head_width=0.08, head_length=0.08,
                fc='red', ec='red', linewidth=2, label='Example vector')

        # Grid
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='k', linewidth=0.5)
        ax.axvline(x=0, color='k', linewidth=0.5)
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect('equal')
        ax.set_title(f'{title} Norm\n{{v : ||v||_{p if p != np.inf else "∞"} = 1}}',
                    fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', fontsize=9)

    plt.tight_layout()
    plt.savefig('/Users/ekuekpodar/ml_math/visualizations/unit_balls.png',
                dpi=150, bbox_inches='tight')
    plt.close()


def norm_properties():
    """
    Demonstrate key properties of norms
    """
    print("\n" + "="*70)
    print("NORM PROPERTIES")
    print("="*70)

    v = np.array([3, 4])
    u = np.array([1, 2])
    alpha = 2.5

    print(f"\nVectors: v = {v}, u = {u}, scalar α = {alpha}")

    # Property 1: Non-negativity
    print(f"\n1. NON-NEGATIVITY: ||v|| ≥ 0")
    print(f"   ||v||₂ = {np.linalg.norm(v):.4f} ✓")

    # Property 2: Zero vector
    print(f"\n2. ZERO VECTOR: ||v|| = 0 ⟺ v = 0")
    zero = np.array([0, 0])
    print(f"   ||0||₂ = {np.linalg.norm(zero):.4f} ✓")

    # Property 3: Homogeneity
    print(f"\n3. HOMOGENEITY: ||αv|| = |α| · ||v||")
    print(f"   ||αv||₂ = {np.linalg.norm(alpha * v):.4f}")
    print(f"   |α| · ||v||₂ = {abs(alpha) * np.linalg.norm(v):.4f} ✓")

    # Property 4: Triangle inequality
    print(f"\n4. TRIANGLE INEQUALITY: ||u + v|| ≤ ||u|| + ||v||")
    print(f"   ||u + v||₂ = {np.linalg.norm(u + v):.4f}")
    print(f"   ||u||₂ + ||v||₂ = {np.linalg.norm(u) + np.linalg.norm(v):.4f}")
    print(f"   Inequality holds? {np.linalg.norm(u + v) <= np.linalg.norm(u) + np.linalg.norm(v)} ✓")


#==============================================================================
# PART 2: INNER PRODUCTS - MEASURING SIMILARITY
#==============================================================================

def demonstrate_inner_products():
    """
    Show inner product properties and geometric meaning
    """
    print("\n" + "="*70)
    print("INNER PRODUCTS: MEASURING SIMILARITY")
    print("="*70)

    v = np.array([3, 4])
    u = np.array([4, 3])

    # Standard inner product (dot product)
    inner = np.dot(v, u)
    print(f"\nVectors: v = {v}, u = {u}")
    print(f"\nInner product: ⟨v, u⟩ = v · u = {inner}")

    # Geometric interpretation
    norm_v = np.linalg.norm(v)
    norm_u = np.linalg.norm(u)
    cos_angle = inner / (norm_v * norm_u)
    angle_rad = np.arccos(cos_angle)
    angle_deg = np.degrees(angle_rad)

    print(f"\nGeometric interpretation:")
    print(f"  ⟨v, u⟩ = ||v|| · ||u|| · cos(θ)")
    print(f"  {inner} = {norm_v:.4f} × {norm_u:.4f} × {cos_angle:.4f}")
    print(f"  Angle θ = {angle_deg:.2f}°")

    # Orthogonal vectors
    print(f"\n" + "="*70)
    print("ORTHOGONALITY")
    print("="*70)

    v_orth = np.array([3, 4])
    u_orth = np.array([-4, 3])  # Perpendicular to v

    print(f"\nOrthogonal vectors: v = {v_orth}, u = {u_orth}")
    print(f"Inner product: ⟨v, u⟩ = {np.dot(v_orth, u_orth)}")
    print(f"Zero inner product ⟹ vectors are ORTHOGONAL (perpendicular)")


def cauchy_schwarz_inequality():
    """
    Demonstrate and derive Cauchy-Schwarz inequality
    """
    print("\n" + "="*70)
    print("CAUCHY-SCHWARZ INEQUALITY")
    print("="*70)

    print("\nTheorem: |⟨u, v⟩| ≤ ||u|| · ||v||")
    print("Equality holds ⟺ vectors are parallel")

    # Test cases
    test_cases = [
        (np.array([3, 4]), np.array([6, 8]), "Parallel"),
        (np.array([1, 2]), np.array([3, 1]), "Generic"),
        (np.array([1, 0]), np.array([0, 1]), "Orthogonal"),
    ]

    for v, u, description in test_cases:
        inner = abs(np.dot(v, u))
        product = np.linalg.norm(v) * np.linalg.norm(u)

        print(f"\n{description} vectors:")
        print(f"  v = {v}, u = {u}")
        print(f"  |⟨v, u⟩| = {inner:.4f}")
        print(f"  ||v|| · ||u|| = {product:.4f}")
        print(f"  Inequality holds? {inner <= product + 1e-10} ✓")
        if abs(inner - product) < 1e-10:
            print(f"  EQUALITY! Vectors are parallel")


def cosine_similarity_demo():
    """
    Demonstrate cosine similarity (ML application)
    """
    print("\n" + "="*70)
    print("COSINE SIMILARITY (ML APPLICATION)")
    print("="*70)

    print("\nCosine similarity: cos(θ) = ⟨u, v⟩ / (||u|| · ||v||)")
    print("Range: [-1, 1]")
    print("  1  = Same direction (identical)")
    print("  0  = Orthogonal (unrelated)")
    print(" -1  = Opposite direction (negatives)")

    # Document similarity example
    doc1 = np.array([3, 1, 2, 0])  # TF-IDF: [ml, deep, learning, cooking]
    doc2 = np.array([2, 2, 1, 0])  # Similar document
    doc3 = np.array([0, 0, 0, 5])  # Different topic

    def cosine_sim(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    print(f"\nDocument vectors (TF-IDF features):")
    print(f"  doc1 = {doc1} (ML article)")
    print(f"  doc2 = {doc2} (ML article)")
    print(f"  doc3 = {doc3} (Cooking article)")

    print(f"\nSimilarities:")
    print(f"  cos_sim(doc1, doc2) = {cosine_sim(doc1, doc2):.4f} (high similarity)")
    print(f"  cos_sim(doc1, doc3) = {cosine_sim(doc1, doc3):.4f} (no similarity)")
    print(f"  cos_sim(doc2, doc3) = {cosine_sim(doc2, doc3):.4f} (no similarity)")


#==============================================================================
# PART 3: GRAM-SCHMIDT ORTHOGONALIZATION
#==============================================================================

def gram_schmidt_process():
    """
    Implement and visualize Gram-Schmidt orthogonalization
    """
    print("\n" + "="*70)
    print("GRAM-SCHMIDT ORTHOGONALIZATION")
    print("="*70)

    print("\nAlgorithm: Convert linearly independent vectors")
    print("into orthonormal vectors that span same space")

    # Input vectors
    v1 = np.array([3, 1])
    v2 = np.array([2, 2])

    print(f"\nInput vectors:")
    print(f"  v1 = {v1}")
    print(f"  v2 = {v2}")
    print(f"  Inner product: ⟨v1, v2⟩ = {np.dot(v1, v2)} (not orthogonal)")

    # Step 1: Normalize v1
    u1 = v1 / np.linalg.norm(v1)
    print(f"\nStep 1: Normalize v1")
    print(f"  u1 = v1 / ||v1|| = {u1}")
    print(f"  ||u1|| = {np.linalg.norm(u1):.4f} ✓")

    # Step 2: Remove component of v2 parallel to u1
    proj_v2_u1 = np.dot(v2, u1) * u1
    w2 = v2 - proj_v2_u1
    print(f"\nStep 2: Remove v2's component parallel to u1")
    print(f"  projection = ⟨v2, u1⟩ · u1 = {proj_v2_u1}")
    print(f"  w2 = v2 - projection = {w2}")
    print(f"  ⟨w2, u1⟩ = {np.dot(w2, u1):.10f} ≈ 0 ✓")

    # Step 3: Normalize w2
    u2 = w2 / np.linalg.norm(w2)
    print(f"\nStep 3: Normalize w2")
    print(f"  u2 = w2 / ||w2|| = {u2}")
    print(f"  ||u2|| = {np.linalg.norm(u2):.4f} ✓")

    # Verify orthonormality
    print(f"\n" + "="*70)
    print("VERIFICATION")
    print("="*70)
    print(f"⟨u1, u2⟩ = {np.dot(u1, u2):.10f} ≈ 0 (orthogonal) ✓")
    print(f"||u1|| = {np.linalg.norm(u1):.10f} (unit length) ✓")
    print(f"||u2|| = {np.linalg.norm(u2):.10f} (unit length) ✓")

    # Visualize
    visualize_gram_schmidt(v1, v2, u1, u2, proj_v2_u1, w2)


def visualize_gram_schmidt(v1, v2, u1, u2, proj, w2):
    """
    Visualize the Gram-Schmidt process
    """
    print("\n✓ Generating visualization: gram_schmidt.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # LEFT: Before orthogonalization
    ax1.quiver(0, 0, v1[0], v1[1], angles='xy', scale_units='xy', scale=1,
              color='blue', width=0.01, label='v₁', zorder=5)
    ax1.quiver(0, 0, v2[0], v2[1], angles='xy', scale_units='xy', scale=1,
              color='red', width=0.01, label='v₂', zorder=5)

    # Show projection
    ax1.quiver(0, 0, proj[0], proj[1], angles='xy', scale_units='xy', scale=1,
              color='purple', width=0.008, linestyle='--', alpha=0.7,
              label='proj(v₂ onto v₁)', zorder=3)

    # Show w2 (orthogonal component)
    ax1.quiver(proj[0], proj[1], w2[0], w2[1], angles='xy', scale_units='xy', scale=1,
              color='green', width=0.008, alpha=0.7, label='w₂ (orthogonal part)', zorder=4)

    ax1.set_xlim(-0.5, 4)
    ax1.set_ylim(-0.5, 3)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='k', linewidth=0.5)
    ax1.axvline(x=0, color='k', linewidth=0.5)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.set_title('Before: Original vectors v₁, v₂\n(not orthogonal)',
                 fontsize=12, fontweight='bold')

    # RIGHT: After orthonormalization
    ax2.quiver(0, 0, u1[0], u1[1], angles='xy', scale_units='xy', scale=1,
              color='blue', width=0.01, label='u₁ (normalized v₁)', zorder=5)
    ax2.quiver(0, 0, u2[0], u2[1], angles='xy', scale_units='xy', scale=1,
              color='red', width=0.01, label='u₂ (orthogonalized & normalized)', zorder=5)

    # Draw unit circle
    circle = plt.Circle((0, 0), 1, fill=False, color='gray', linestyle='--', alpha=0.5)
    ax2.add_patch(circle)

    # Show orthogonality
    ax2.plot([0, u1[0]], [0, u1[1]], 'b-', linewidth=1.5)
    ax2.plot([0, u2[0]], [0, u2[1]], 'r-', linewidth=1.5)

    # Right angle indicator
    scale = 0.15
    corner = np.array([u1[0], u1[1]]) * scale + np.array([u2[0], u2[1]]) * scale
    ax2.plot([u1[0]*scale, corner[0], u2[0]*scale],
            [u1[1]*scale, corner[1], u2[1]*scale], 'k-', linewidth=1)

    ax2.set_xlim(-0.5, 1.5)
    ax2.set_ylim(-0.5, 1.5)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='k', linewidth=0.5)
    ax2.axvline(x=0, color='k', linewidth=0.5)
    ax2.legend(loc='upper left', fontsize=10)
    ax2.set_title('After: Orthonormal vectors u₁, u₂\n⟨u₁, u₂⟩ = 0, ||u₁|| = ||u₂|| = 1',
                 fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig('/Users/ekuekpodar/ml_math/visualizations/gram_schmidt.png',
                dpi=150, bbox_inches='tight')
    plt.close()


#==============================================================================
# PART 4: ML CONNECTIONS
#==============================================================================

def regularization_connection():
    """
    Show connection between norms and regularization
    """
    print("\n" + "="*70)
    print("ML CONNECTION: REGULARIZATION")
    print("="*70)

    print("\nRegularization adds penalty to loss function:")
    print("  Loss_total = Loss_data + λ · ||w||")

    print("\nL1 Regularization (Lasso):")
    print("  Loss = MSE + λ · ||w||₁")
    print("  Encourages SPARSITY (many weights → 0)")
    print("  Feature selection built-in")

    print("\nL2 Regularization (Ridge / Weight Decay):")
    print("  Loss = MSE + λ · ||w||₂²")
    print("  Encourages small weights")
    print("  Equivalent to Gaussian prior on weights")

    # Demonstrate sparsity
    np.random.seed(42)
    w_no_reg = np.random.randn(10)
    w_l1 = w_no_reg.copy()
    w_l1[np.abs(w_l1) < 0.5] = 0  # L1 effect: thresholding
    w_l2 = w_no_reg * 0.3  # L2 effect: shrinkage

    print(f"\nExample weights (10 features):")
    print(f"  No regularization: {w_no_reg}")
    print(f"  L1 regularization: {w_l1}")
    print(f"  L2 regularization: {w_l2}")

    print(f"\nSparsity (# of zeros):")
    print(f"  No reg: {np.sum(w_no_reg == 0)}/10")
    print(f"  L1 reg: {np.sum(w_l1 == 0)}/10 ✓ Sparse!")
    print(f"  L2 reg: {np.sum(w_l2 == 0)}/10")


def attention_mechanism_connection():
    """
    Show how inner products appear in attention mechanisms
    """
    print("\n" + "="*70)
    print("ML CONNECTION: ATTENTION MECHANISMS")
    print("="*70)

    print("\nScaled Dot-Product Attention:")
    print("  Attention(Q, K, V) = softmax(QK^T / √d_k) V")
    print("\nQK^T computes inner products between queries and keys")
    print("→ Measures similarity/relevance")

    # Simple example
    print("\nSimple example (3 words, 2-dim embeddings):")
    Q = np.array([[1, 0], [0, 1], [1, 1]])  # Queries
    K = np.array([[1, 0], [0, 1], [0.5, 0.5]])  # Keys

    # Compute attention scores (inner products)
    scores = Q @ K.T
    print(f"\nQuery matrix Q:")
    print(Q)
    print(f"\nKey matrix K:")
    print(K)
    print(f"\nAttention scores (QK^T):")
    print(scores)
    print("\nEach row shows how much each query 'attends to' each key")
    print("Higher inner product = more attention")


#==============================================================================
# MAIN EXECUTION
#==============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("MODULE 1.2: NORMS AND INNER PRODUCTS")
    print("Executable Demonstrations")
    print("="*70 + "\n")

    # Part 1: Norms
    demonstrate_norms()
    visualize_unit_balls()
    norm_properties()

    # Part 2: Inner Products
    demonstrate_inner_products()
    cauchy_schwarz_inequality()
    cosine_similarity_demo()

    # Part 3: Gram-Schmidt
    gram_schmidt_process()

    # Part 4: ML Connections
    regularization_connection()
    attention_mechanism_connection()

    print("\n" + "="*70)
    print("ALL DEMONSTRATIONS COMPLETE!")
    print("="*70)
    print("\nGenerated files:")
    print("  📊 Visualizations:")
    print("     - unit_balls.png (L1, L2, L4, L∞ norms)")
    print("     - gram_schmidt.png (Orthogonalization process)")
    print("\nNext: Module 1.3 - Matrices as Linear Transformations")
    print("="*70 + "\n")
