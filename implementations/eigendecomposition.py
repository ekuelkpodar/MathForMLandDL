"""
Module 1.5: Eigendecomposition
Key concepts: Eigenvalues, eigenvectors, diagonalization, PCA
"""

import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)
np.random.seed(42)

def demonstrate_eigendecomposition():
    """Show eigenvalue decomposition and its meaning"""
    print("\n" + "="*70)
    print("EIGENDECOMPOSITION")
    print("="*70)

    A = np.array([[4, 2], [1, 3]])

    print(f"\nMatrix A:")
    print(A)

    # Compute eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eig(A)

    print(f"\nEigenvalues: λ = {eigenvalues}")
    print(f"\nEigenvectors (as columns):")
    print(eigenvectors)

    # Verify Av = λv
    print(f"\n" + "="*70)
    print("VERIFICATION: Av = λv")
    print("="*70)

    for i in range(len(eigenvalues)):
        v = eigenvectors[:, i]
        lam = eigenvalues[i]
        Av = A @ v
        lam_v = lam * v

        print(f"\nEigenvector {i+1}:")
        print(f"  Av    = {Av}")
        print(f"  λv    = {lam_v}")
        print(f"  Match? {np.allclose(Av, lam_v)} ✓")

def visualize_eigenvectors():
    """Visualize eigenvectors as special directions"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    A = np.array([[3, 1], [1, 3]])
    eigenvalues, eigenvectors = np.linalg.eig(A)

    # Plot eigenvectors
    for i in range(2):
        v = eigenvectors[:, i]
        lam = eigenvalues[i]

        # Original vector
        ax1.arrow(0, 0, v[0], v[1], head_width=0.1, head_length=0.1,
                 fc=f'C{i}', ec=f'C{i}', linewidth=2,
                 label=f'v{i+1} (λ={lam:.2f})')

        # Transformed vector
        Av = A @ v
        ax2.arrow(0, 0, Av[0], Av[1], head_width=0.2, head_length=0.2,
                 fc=f'C{i}', ec=f'C{i}', linewidth=2,
                 label=f'Av{i+1} = {lam:.2f}v{i+1}')

    ax1.set_title('Original Eigenvectors', fontsize=12, fontweight='bold')
    ax2.set_title('After Transformation (scaled by λ)', fontsize=12, fontweight='bold')

    for ax in [ax1, ax2]:
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='k', linewidth=0.5)
        ax.axvline(x=0, color='k', linewidth=0.5)
        ax.set_aspect('equal')
        ax.legend()

    plt.tight_layout()
    plt.savefig('/Users/ekuekpodar/ml_math/visualizations/eigenvectors.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Saved: eigenvectors.png")

def pca_example():
    """Demonstrate PCA as eigendecomposition of covariance"""
    print("\n" + "="*70)
    print("ML APPLICATION: PCA (Principal Component Analysis)")
    print("="*70)

    # Generate correlated data
    X = np.random.randn(100, 2)
    X[:, 1] = X[:, 0] + 0.5 * np.random.randn(100)  # Correlation

    # Covariance matrix
    C = np.cov(X.T)

    print(f"\nCovariance matrix:")
    print(C)

    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(C)
    idx = np.argsort(eigenvalues)[::-1]  # Sort descending
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    print(f"\nPrincipal components (eigenvectors):")
    print(eigenvectors)
    print(f"\nExplained variance (eigenvalues): {eigenvalues}")
    print(f"Variance ratios: {eigenvalues / eigenvalues.sum()}")

    print("\n✓ First PC captures direction of maximum variance!")

if __name__ == "__main__":
    demonstrate_eigendecomposition()
    visualize_eigenvectors()
    pca_example()
    print("\n✓ Module 1.5 demonstrations complete!")
