"""
Module 1.3: Matrices as Linear Transformations
Key concepts: Matrix operations, transformations, determinants, inverse
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

np.set_printoptions(precision=4, suppress=True)
np.random.seed(42)

def visualize_matrix_transformation():
    """Visualize how a 2x2 matrix transforms the unit square"""
    print("\n" + "="*70)
    print("MATRICES AS LINEAR TRANSFORMATIONS")
    print("="*70)

    # Original unit square
    square = np.array([[0, 1, 1, 0, 0],
                       [0, 0, 1, 1, 0]])

    # Different transformation matrices
    transformations = {
        'Rotation (45°)': np.array([[np.cos(np.pi/4), -np.sin(np.pi/4)],
                                     [np.sin(np.pi/4), np.cos(np.pi/4)]]),
        'Scaling': np.array([[2, 0], [0, 0.5]]),
        'Shear': np.array([[1, 0.5], [0, 1]]),
        'Reflection': np.array([[1, 0], [0, -1]])
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    for ax, (name, A) in zip(axes.flatten(), transformations.items()):
        # Apply transformation
        transformed = A @ square

        # Plot original and transformed
        ax.plot(square[0], square[1], 'b-', linewidth=2, label='Original', alpha=0.5)
        ax.fill(square[0], square[1], alpha=0.2, color='blue')
        ax.plot(transformed[0], transformed[1], 'r-', linewidth=2, label='Transformed')
        ax.fill(transformed[0], transformed[1], alpha=0.2, color='red')

        # Show transformation matrix
        det = np.linalg.det(A)
        ax.set_title(f'{name}\ndet(A) = {det:.2f}\nArea scaling = {abs(det):.2f}',
                    fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        ax.legend()
        ax.set_xlim(-1.5, 2.5)
        ax.set_ylim(-1.5, 2.5)

    plt.tight_layout()
    plt.savefig('/Users/ekuekpodar/ml_math/visualizations/matrix_transformations.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Saved: matrix_transformations.png")

def demonstrate_determinant():
    """Show geometric meaning of determinant"""
    print("\n" + "="*70)
    print("DETERMINANT = SIGNED VOLUME SCALING")
    print("="*70)

    A = np.array([[2, 0], [0, 3]])
    det = np.linalg.det(A)

    print(f"\nMatrix A:")
    print(A)
    print(f"\ndet(A) = {det}")
    print(f"Area of unit square after transformation = {abs(det)}")
    print(f"\nIf det = 0: Matrix is singular (collapses space)")
    print(f"If det < 0: Orientation reversal")
    print(f"If det > 0: Preserves orientation")

if __name__ == "__main__":
    visualize_matrix_transformation()
    demonstrate_determinant()
    print("\n✓ Module 1.3 demonstrations complete!")
