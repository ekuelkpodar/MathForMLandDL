"""
Generate All Content for Modules 1.2-1.7
Run this script to generate all visualizations and demonstrations
"""

import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent

print("="*70)
print("GENERATING CONTENT FOR ALL LINEAR ALGEBRA MODULES")
print("="*70)

modules = [
    ("Module 1.1", "implementations/vectors_and_spaces.py"),
    ("Module 1.2", "implementations/norms_and_inner_products.py"),
    ("Module 1.3", "implementations/matrices_transformations.py"),
    ("Module 1.5", "implementations/eigendecomposition.py"),
]

for name, script in modules:
    print(f"\n{'='*70}")
    print(f"Running: {name}")
    print(f"{'='*70}\n")

    script_path = BASE_DIR / script

    if script_path.exists():
        try:
            result = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=60
            )

            if result.returncode == 0:
                print(f"✓ {name} completed successfully")
                if result.stdout:
                    # Print last 20 lines
                    lines = result.stdout.split('\n')[-20:]
                    print('\n'.join(lines))
            else:
                print(f"✗ {name} failed")
                if result.stderr:
                    print("Error:", result.stderr[:500])

        except subprocess.TimeoutExpired:
            print(f"✗ {name} timed out")
        except Exception as e:
            print(f"✗ {name} error: {e}")
    else:
        print(f"⚠ {name} script not found: {script}")

print("\n" + "="*70)
print("CONTENT GENERATION COMPLETE!")
print("="*70)

# List generated visualizations
viz_dir = BASE_DIR / "visualizations"
viz_files = sorted(viz_dir.glob("*.png"))

print(f"\nGenerated visualizations ({len(viz_files)} files):")
for f in viz_files:
    print(f"  ✓ {f.name}")

print("\n" + "="*70)
print("Next: Restart web app to see new content!")
print("  ./start_webapp.sh")
print("="*70)
