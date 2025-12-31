"""
Mathematics for ML/DL - Web Application
Interactive learning platform for mathematical foundations
"""

from flask import Flask, render_template, jsonify, request, send_from_directory
import markdown
import os
import subprocess
import json
from pathlib import Path
import io
import sys

app = Flask(__name__)
app.config['SECRET_KEY'] = 'ml-math-learning-2025'

BASE_DIR = Path(__file__).parent

# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    """Main landing page"""
    return render_template('index.html')

@app.route('/modules')
def modules():
    """List all available modules"""
    modules_data = get_modules_structure()
    return render_template('modules.html', modules=modules_data)

@app.route('/module/<module_id>')
def module_view(module_id):
    """View a specific module"""
    module_data = get_module_content(module_id)
    return render_template('module.html', module=module_data)

@app.route('/visualizations')
def visualizations():
    """Gallery of all visualizations"""
    viz_files = list((BASE_DIR / 'visualizations').glob('*.png'))
    viz_data = [
        {
            'filename': f.name,
            'title': f.stem.replace('_', ' ').title(),
            'path': f'visualizations/{f.name}'
        }
        for f in sorted(viz_files)
    ]
    return render_template('visualizations.html', visualizations=viz_data)

@app.route('/exercises')
def exercises():
    """List all exercises"""
    exercise_files = list((BASE_DIR / 'exercises').glob('*.py'))
    exercises_data = [
        {
            'filename': f.name,
            'title': f.stem.replace('_', ' ').title(),
            'module': f.stem.split('_')[0] if '_' in f.stem else 'General'
        }
        for f in sorted(exercise_files)
    ]
    return render_template('exercises.html', exercises=exercises_data)

@app.route('/exercise/<filename>')
def exercise_view(filename):
    """View specific exercise"""
    exercise_path = BASE_DIR / 'exercises' / filename
    solution_path = BASE_DIR / 'solutions' / filename.replace('ex', 'sol')

    with open(exercise_path, 'r') as f:
        exercise_code = f.read()

    solution_code = ''
    if solution_path.exists():
        with open(solution_path, 'r') as f:
            solution_code = f.read()

    return render_template('exercise.html',
                         filename=filename,
                         exercise_code=exercise_code,
                         solution_code=solution_code)

@app.route('/playground')
def playground():
    """Interactive code playground"""
    return render_template('playground.html')

@app.route('/progress')
def progress():
    """Learning progress tracker"""
    progress_file = BASE_DIR / 'notes' / 'progress.md'
    with open(progress_file, 'r') as f:
        progress_md = f.read()

    progress_html = markdown.markdown(progress_md, extensions=['extra', 'codehilite'])
    return render_template('progress.html', progress_html=progress_html)

@app.route('/quick-reference')
def quick_reference():
    """Quick reference cheat sheet"""
    ref_file = BASE_DIR / 'notes' / 'quick_reference.md'
    with open(ref_file, 'r') as f:
        ref_md = f.read()

    ref_html = markdown.markdown(ref_md, extensions=['extra', 'codehilite', 'tables'])
    return render_template('quick_reference.html', ref_html=ref_html)

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/api/execute', methods=['POST'])
def execute_code():
    """Execute Python code and return output"""
    data = request.json
    code = data.get('code', '')

    # Security: Basic sandboxing
    if any(dangerous in code for dangerous in ['import os', 'import subprocess', 'open(', 'exec(', 'eval(']):
        return jsonify({
            'success': False,
            'error': 'Code contains potentially dangerous operations'
        })

    try:
        # Capture stdout
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()

        # Execute code
        exec_globals = {
            'np': __import__('numpy'),
            'plt': __import__('matplotlib.pyplot'),
            'pd': __import__('pandas') if _module_available('pandas') else None,
        }
        exec(code, exec_globals)

        # Get output
        output = sys.stdout.getvalue()
        sys.stdout = old_stdout

        return jsonify({
            'success': True,
            'output': output
        })

    except Exception as e:
        sys.stdout = old_stdout
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/api/modules')
def api_modules():
    """Get modules data as JSON"""
    return jsonify(get_modules_structure())

@app.route('/api/stats')
def api_stats():
    """Get learning statistics"""
    stats = {
        'total_modules': 7,
        'completed_modules': 1,
        'total_exercises': len(list((BASE_DIR / 'exercises').glob('*.py'))),
        'total_visualizations': len(list((BASE_DIR / 'visualizations').glob('*.png'))),
        'total_notes': len(list((BASE_DIR / 'notes').glob('*.md'))),
        'lines_of_code': count_lines_of_code()
    }
    return jsonify(stats)

# ============================================================================
# STATIC FILES
# ============================================================================

@app.route('/visualizations/<path:filename>')
def serve_visualization(filename):
    """Serve visualization images"""
    return send_from_directory(BASE_DIR / 'visualizations', filename)

@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files"""
    return send_from_directory(BASE_DIR / 'static', filename)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_modules_structure():
    """Get curriculum structure"""
    return {
        'Module 1: Linear Algebra': {
            'status': 'in_progress',
            'sections': [
                {'id': '1.1', 'title': 'Vectors and Vector Spaces', 'status': 'completed'},
                {'id': '1.2', 'title': 'Norms and Inner Products', 'status': 'pending'},
                {'id': '1.3', 'title': 'Matrices as Linear Transformations', 'status': 'pending'},
                {'id': '1.4', 'title': 'Fundamental Subspaces', 'status': 'pending'},
                {'id': '1.5', 'title': 'Eigendecomposition', 'status': 'pending'},
                {'id': '1.6', 'title': 'SVD', 'status': 'pending'},
                {'id': '1.7', 'title': 'Numerical Stability', 'status': 'pending'},
            ]
        },
        'Module 2: Calculus for Optimization': {
            'status': 'pending',
            'sections': [
                {'id': '2.1', 'title': 'Single-Variable Review', 'status': 'pending'},
                {'id': '2.2', 'title': 'Multivariable Calculus', 'status': 'pending'},
                {'id': '2.3', 'title': 'Gradient Descent', 'status': 'pending'},
                {'id': '2.4', 'title': 'Chain Rule (Backprop)', 'status': 'pending'},
            ]
        },
        'Module 3: Probability Theory': {
            'status': 'pending',
            'sections': [
                {'id': '3.1', 'title': 'Foundations', 'status': 'pending'},
                {'id': '3.2', 'title': 'Key Distributions', 'status': 'pending'},
                {'id': '3.3', 'title': 'Multivariate Gaussian', 'status': 'pending'},
            ]
        },
        'Module 4: Statistics & Estimation': {
            'status': 'pending',
            'sections': [
                {'id': '4.1', 'title': 'MLE', 'status': 'pending'},
                {'id': '4.2', 'title': 'Bayesian Inference', 'status': 'pending'},
                {'id': '4.3', 'title': 'Bias-Variance', 'status': 'pending'},
            ]
        }
    }

def get_module_content(module_id):
    """Get content for a specific module"""
    # Map module IDs to markdown files
    module_files = {
        '1.1': 'notes/module1_1_vectors_spaces.md',
        '1.2': 'notes/module1_2_norms_inner_products.md',
        '1.3': 'notes/module1_3_matrices_transformations.md',
        '1.4': 'notes/module1_4_fundamental_subspaces.md',
        '1.5': 'notes/module1_5_eigendecomposition.md',
        '1.6': 'notes/module1_6_svd.md',
        '1.7': 'notes/module1_7_numerical_stability.md',
    }

    module_titles = {
        '1.1': 'Module 1.1: Vectors and Vector Spaces',
        '1.2': 'Module 1.2: Norms and Inner Products',
        '1.3': 'Module 1.3: Matrices as Linear Transformations',
        '1.4': 'Module 1.4: Fundamental Subspaces',
        '1.5': 'Module 1.5: Eigendecomposition',
        '1.6': 'Module 1.6: Singular Value Decomposition',
        '1.7': 'Module 1.7: Numerical Stability',
    }

    if module_id in module_files:
        file_path = BASE_DIR / module_files[module_id]
        if file_path.exists():
            with open(file_path, 'r') as f:
                content_md = f.read()
            content_html = markdown.markdown(content_md, extensions=['extra', 'codehilite', 'tables', 'fenced_code'])
            return {
                'id': module_id,
                'title': module_titles.get(module_id, f'Module {module_id}'),
                'content': content_html
            }

    return {
        'id': module_id,
        'title': module_titles.get(module_id, f'Module {module_id}'),
        'content': '<p>Content coming soon...</p>'
    }

def count_lines_of_code():
    """Count total lines of Python code"""
    total = 0
    for py_file in (BASE_DIR / 'implementations').glob('*.py'):
        with open(py_file, 'r') as f:
            total += len(f.readlines())
    for py_file in (BASE_DIR / 'exercises').glob('*.py'):
        with open(py_file, 'r') as f:
            total += len(f.readlines())
    for py_file in (BASE_DIR / 'solutions').glob('*.py'):
        with open(py_file, 'r') as f:
            total += len(f.readlines())
    return total

def _module_available(module_name):
    """Check if a module is available"""
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False

# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("="*70)
    print("Mathematics for ML/DL - Web Application")
    print("="*70)
    print("\n🚀 Starting server...")
    print(f"📁 Base directory: {BASE_DIR}")
    print(f"\n🌐 Open your browser and navigate to:")
    print(f"   http://localhost:5000")
    print("\n⌨️  Press Ctrl+C to stop the server")
    print("="*70 + "\n")

    app.run(debug=True, host='0.0.0.0', port=5000)
