#!/bin/bash

# ============================================================================
# Mathematics for ML/DL - Web Application Launcher
# ============================================================================

echo "========================================================================"
echo "  Mathematics for Machine Learning & Deep Learning"
echo "  Interactive Web Application"
echo "========================================================================"
echo ""

# Check if Python 3 is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Error: Python 3 is not installed"
    exit 1
fi

# Check if required packages are installed
echo "📦 Checking dependencies..."
python3 -c "import flask" 2>/dev/null || {
    echo "⚠️  Flask not installed. Installing..."
    pip3 install flask flask-cors markdown pygments --break-system-packages -q
}

echo "✅ All dependencies installed"
echo ""

# Navigate to ml_math directory
cd ~/ml_math || exit 1

echo "🚀 Starting web server..."
echo "📁 Directory: $(pwd)"
echo ""
echo "🌐 Application will be available at:"
echo "   👉 http://localhost:5000"
echo ""
echo "⌨️  Press Ctrl+C to stop the server"
echo "========================================================================"
echo ""

# Start the Flask application
python3 app.py
