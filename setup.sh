#!/bin/bash
# Setup script for Medicaid Provider Fraud Detection Engine
# Works on Linux and macOS

set -e

echo "=== Medicaid Provider Fraud Detection Engine Setup ==="

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $PYTHON_VERSION"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Try to install GPU dependencies if available
echo "Checking for GPU support..."
if python3 -c "import cudf" 2>/dev/null; then
    echo "GPU support available (cudf detected)"
else
    echo "GPU support not available (install cudf for GPU acceleration)"
fi

# Create data directory
mkdir -p data

echo ""
echo "=== Setup Complete ==="
echo ""
echo "Next steps:"
echo "1. Run './run.sh --download' to download required datasets"
echo "2. Run './run.sh' to execute fraud detection"
echo ""
echo "For help, run: './run.sh --help'"
