#!/bin/bash
# Run script for Medicaid Provider Fraud Detection Engine

set -e

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Run the main script
python3 src/main.py "$@"
