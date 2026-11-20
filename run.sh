#!/usr/bin/env bash
set -e

echo "======================================================================"
echo "📜 PURANANURU RAG — ONE-CLICK LAUNCHER (Linux/macOS)"
echo "======================================================================"

# 1. Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed!"
    echo "👉 Install Python 3.10+ using your package manager (brew install python / apt install python3)"
    exit 1
fi

# 2. Virtual environment setup
if [ ! -f "backend/.venv/bin/python" ]; then
    echo "[1/3] Creating virtual environment..."
    python3 -m venv backend/.venv
    echo "[2/3] Installing dependencies..."
    backend/.venv/bin/pip install --upgrade pip
    backend/.venv/bin/pip install -r backend/requirements.txt
fi

# 3. Setup database & vectors
echo "[3/3] Setting up database and vectors..."
backend/.venv/bin/python setup.py

# 4. Launch app
echo "🚀 Launching application at http://127.0.0.1:7861"
backend/.venv/bin/python app.py
