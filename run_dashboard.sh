#!/usr/bin/env bash
# Launch the dashboard. Usage: ./run_dashboard.sh [port]   (default 8501)
cd "$(dirname "$0")"
exec streamlit run app.py --server.port "${1:-8501}"
