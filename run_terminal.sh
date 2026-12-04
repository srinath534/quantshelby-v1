#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "=== QuantShelby Institutional NSE Terminal v2.0 ==="
python3 -c "import fastapi, uvicorn, curl_cffi, pandas, numpy, bs4" 2>/dev/null || pip3 install -r requirements.txt
echo "Open http://127.0.0.1:8000 in your browser."
python3 server.py
