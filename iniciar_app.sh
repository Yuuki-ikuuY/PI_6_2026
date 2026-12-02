#!/usr/bin/env bash
# NoduLens: inicia o aplicativo de visualização (Linux/Mac)
cd "$(dirname "$0")"
python -c "import streamlit, plotly" 2>/dev/null || python -m pip install -r requirements.txt
python -m streamlit run app/app.py --server.headless false
