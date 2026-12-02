@echo off
title NoduLens - PI 6
cd /d "%~dp0"
echo Iniciando o NoduLens... o navegador vai abrir sozinho.
echo Para fechar, feche esta janela.
where python >nul 2>nul || (echo Python nao encontrado. Instale o Python 3.10+ e marque "Add to PATH". & pause & exit /b 1)
python -c "import streamlit, plotly" 2>nul || (echo Instalando dependencias, so na primeira vez... & python -m pip install -r requirements.txt)
python -m streamlit run app\app.py --server.headless false
pause
