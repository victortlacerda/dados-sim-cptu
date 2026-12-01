@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Analises F1-F7 e classificador (a curva de aprendizado leva alguns minutos)...
python analisar.py
start "" "saida\figuras"
pause
