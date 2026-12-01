@echo off
chcp 65001 >nul
cd /d "%~dp0"
set /p ID=Qual perfil (numero) [3]: 
if "%ID%"=="" set ID=3
python exemplo.py --id %ID%
start "" "saida\exemplo_perfil.png"
pause
