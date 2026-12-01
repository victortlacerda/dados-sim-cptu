@echo off
chcp 65001 >nul
cd /d "%~dp0"
set /p N=Quantos perfis [1000]: 
if "%N%"=="" set N=1000
python gerar_banco.py --n %N%
type saida\log_execucao.txt
pause
