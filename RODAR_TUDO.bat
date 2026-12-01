@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === 1/4 testes fisicos ===
python -m pytest testes -q || goto erro
echo === 2/4 exemplo ===
python exemplo.py || goto erro
echo === 3/4 banco (1000 perfis) ===
python gerar_banco.py || goto erro
echo === 4/4 analises ===
python analisar.py || goto erro
type saida\log_execucao.txt
start "" "saida\figuras"
echo Pronto.
pause
exit /b 0
:erro
echo ERRO - veja a mensagem acima.
pause
exit /b 1
