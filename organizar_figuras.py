"""Copia as figuras geradas pelos scripts para figuras/ com a numeração do artigo."""
import os, shutil

AQUI = os.path.dirname(os.path.abspath(__file__))
MAPA = [
    ('saida/exemplo_perfil.png', 'Fig01_exemplo_perfil.png'),
    ('saida/figuras/F1_abaco_sbtn.png', 'Fig02_abaco_sbtn.png'),
    ('saida/figuras/F3_camada_fina.png', 'Fig03_camada_fina.png'),
    ('saida/figuras/F4_confusao.png', 'Fig04_confusao.png'),
    ('saida/figuras/F5_acerto_espessura.png', 'Fig05_acerto_espessura.png'),
    ('saida/figuras/F6_parametros.png', 'Fig06_parametros.png'),
    ('saida/figuras/F4b_confusao_sbt2016.png', 'Fig07_confusao_sbt2016.png'),
    ('saida/figuras/F2_distribuicao.png', 'Fig08_distribuicao.png'),
    ('saida/figuras/F7_curva_aprendizado.png', 'Fig09_curva_aprendizado.png'),
]

for src, nome in MAPA:
    s = os.path.join(AQUI, *src.split('/'))
    if os.path.exists(s):
        shutil.copy2(s, os.path.join(AQUI, 'figuras', nome))
        print('ok ', nome)
    else:
        print('falta', src)
