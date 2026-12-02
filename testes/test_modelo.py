"""Verificações físicas e de consistência do gerador. Rodar: python -m pytest testes -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cptu_sim import sbtn, geologia, medicao  # noqa: E402
from cptu_sim.perfil import gerar_perfil  # noqa: E402


# 1. ábaco: pontos conhecidos
def test_zonas_pontos_conhecidos():
    Qtn = np.array([100, 3.0, 5.0, 300, 10, 40, 300, 80])
    Fr = np.array([0.5, 3.0, 0.3, 0.2, 1.0, 1.5, 3.0, 7.0])
    esperado = [6, 3, 1, 7, 4, 5, 8, 9]
    assert list(sbtn.zona_sbtn(Qtn, Fr)) == esperado


# 2. inversão Ic → Fr é exata
def test_inversao_Ic():
    rng = np.random.default_rng(0)
    Ic = rng.uniform(1.2, 3.9, 500)
    Qtn = 10 ** rng.uniform(0.3, 2.6, 500)
    Fr = sbtn.Fr_de_Ic(Ic, Qtn)
    ok = np.isfinite(Fr)
    assert ok.mean() > 0.5
    assert np.allclose(sbtn.indice_Ic(Qtn[ok], Fr[ok]), Ic[ok], atol=1e-9)


# 3. normalização iterativa recupera Qtn e Ic de um ponto gerado com n(Ic)
def test_normalizacao_ida_e_volta():
    sv, u0 = 180.0, 80.0
    se = sv - u0
    for Ic, Qtn in [(1.8, 120.0), (2.4, 40.0), (3.1, 6.0)]:
        qn = sbtn.qnet_de_Qtn(Qtn, Ic, se)
        Fr = sbtn.Fr_de_Ic(Ic, Qtn)
        q, f, _, i, _ = sbtn.normalizar(np.array([qn + sv]), np.array([Fr / 100 * qn]),
                                         np.array([u0]), np.array([sv]), np.array([u0]))
        assert abs(q[0] - Qtn) / Qtn < 1e-4 and abs(i[0] - Ic) < 1e-4


# 4. toda camada aceita cai na zona-alvo no ponto médio (sem variabilidade)
def test_camadas_na_zona_alvo():
    rng = np.random.default_rng(3)
    for cen in geologia.CENARIOS:
        cams = geologia.sortear_camadas(rng, 25.0, 1.5, cen, 30.0)
        for c in cams:
            zm = np.array([0.5 * (c["topo"] + c["base"])])
            # recalcula tensões até o meio da camada
            sv = sum(geologia._int_gamma(k["gamma"], k["topo"], min(k["base"], zm[0]), 1.5)
                     for k in cams if k["topo"] < zm[0])
            u0 = sbtn.GAMMA_W * max(zm[0] - 1.5, 0)
            e = geologia._estado_pontos(c, np.array([sv]), np.array([sv - u0]))
            q, f, _, _, _ = sbtn.normalizar(e["qnet"] + sv, e["Fr"] / 100 * e["qnet"],
                                             np.array([u0]), np.array([sv]), np.array([u0]))
            assert sbtn.zona_sbtn(q, f)[0] == c["zona_alvo"]


# 5. filtro de Boulanger & DeJong: perfil homogêneo não muda; pesos somam 1
def test_filtro_homogeneo():
    z = np.arange(1, 1001) * 0.02
    q = np.full_like(z, 5000.0)
    w, idx = medicao.pesos_bdj(z, q, 0.0357)
    assert np.allclose(w.sum(1), 1.0)
    assert np.allclose(medicao.filtrar(w, idx, q), q)


# 6. camada fina rígida em solo mole é subestimada; camada espessa é recuperada
def test_camada_fina_e_espessa():
    z = np.arange(1, 1001) * 0.02
    dc = 0.0357
    for h, limite in [(0.10, 0.6), (3.0, 0.98)]:
        q = np.where((z > 10) & (z <= 10 + h), 20000.0, 1000.0)
        qm = medicao.filtrar(*medicao.pesos_bdj(z, q, dc), q)
        centro = np.argmin(np.abs(z - (10 + h / 2)))
        if h < 1:
            assert qm[centro] < limite * 20000.0          # pico bem abaixo do verdadeiro
        else:
            assert qm[centro] > limite * 20000.0          # meio da camada espessa ≈ verdadeiro


# 7. o termo w2 puxa a leitura para o solo mais FRACO (camada mole em rígida e rígida em mole)
def test_w2_favorece_solo_fraco():
    z = np.arange(1, 1001) * 0.02
    dc, h = 0.0357, 0.10
    m = (z > 10) & (z <= 10 + h)
    for q in (np.where(m, 20000.0, 1000.0), np.where(m, 1000.0, 20000.0)):
        com = medicao.filtrar(*medicao.pesos_bdj(z, q, dc, mq=2.0), q)[m]
        sem = medicao.filtrar(*medicao.pesos_bdj(z, q, dc, mq=0.0), q)[m]
        assert np.mean(com) < np.mean(sem)


# 8. sem ruído: qt = qc + (1 − a)·u2; reprodutibilidade pela semente
def test_qt_e_reprodutibilidade():
    p = gerar_perfil(7, 11, ruido=False)
    m, a = p["medido"], p["meta"]["a"]
    ok = np.isfinite(m["qc"])
    assert np.allclose(m["qt"][ok], m["qc"][ok] + (1 - a) * m["u2"][ok])
    p2 = gerar_perfil(7, 11)
    p3 = gerar_perfil(7, 11)
    assert np.array_equal(p2["medido"]["qc"], p3["medido"]["qc"], equal_nan=True)


# 9. sem efeito de cone nem ruído, a medição reproduz a verdade
def test_sem_efeitos_reproduz_verdade():
    p = gerar_perfil(5, 2, ruido=False, efeito_cone=False)
    ok = np.isfinite(p["medido"]["qc"])
    assert np.allclose(p["medido"]["qt"][ok], p["verdade"]["qt"][ok], rtol=1e-3)
    assert np.allclose(p["medido"]["fs"][ok], p["verdade"]["fs"][ok], rtol=1e-3)


# 10. rótulos coerentes: su só em finos, Dr só em grossos, OCR ≥ 1, valores finitos
def test_rotulos():
    for i in range(15):
        p = gerar_perfil(1, i)
        v = p["verdade"]
        fino = np.isin(v["zona_camada"], sbtn.FINOS)
        assert np.all(np.isfinite(v["su"][fino])) and np.all(np.isnan(v["su"][~fino]))
        assert np.all(np.isfinite(v["Dr"][~fino])) and np.all(np.isnan(v["Dr"][fino]))
        assert np.nanmin(v["OCR"]) >= 1.0 - 1e-9
        assert np.all(np.isfinite(v["qt"])) and np.all(v["qt"] > v["sv"])
        assert np.all(v["fs"] > 0)
        # u2 em areia limpa ~ u0 (drenado)
        areia = (v["zona_camada"] == 7) & (p["z"] > p["meta"]["zw"])
        if areia.any():
            assert np.nanmedian(np.abs(v["u2"][areia] - v["u0"][areia])) < 100.0


# 11. z'50 de B&DJ (eq. 7): solo MAIS FRACO abaixo da ponta é sentido mais longe
def test_z50_solo_fraco_sentido_longe():
    z = np.arange(1, 1001) * 0.02
    dc = 0.0357
    it = 400
    k = int(np.ceil(30 * dc / 0.02))
    j = k + int(round(8 * dc / 0.02))                 # z' ≈ +8 abaixo da ponta
    homog = np.full_like(z, 100.0)
    fraco = np.where(z > z[it] + 0.5 * dc, 1.0, 100.0)
    w_h, _ = medicao.pesos_bdj(z, homog, dc, mq=0.0)
    w_f, _ = medicao.pesos_bdj(z, fraco, dc, mq=0.0)
    # com w2 desligado, a diferença vem só do z'50: tem que ser maior com solo fraco abaixo
    assert w_f[it, j] / w_f[it, k] > 2.0 * w_h[it, j] / w_h[it, k]


# 12. classes de Robertson (2016)
def test_sbt_2016():
    Qtn = np.array([5, 5, 100, 20, 50, 20, 30])
    Fr = np.array([0.5, 4, 0.5, 0.5, 6, 2, 2])
    assert list(sbtn.sbt_2016(Qtn, Fr)) == [1, 2, 7, 6, 3, 4, 5]


# 13. Kc atualizado (Robertson 2021/2022, CPT Guide): 1 em areia limpa, contínuo em Ic = 1,7, 8 em Ic = 2,95
def test_Kc_guia():
    assert sbtn.Kc(1.5) == 1.0
    assert abs(sbtn.Kc(1.7001) - 1.0) < 0.05
    assert abs(sbtn.Kc(2.95) - 8.0) < 1e-9
    assert sbtn.Kc(3.5) == sbtn.Kc(3.0)          # não estende além de Ic = 3,0
    Ic = np.linspace(1.7, 3.0, 50)
    assert np.all(np.diff(sbtn.Kc(Ic)) > 0)
