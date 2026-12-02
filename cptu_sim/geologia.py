"""Perfil "verdadeiro": camadas, parâmetros de estado e qt, fs, u2 SEM efeitos de medição.

Ideia central (inversão do ábaco SBTn)
-------------------------------------
Cada camada recebe uma zona-alvo do ábaco e duas coisas independentes:

* o TIPO de solo, representado pelo Ic-alvo (granulometria/plasticidade), e
* o ESTADO, que define a resistência normalizada Qtn:
    - finos (zonas 1, 2, 3, 4, 9):  su = S·OCR^m·σ'v0 (SHANSEP, Ladd & Foott 1974)
                                    qt − σv0 = Nkt·su
    - grossos (zonas 5, 6, 7, 8):   Qtn,cs = 305·QC·OCR^0,18·QA·Dr²  (Kulhawy & Mayne 1990)
                                    Qtn = Qtn,cs / Kc(Ic)              (Kc de Robertson 2021/2022, CPT Guide)

Com Qtn e Ic conhecidos, Fr sai invertendo a definição de Ic, e Bq sai do OCR e da drenagem
(função de Ic). Daí: fs = Fr·(qt − σv0)/100 e u2 = u0 + Bq·(qt − σv0).
Na zona 1 (fino sensível) o Fr vem da sensibilidade: Fr = 7,1/St (Robertson 2009).

A amostragem é por rejeição: os parâmetros são sorteados até que o ponto no meio da camada caia
na zona-alvo. O rótulo SBTn de cada ponto é sempre RECALCULADO pelo ábaco a partir dos valores
verdadeiros (com σv0 e u0 verdadeiros), de modo que rótulo e sinal nunca se contradizem.
"""
import numpy as np

from . import sbtn
from .sbtn import PA, GAMMA_W

# ------------------------------------------------------------------ cenários geológicos
# pesos relativos das zonas 1..9 em cada cenário
CENARIOS = {
    "costeiro_mole":        [0.12, 0.30, 0.20, 0.13, 0.10, 0.12, 0.04, 0.03, 0.03],
    "aluvial_intercalado":  [0.06, 0.15, 0.12, 0.14, 0.17, 0.18, 0.10, 0.05, 0.04],
    "sobreadensado_rigido": [0.03, 0.07, 0.08, 0.10, 0.10, 0.12, 0.10, 0.24, 0.18],
}
# faixa usual de Fr (%) por zona: evita pontos em cantos do ábaco onde solos reais quase não caem
FR_FAIXA = {1: (0.1, 1.2), 2: (3.0, 12.0), 3: (0.8, 8.0), 4: (0.8, 5.0), 5: (0.4, 4.0),
            6: (0.15, 2.5), 7: (0.08, 1.0), 8: (1.5, 4.5), 9: (4.5, 12.0)}
# Ic "típico" de cada zona, usado para dar preferência a transições graduais
IC_TIPICO = {1: 3.3, 2: 3.8, 3: 3.25, 4: 2.78, 5: 2.33, 6: 1.7, 7: 1.15, 8: 2.1, 9: 2.6}
IC_FAIXA = {2: (3.62, 4.05), 3: (2.97, 3.40), 4: (2.62, 2.93), 5: (2.07, 2.58),
            6: (1.33, 2.03), 7: (1.0, 1.29), 8: (1.85, 2.50), 9: (2.10, 3.10)}
GAMMA_FAIXA = {1: (15.0, 16.5), 2: (12.0, 14.5), 3: (15.0, 17.5), 4: (16.5, 18.5), 5: (17.5, 19.5),
               6: (18.0, 20.0), 7: (19.0, 21.0), 8: (19.5, 21.5), 9: (18.5, 21.0)}


def _peso_profundidade(zona, z):
    """Tendência geológica: orgânicos/sensíveis mais rasos, SA/cimentados mais profundos."""
    if zona in (1, 2):
        return max(0.25, 1.6 - z / 12.0)
    if zona == 8:
        return min(1.6, 0.5 + z / 15.0)
    if zona == 9:
        return max(0.4, 1.4 - z / 25.0)
    return 1.0


def _proxima_zona(rng, pesos, atual, z, proibidas=()):
    p = np.array(pesos, dtype=float)
    for i in range(9):
        zona = i + 1
        p[i] *= _peso_profundidade(zona, z)
        if atual is not None:
            if zona == atual:
                p[i] = 0.0
            else:  # 40% sem preferência + 60% preferindo vizinhos no ábaco (sequências graduais)
                p[i] *= 0.4 + 0.6 * np.exp(-abs(IC_TIPICO[zona] - IC_TIPICO[atual]) / 0.6)
        if zona in proibidas:
            p[i] = 0.0
    return int(rng.choice(9, p=p / p.sum()) + 1)


def _espessura(rng, zona, p_fina):
    if rng.random() < p_fina:
        return float(rng.uniform(0.04, 0.40)), True
    mediana = 2.0 if zona in sbtn.FINOS else 1.5
    return float(np.clip(mediana * np.exp(0.6 * rng.standard_normal()), 0.40, 8.0)), False


# ------------------------------------------------------------------ parâmetros por camada
def _sortear_parametros(rng, zona, delta_sigp):
    """Sorteia os parâmetros de estado de uma camada (sem verificar a zona)."""
    p = {"zona_alvo": zona,
         "comportamento": "fino" if zona in sbtn.FINOS else "grosso",
         "gamma": float(rng.uniform(*GAMMA_FAIXA[zona])),
         # variabilidade dentro da camada (lognormal correlacionada, AR(1))
         "cov_q": float(rng.uniform(0.04, 0.12)), "cov_f": float(rng.uniform(0.05, 0.15)),
         "ell_m": float(rng.uniform(0.2, 0.8))}
    if zona in sbtn.FINOS:
        faixa_ocr = {1: (1.0, 1.3), 2: (1.0, 1.6), 3: (1.0, 2.5), 4: (1.1, 4.0), 9: (5.0, 40.0)}[zona]
        p.update(
            S=float(rng.uniform(0.30, 0.42) if zona == 2 else
                    rng.uniform(0.24, 0.40) if zona == 4 else rng.uniform(0.18, 0.30)),
            m=float(rng.uniform(0.75, 0.88)),
            OCR_base=float(np.exp(rng.uniform(*np.log(faixa_ocr)))),
            delta_sigp=float(0.0 if zona == 9 else delta_sigp * (0.3 if zona == 1 else 1.0)),
            Nkt=float(np.clip(rng.normal(12.0 if zona == 1 else 14.0, 2.5), 8.0, 20.0)),
            Bq_nc=float(rng.uniform(0.70, 1.00) if zona == 1 else
                        rng.uniform(0.25, 0.55) if zona == 2 else rng.uniform(0.50, 0.80)),
            b_ocr=float(rng.uniform(0.35, 0.50)),
            Bq_dren=float(rng.uniform(-0.0015, 0.001)))
        if zona == 1:
            p["St"] = float(np.exp(rng.uniform(np.log(6.0), np.log(25.0))))
            p["Ic_alvo"] = np.nan
        else:
            p["St"] = np.nan
            p["Ic_alvo"] = float(rng.uniform(*IC_FAIXA[zona]))
    else:
        faixa_dr = {5: (0.30, 0.70), 6: (0.25, 0.90), 7: (0.65, 1.00), 8: (0.65, 1.00)}[zona]
        Dr = float(rng.uniform(*faixa_dr))
        p.update(
            Dr=Dr,
            QC=float(rng.uniform(0.91, 1.09)),           # compressibilidade (Kulhawy & Mayne)
            OCR=float(rng.uniform(3.0, 15.0) if zona == 8 else np.exp(rng.uniform(0, np.log(2.0)))),
            QA=float(rng.uniform(1.0, 1.25)),             # envelhecimento
            cimentacao=float(rng.uniform(1.0, 1.5) if zona == 8 else 1.0),
            Ic_alvo=float(rng.uniform(*IC_FAIXA[zona])),
            # Bq se a camada se comportasse não drenada (só pesa em Ic > 2,2: drenagem parcial)
            Bq_nc=float(0.40 * (1 - Dr) - 0.10 * Dr), b_ocr=0.40,
            Bq_dren=float(rng.uniform(-0.0015, 0.001)))
    return p


def _estado_pontos(p, sv, se):
    """qt − σv0, Fr, Bq, OCR, su, Dr de uma camada nos pontos com tensões (sv, se), SEM variabilidade."""
    se = np.maximum(se, 1.0)
    if p["comportamento"] == "fino":
        OCR = np.minimum((se * p["OCR_base"] + p["delta_sigp"]) / se, 200.0)
        su = p["S"] * OCR ** p["m"] * se
        qnet = p["Nkt"] * su
        if p["zona_alvo"] == 1:
            Fr = np.full_like(se, 7.1 / p["St"])
            Ic = None
        else:
            Ic = np.full_like(se, p["Ic_alvo"])
        Dr = np.full_like(se, np.nan)
    else:
        OCR = np.full_like(se, p["OCR"])
        Ic = np.full_like(se, p["Ic_alvo"])
        Qtn_cs = 305.0 * p["QC"] * p["OCR"] ** 0.18 * p["QA"] * p["Dr"] ** 2 * p["cimentacao"]
        Qtn = Qtn_cs / sbtn.Kc(Ic)
        qnet = sbtn.qnet_de_Qtn(Qtn, Ic, se)
        su = np.full_like(se, np.nan)
        Dr = np.full_like(se, p["Dr"])
    if Ic is not None:
        # Fr pela inversão de Ic; o n depende de Ic, então Qtn é recalculado com esse n
        Qtn = sbtn.Qtn_de_qnet(qnet, Ic, se)
        # se Qtn ficou baixo demais para esse Ic (fora do círculo), o Ic sobe até caber
        Ic = np.maximum(Ic, np.abs(3.47 - np.log10(Qtn)) + 0.03)
        Qtn = sbtn.Qtn_de_qnet(qnet, Ic, se)
        Fr = sbtn.Fr_de_Ic(Ic, Qtn)
    else:
        Qtn = sbtn.Qtn_de_qnet(qnet, np.full_like(se, 3.3), se)
        Ic = sbtn.indice_Ic(Qtn, Fr)
    # poropressão: Bq "não drenado" cai com o OCR; a drenagem cresce quando Ic diminui
    Bq_u = p["Bq_nc"] - p["b_ocr"] * np.log10(OCR)
    fd = np.clip((Ic - 2.2) / 0.7, 0.0, 1.0)
    Bq = fd * Bq_u + (1.0 - fd) * p["Bq_dren"]
    return dict(qnet=qnet, Fr=Fr, Bq=Bq, OCR=OCR, su=su, Dr=Dr, Ic=Ic, Qtn=Qtn)


def _ar1(rng, n, dz, ell):
    """Campo gaussiano N(0,1) com correlação exponencial (comprimento ell, em m)."""
    phi = np.exp(-dz / ell)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    s = np.sqrt(1 - phi ** 2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + s * e[i]
    return x


# ------------------------------------------------------------------ perfil completo
def sortear_camadas(rng, z_max, zw, cenario, delta_sigp, p_fina=0.22, max_tent=80):
    """Camadas de cima para baixo, cada uma aceita só se o meio da camada cair na zona-alvo.

    Devolve lista de dicts com topo, base, espessura, fina, e os parâmetros.
    """
    pesos = CENARIOS[cenario]
    camadas = []
    topo, sv_topo, atual = 0.0, 0.0, None
    while topo < z_max:
        proibidas = []
        while True:
            zona = _proxima_zona(rng, pesos, atual, topo, proibidas)
            h, fina = _espessura(rng, zona, p_fina)
            if not camadas:
                h = max(h, 0.3)
            zm = topo + h / 2
            aceita = None
            for _ in range(max_tent):
                p = _sortear_parametros(rng, zona, delta_sigp)
                g = p["gamma"]
                # σv0 e u0 no meio da camada (γ um pouco menor acima do NA)
                sv = sv_topo + _int_gamma(g, topo, zm, zw)
                u0 = GAMMA_W * max(zm - zw, 0.0)
                se = sv - u0
                e = _estado_pontos(p, np.array([sv]), np.array([se]))
                fr_min, fr_max = FR_FAIXA[zona]
                if not np.isfinite(e["Fr"][0]) or not fr_min <= e["Fr"][0] <= fr_max:
                    continue
                qt = e["qnet"][0] + sv
                fs_m = e["Fr"][0] / 100 * e["qnet"][0]
                # limites de plausibilidade (faixa usual de campo): qt ≤ 50 MPa, fs ≤ 800 kPa
                if qt > 50e3 or fs_m > 800.0:
                    continue
                Qtn, Fr, _, _, _ = sbtn.normalizar(np.array([qt]), np.array([fs_m]),
                                                   np.array([u0]), np.array([sv]), np.array([u0]))
                if sbtn.zona_sbtn(Qtn, Fr)[0] == zona:
                    aceita = p
                    break
            if aceita is not None:
                break
            proibidas.append(zona)   # zona impossível nesta profundidade: tenta outra
            if len(proibidas) >= 8:
                proibidas = []
        aceita.update(topo=topo, base=topo + h, espessura=h, fina=fina)
        camadas.append(aceita)
        sv_topo += _int_gamma(aceita["gamma"], topo, topo + h, zw)
        topo += h
        atual = zona
    return camadas


def _int_gamma(g, z1, z2, zw):
    """∫ γ dz entre z1 e z2, com γ − 1,5 kN/m³ acima do NA (solo não saturado)."""
    acima = max(0.0, min(z2, zw) - z1)
    abaixo = (z2 - z1) - acima
    return (g - 1.5) * acima + g * abaixo


def perfil_verdadeiro(rng, camadas, z, zw):
    """qt, fs, u2 e rótulos verdadeiros em cada profundidade z (m, crescente, z[0] > 0)."""
    n = len(z)
    dz = z[1] - z[0]
    idc = np.searchsorted([c["base"] for c in camadas], z, side="right")
    idc = np.minimum(idc, len(camadas) - 1)
    gam = np.array([camadas[i]["gamma"] for i in idc])
    gam_ef = np.where(z <= zw, gam - 1.5, gam)
    sv = np.cumsum(np.concatenate([[z[0]], np.diff(z)]) * gam_ef)   # σv0 = ∫ γ dz
    u0 = GAMMA_W * np.maximum(z - zw, 0.0)
    se = sv - u0

    out = {k: np.full(n, np.nan) for k in ("qnet", "Fr", "Bq", "OCR", "su", "Dr", "St")}
    for i, c in enumerate(camadas):
        m = idc == i
        if not m.any():
            continue
        e = _estado_pontos(c, sv[m], se[m])
        k = int(m.sum())
        eq = np.exp(c["cov_q"] * _ar1(rng, k, dz, c["ell_m"]) - c["cov_q"] ** 2 / 2)
        ef = np.exp(c["cov_f"] * _ar1(rng, k, dz, c["ell_m"]) - c["cov_f"] ** 2 / 2)
        out["qnet"][m] = e["qnet"] * eq
        out["Fr"][m] = np.clip(e["Fr"] * ef, 0.05, 15.0)
        out["Bq"][m] = e["Bq"]
        out["OCR"][m] = e["OCR"]
        if c["comportamento"] == "fino":
            out["su"][m] = out["qnet"][m] / c["Nkt"]
            out["St"][m] = np.clip(7.1 / out["Fr"][m], 1.0, 100.0)  # Robertson (2009)
        else:
            out["Dr"][m] = np.clip(e["Dr"] * np.sqrt(eq), 0.05, 1.0)

    qt = out["qnet"] + sv
    fs = out["Fr"] / 100.0 * out["qnet"]
    u2 = np.where(z > zw, u0 + out["Bq"] * out["qnet"], 0.0)
    u2 = np.maximum(u2, -90.0)                   # cavitação (pressão absoluta ≥ ~0)
    Qtn, Fr, Bq, Ic, _ = sbtn.normalizar(qt, fs, u2, sv, u0)
    zona = sbtn.zona_sbtn(Qtn, Fr)
    return dict(z=z, sv=sv, u0=u0, qt=qt, fs=fs, u2=u2, Qtn=Qtn, Fr=Fr, Bq=Bq, Ic=Ic, sbtn=zona,
                sbt2016=sbtn.sbt_2016(Qtn, Fr),
                zona_camada=np.array([camadas[i]["zona_alvo"] for i in idc], dtype=np.int8),
                id_camada=idc.astype(np.int16), gamma=gam,
                su=out["su"], OCR=out["OCR"], Dr=out["Dr"], St=out["St"])
