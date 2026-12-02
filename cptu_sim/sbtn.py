"""Ábaco SBTn de Robertson: normalização (Qtn, Fr, Bq, Ic), classificação nas zonas 1–9
e as funções inversas usadas para GERAR qt, fs e u2 coerentes.

Referências
-----------
Robertson (1990) – ábaco normalizado Qt–Fr e Qt–Bq.
Robertson & Wride (1998) – Ic.
Robertson (2021/2022) via Guide to CPT (Robertson & Cabal 2022) – Kc atualizado (areia limpa equivalente).
Robertson (2009) – Qtn com expoente n variável: n = 0,381·Ic + 0,05·σ'v0/pa − 0,15 ≤ 1.
Robertson (2016) – ábaco atualizado por comportamento (7 classes, `sbt_2016`), Can. Geotech. J. 53(12).
As fronteiras das zonas 1, 8 e 9 do ábaco de 1990 em `zona_sbtn` são AJUSTES APROXIMADOS da figura
original (não publicados como equações em Robertson 2010 nem 2016) — ver README.
Robertson & Cabal (2010) – peso específico estimado pelo CPT.
"""
import numpy as np

PA = 100.0        # kPa, pressão atmosférica de referência (Robertson usa 100 kPa)
GAMMA_W = 9.81    # kN/m³

NOMES_ZONA = {
    0: "sem dado",
    1: "Fino sensível",
    2: "Orgânico (argila orgânica/turfa)",
    3: "Argila (argila a argila siltosa)",
    4: "Mistura siltosa (silte argiloso a argila siltosa)",
    5: "Mistura arenosa (areia siltosa a silte arenoso)",
    6: "Areia (limpa a siltosa)",
    7: "Areia com pedregulho a areia densa",
    8: "Areia muito rija a areia argilosa (SA/cimentada)",
    9: "Fino muito rijo (SA/cimentado)",
}
NOMES_CURTOS = {0: "-", 1: "1 fino sensível", 2: "2 orgânico", 3: "3 argila", 4: "4 mist. siltosa",
                5: "5 mist. arenosa", 6: "6 areia", 7: "7 areia densa", 8: "8 areia rija/SA",
                9: "9 fino rijo/SA"}
CORES_ZONA = {0: "#ffffff", 1: "#c0392b", 2: "#7b4f2c", 3: "#2e5aa8", 4: "#4f9bb5",
              5: "#7fbf8f", 6: "#e6c84f", 7: "#e08a2c", 8: "#9b6fb3", 9: "#5d5d5d"}

# limites de Ic entre as zonas 7|6|5|4|3|2 (Robertson 1990 / Robertson & Wride 1998)
IC_LIMITES = (1.31, 2.05, 2.60, 2.95, 3.60)
FINOS = (1, 2, 3, 4, 9)      # comportamento não drenado (rótulo: su)
GROSSOS = (5, 6, 7, 8)       # comportamento drenado (rótulo: Dr)


# ----------------------------------------------------------------------------- diretas
def expoente_n(Ic, sig_ef):
    """Robertson (2009): n = 0,381·Ic + 0,05·(σ'v0/pa) − 0,15, limitado a [0, 1]."""
    return np.clip(0.381 * np.asarray(Ic) + 0.05 * np.asarray(sig_ef) / PA - 0.15, 0.0, 1.0)


def indice_Ic(Qtn, Fr):
    """Ic = [(3,47 − log Qtn)² + (log Fr + 1,22)²]^0,5."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt((3.47 - np.log10(Qtn)) ** 2 + (np.log10(Fr) + 1.22) ** 2)


def normalizar(qt, fs, u2, sv, u0, n_iter=30):
    """Qtn, Fr (%), Bq, Ic e n a partir de qt, fs, u2 (kPa) e das tensões (kPa).

    Qtn é calculado por iteração (n depende de Ic, que depende de Qtn).
    Pontos com qt ≤ σv0, fs ≤ 0 ou σ'v0 ≤ 0 saem como NaN.
    """
    qt, fs, u2, sv, u0 = (np.asarray(x, dtype=float) for x in (qt, fs, u2, sv, u0))
    se = sv - u0
    qn = qt - sv
    ruim = (qn <= 0) | (fs <= 0) | (se <= 0) | ~np.isfinite(qt + fs + sv + u0)
    qn_ = np.where(ruim, np.nan, qn)
    se_ = np.where(ruim, np.nan, se)
    with np.errstate(divide="ignore", invalid="ignore"):
        Fr = 100.0 * np.where(ruim, np.nan, fs) / qn_
        Bq = (u2 - u0) / qn_
        n = np.ones_like(qn_)
        for _ in range(n_iter):
            Qtn = (qn_ / PA) * (PA / se_) ** n
            Ic = indice_Ic(Qtn, Fr)
            n_novo = expoente_n(Ic, se_)
            if np.nanmax(np.abs(n_novo - n), initial=0.0) < 1e-6:
                n = n_novo
                break
            n = n_novo
        Qtn = (qn_ / PA) * (PA / se_) ** n
        Ic = indice_Ic(Qtn, Fr)
    return Qtn, Fr, Bq, Ic, n


def zona_sbtn(Qtn, Fr):
    """Zona SBTn (1–9) no ábaco Qtn–Fr; 0 onde não há dado válido.

    Zonas 2–7 pelos limites de Ic (Robertson & Wride 1998). Zonas 1, 8 e 9 por ajustes aproximados
    das curvas da figura de Robertson (1990), como costumam ser implementados em software (a fonte
    dessas constantes NÃO foi localizada em Robertson 2010 nem 2016):
      zona 1: Qtn < 12·exp(−1,4·Fr)
      zona 8: 1,5% < Fr ≤ 4,5% e Qtn > 1 / [0,005(Fr−1) − 0,0003(Fr−1)² − 0,002]
      zona 9: Fr > 4,5%        e Qtn > 1 / [0,006(Fr−0,9) − 0,0004(Fr−0,9)² − 0,002]
    Para um rótulo com equações publicadas, usar `sbt_2016`.
    """
    Qtn = np.asarray(Qtn, dtype=float)
    Fr = np.asarray(Fr, dtype=float)
    Ic = indice_Ic(Qtn, Fr)
    z = np.full(Qtn.shape, 2, dtype=np.int8)
    for zona, lim in zip((7, 6, 5, 4, 3), IC_LIMITES):
        z = np.where((Ic < lim) & (z == 2) & np.isfinite(Ic), zona, z)
    # ordem: os limites crescentes garantem que cada ponto fique na 1ª zona com Ic < lim
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        z = np.where(Qtn < 12.0 * np.exp(-1.4 * Fr), 1, z)
        x8 = Fr - 1.0
        d8 = 0.005 * x8 - 0.0003 * x8 ** 2 - 0.002
        z = np.where((Fr > 1.5) & (Fr <= 4.5) & (d8 > 0) & (Qtn > 1.0 / d8), 8, z)
        x9 = Fr - 0.9
        d9 = 0.006 * x9 - 0.0004 * x9 ** 2 - 0.002
        z = np.where((Fr > 4.5) & (d9 > 0) & (Qtn > 1.0 / d9), 9, z)
    z = np.where(np.isfinite(Ic), z, 0).astype(np.int8)
    return z


NOMES_SBT2016 = {0: "sem dado", 1: "CCS argiloso-contrátil-sensível", 2: "CC argiloso-contrátil",
                 3: "CD argiloso-dilatante", 4: "TC transicional-contrátil", 5: "TD transicional-dilatante",
                 6: "SC arenoso-contrátil", 7: "SD arenoso-dilatante"}
SIGLAS_SBT2016 = {0: "-", 1: "CCS", 2: "CC", 3: "CD", 4: "TC", 5: "TD", 6: "SC", 7: "SD"}


def indice_IB(Qtn, Fr):
    """Robertson (2016), eq. 12: IB = 100(Qtn + 10)/(Qtn·Fr + 70)."""
    return 100.0 * (np.asarray(Qtn) + 10.0) / (np.asarray(Qtn) * np.asarray(Fr) + 70.0)


def indice_CD(Qtn, Fr):
    """Robertson (2016), eq. 10: CD = (Qtn − 11)(1 + 0,06·Fr)^17."""
    return (np.asarray(Qtn) - 11.0) * (1.0 + 0.06 * np.asarray(Fr)) ** 17


def sbt_2016(Qtn, Fr):
    """Classe de comportamento de Robertson (2016, Fig. 4), 1–7; 0 sem dado.

    IB > 32 arenoso, 22–32 transicional, < 22 argiloso; CD > 70 dilatante, senão contrátil;
    CCS (sensível, St > ~3,5 por St = 7,1/Fr) onde Qtn < 10 e Fr < 2% (linhas da Fig. 4).
    """
    Qtn = np.asarray(Qtn, dtype=float)
    Fr = np.asarray(Fr, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        IB = indice_IB(Qtn, Fr)
        dil = indice_CD(Qtn, Fr) > 70.0
        c = np.where(IB > 32, np.where(dil, 7, 6), np.where(IB >= 22, np.where(dil, 5, 4), np.where(dil, 3, 2)))
        c = np.where((Qtn < 10) & (Fr < 2), 1, c)
        c = np.where(np.isfinite(IB) & (Qtn > 0) & (Fr > 0), c, 0)
    return c.astype(np.int8)


def Kc(Ic):
    """Fator de areia limpa equivalente, Qtn,cs = Kc·Qtn — forma atualizada de Robertson (2021/2022),
    como no Guide to CPT (Robertson & Cabal 2022, 7ª ed.):

        Kc = 1,0                                   se Ic ≤ 1,7
        Kc ≈ 15 − 14 / [1 + (Ic/2,95)^11]          se Ic ≤ 3,0 (não estender além de 3,0)

    Acima de Ic = 3,0 (penetração não drenada) o valor fica limitado ao de Ic = 3,0.
    (Substitui a forma de Robertson & Wride 1998 usada até 01/12/2026.)
    """
    Ic = np.clip(np.asarray(Ic, dtype=float), 0, 3.0)
    k = 15.0 - 14.0 / (1.0 + (Ic / 2.95) ** 11)
    return np.where(Ic <= 1.7, 1.0, k)


def gamma_robertson_cabal(qt, fs):
    """γ (kN/m³) estimado pelo CPT (Robertson & Cabal 2010), limitado a 13–22,5."""
    with np.errstate(divide="ignore", invalid="ignore"):
        Rf = 100.0 * np.asarray(fs) / np.asarray(qt)
        g = GAMMA_W * (0.27 * np.log10(np.clip(Rf, 0.05, 20)) +
                       0.36 * np.log10(np.clip(np.asarray(qt) / PA, 0.5, 1e4)) + 1.236)
    return np.clip(np.nan_to_num(g, nan=17.0), 13.0, 22.5)


# ----------------------------------------------------------------------------- inversas
def Fr_de_Ic(Ic, Qtn):
    """Inverte Ic: dado Ic e Qtn, devolve Fr (%) no ramo log Fr > −1,22.

    Se (3,47 − log Qtn) > Ic o ponto está fora do círculo de Ic (Qtn baixo demais para esse
    Ic): devolve NaN.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.asarray(Ic) ** 2 - (3.47 - np.log10(Qtn)) ** 2
        return np.where(d >= 0, 10.0 ** (np.sqrt(np.clip(d, 0, None)) - 1.22), np.nan)


def qnet_de_Qtn(Qtn, Ic, sig_ef):
    """qt − σv0 (kPa) a partir de Qtn, com o n de Robertson (2009) para esse Ic."""
    n = expoente_n(Ic, sig_ef)
    return Qtn * PA * (np.asarray(sig_ef) / PA) ** n


def Qtn_de_qnet(qnet, Ic, sig_ef):
    n = expoente_n(Ic, sig_ef)
    return (np.asarray(qnet) / PA) * (PA / np.asarray(sig_ef)) ** n
