"""Interpretação de rotina dos dados MEDIDOS, sem conhecer a verdade.

É o "baseline" do artigo: o que um engenheiro faria com o ábaco.
- γ estimado pelo CPT (Robertson & Cabal 2010) → σv0; u0 hidrostático pelo NA informado.
- Qtn, Fr, Bq, Ic (Robertson 2009) e zona SBTn.
- su = (qt − σv0)/Nkt com Nkt = 14; OCR = 0,33·Qt1 (Kulhawy & Mayne 1990, k = 0,33);
  Dr = √(Qtn,cs/350) com Qtn,cs = Kc·Qtn (forma simplificada de Kulhawy & Mayne recomendada no
  Guide to CPT, Robertson & Cabal 2022, 7ª ed., para areias jovens não cimentadas).
"""
import numpy as np

from . import sbtn
from .sbtn import GAMMA_W

NKT_PADRAO = 14.0
K_OCR = 0.33


def interpretar(z, qt, fs, u2, zw_informado, n_iter=4):
    z = np.asarray(z, dtype=float)
    ok = np.isfinite(qt) & np.isfinite(fs)
    qt_ = np.where(ok, qt, np.nan)
    fs_ = np.where(ok, np.maximum(fs, 0.1), np.nan)
    gam = sbtn.gamma_robertson_cabal(np.nan_to_num(qt_, nan=1000.0), np.nan_to_num(fs_, nan=10.0))
    gam = np.where(ok, gam, 17.0)                       # pré-furo: γ = 17 kN/m³
    dzs = np.concatenate([[z[0]], np.diff(z)])
    sv = np.cumsum(gam * dzs)
    u0 = GAMMA_W * np.maximum(z - zw_informado, 0.0)
    Qtn, Fr, Bq, Ic, n = sbtn.normalizar(qt_, fs_, u2, sv, u0)
    zona = sbtn.zona_sbtn(Qtn, Fr)
    se = np.maximum(sv - u0, 1.0)
    qn = qt_ - sv
    with np.errstate(invalid="ignore", divide="ignore"):
        su = np.where(Ic > 2.6, qn / NKT_PADRAO, np.nan)
        OCR = np.where(Ic > 2.6, K_OCR * qn / se, np.nan)
        Dr = np.where(Ic <= 2.6, np.sqrt(np.clip(sbtn.Kc(Ic) * Qtn, 0, None) / 350.0), np.nan)
    return dict(gamma=gam, sv=sv, u0=u0, Qtn=Qtn, Fr=Fr, Bq=Bq, Ic=Ic, sbtn=zona,
                sbt2016=sbtn.sbt_2016(Qtn, Fr),
                su=su, OCR=OCR, Dr=np.clip(Dr, 0, 1.2))
