"""Geração do banco em paralelo e leitura em formato de tabela de pontos (para ML)."""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .perfil import gerar_perfil, DZ
from . import sbtn

Z_MAX = 40.0
N_MAX = int(round(Z_MAX / DZ))

SERIES_F32 = {
    # medido (o que o equipamento entrega)
    "qc_kPa": ("medido", "qc"), "fs_kPa": ("medido", "fs"), "u2_kPa": ("medido", "u2"), "qt_kPa": ("medido", "qt"),
    # verdade
    "qt_verd_kPa": ("verdade", "qt"), "fs_verd_kPa": ("verdade", "fs"), "u2_verd_kPa": ("verdade", "u2"),
    "sv0_kPa": ("verdade", "sv"), "u0_kPa": ("verdade", "u0"), "gamma_kN_m3": ("verdade", "gamma"),
    "Ic_verd": ("verdade", "Ic"), "Qtn_verd": ("verdade", "Qtn"), "Fr_verd": ("verdade", "Fr"),
    "Bq_verd": ("verdade", "Bq"), "su_kPa": ("verdade", "su"), "OCR": ("verdade", "OCR"),
    "Dr": ("verdade", "Dr"), "St": ("verdade", "St"),
    # interpretação de rotina dos dados medidos (baseline)
    "Ic_med": ("interpretado", "Ic"), "Qtn_med": ("interpretado", "Qtn"), "Fr_med": ("interpretado", "Fr"),
    "Bq_med": ("interpretado", "Bq"), "su_med_kPa": ("interpretado", "su"), "OCR_med": ("interpretado", "OCR"),
    "Dr_med": ("interpretado", "Dr"),
}
SERIES_INT = {"sbtn": ("verdade", "sbtn"), "sbt2016": ("verdade", "sbt2016"),
              "sbt2016_med": ("interpretado", "sbt2016"), "zona_camada": ("verdade", "zona_camada"),
              "id_camada": ("verdade", "id_camada"), "sbtn_med": ("interpretado", "sbtn")}


def _gerar_lote(args):
    semente, ids = args
    res = []
    for i in ids:
        t0 = time.perf_counter()
        p = gerar_perfil(semente, i)
        p["meta"]["tempo_s"] = time.perf_counter() - t0
        res.append(p)
    return res


def _sortear_divisao(meta_df, semente, fr=(0.8, 0.1, 0.1)):
    """Treino/validação/teste POR PERFIL (nunca misturar pontos do mesmo perfil), estratificado por cenário."""
    rng = np.random.default_rng([semente, 999])
    div = np.empty(len(meta_df), dtype=object)
    for _, g in meta_df.groupby("cenario"):
        idx = rng.permutation(g.index.values)
        n = len(idx)
        n_tr, n_va = int(round(fr[0] * n)), int(round(fr[1] * n))
        div[idx[:n_tr]] = "treino"
        div[idx[n_tr:n_tr + n_va]] = "validacao"
        div[idx[n_tr + n_va:]] = "teste"
    return div


def gerar_banco(n_perfis, semente=2026, saida="saida", nucleos=None, tamanho_lote=10, log=print):
    os.makedirs(saida, exist_ok=True)
    nucleos = nucleos or os.cpu_count() or 1
    lotes = [(semente, list(range(i, min(i + tamanho_lote, n_perfis)))) for i in range(0, n_perfis, tamanho_lote)]
    t0 = time.perf_counter()
    perfis = []
    if nucleos > 1:
        with ProcessPoolExecutor(max_workers=nucleos) as ex:
            for k, r in enumerate(ex.map(_gerar_lote, lotes)):
                perfis.extend(r)
                if (k + 1) % max(1, len(lotes) // 10) == 0:
                    log(f"  {len(perfis)}/{n_perfis} perfis ({time.perf_counter() - t0:.0f} s)")
    else:
        for k, l in enumerate(lotes):
            perfis.extend(_gerar_lote(l))
            if (k + 1) % max(1, len(lotes) // 10) == 0:
                log(f"  {len(perfis)}/{n_perfis} perfis ({time.perf_counter() - t0:.0f} s)")
    dt = time.perf_counter() - t0

    n = len(perfis)
    arr = {k: np.full((n, N_MAX), np.nan, dtype=np.float32) for k in SERIES_F32}
    arr.update({k: np.zeros((n, N_MAX), dtype=np.int16 if k == "id_camada" else np.int8) for k in SERIES_INT})
    arr["dist_fronteira_m"] = np.full((n, N_MAX), np.nan, dtype=np.float32)
    arr["espessura_camada_m"] = np.full((n, N_MAX), np.nan, dtype=np.float32)
    n_pontos = np.zeros(n, dtype=np.int32)
    metas, camadas = [], []
    for j, p in enumerate(perfis):
        m = len(p["z"])
        n_pontos[j] = m
        for k, (grupo, chave) in {**SERIES_F32, **SERIES_INT}.items():
            arr[k][j, :m] = p[grupo][chave]
        arr["dist_fronteira_m"][j, :m] = p["dist_fronteira"]
        arr["espessura_camada_m"][j, :m] = p["espessura_camada"]
        metas.append(p["meta"])
        for ic, c in enumerate(p["camadas"]):
            camadas.append({"id": p["meta"]["id"], "camada": ic, **{k: v for k, v in c.items()},
                            "nome_zona": sbtn.NOMES_ZONA[c["zona_alvo"]]})
    meta_df = pd.DataFrame(metas)
    meta_df["divisao"] = _sortear_divisao(meta_df, semente)
    meta_df["n_pontos"] = n_pontos
    cam_df = pd.DataFrame(camadas)

    np.savez_compressed(os.path.join(saida, "perfis_cptu.npz"),
                        z_m=(np.arange(1, N_MAX + 1) * DZ).astype(np.float32), id=meta_df["id"].values,
                        n_pontos=n_pontos, divisao=meta_df["divisao"].values.astype(str),
                        nomes_zona=np.array([sbtn.NOMES_ZONA[k] for k in range(10)]), **arr)
    meta_df.to_csv(os.path.join(saida, "perfis.csv"), sep=";", decimal=",", index=False)
    cam_df.to_csv(os.path.join(saida, "camadas.csv"), sep=";", decimal=",", index=False, float_format="%.5g")

    # resumo da execução
    ok = ~np.isnan(arr["qc_kPa"])
    cont = np.bincount(arr["sbtn"][ok], minlength=10)
    linhas = [
        f"== geração {time.strftime('%Y-%m-%d %H:%M:%S')} ==",
        f"perfis: {n} | semente: {semente} | núcleos: {nucleos}",
        f"tempo: {dt:.1f} s | {n / dt:.1f} perfis/s | {ok.sum() / dt:.0f} pontos/s",
        f"pontos medidos: {ok.sum()} | camadas: {len(cam_df)} (finas < 40 cm: {int(cam_df['fina'].sum())})",
        "pontos por zona SBTn verdadeira: " + ", ".join(f"{k}: {cont[k]} ({100 * cont[k] / cont.sum():.1f}%)"
                                                       for k in range(1, 10)),
        "divisão: " + ", ".join(f"{k}: {v}" for k, v in meta_df["divisao"].value_counts().items()),
        f"acerto do ábaco nos dados medidos (todos os pontos): "
        f"{100 * (arr['sbtn_med'][ok] == arr['sbtn'][ok]).mean():.1f}% (SBTn 1990) | "
        f"{100 * (arr['sbt2016_med'][ok] == arr['sbt2016'][ok]).mean():.1f}% (SBT 2016)",
        "",
    ]
    with open(os.path.join(saida, "log_execucao.txt"), "a", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    for l in linhas:
        log(l)
    return meta_df, cam_df


# ------------------------------------------------------------------ leitura
def carregar(saida="saida"):
    d = np.load(os.path.join(saida, "perfis_cptu.npz"), allow_pickle=False)
    meta = pd.read_csv(os.path.join(saida, "perfis.csv"), sep=";", decimal=",")
    return d, meta


def tabela_pontos(d, meta, colunas=None, passo=1, divisoes=None):
    """Banco em formato longo: uma linha por ponto medido (para scikit-learn, pandas etc.)."""
    colunas = colunas or [k for k in d.files if d[k].ndim == 2]
    blocos = []
    for j in range(len(meta)):
        if divisoes and meta["divisao"].iat[j] not in divisoes:
            continue
        m = int(d["n_pontos"][j])
        sl = slice(0, m, passo)
        bl = {k: d[k][j, sl] for k in colunas}
        bl["z_m"] = d["z_m"][sl]
        bl["id"] = np.full(len(bl["z_m"]), meta["id"].iat[j])
        bl["divisao"] = np.full(len(bl["z_m"]), meta["divisao"].iat[j])
        bl["area_cm2"] = np.full(len(bl["z_m"]), meta["area_cm2"].iat[j])
        blocos.append(pd.DataFrame(bl))
    df = pd.concat(blocos, ignore_index=True)
    return df[np.isfinite(df["qc_kPa"])] if "qc_kPa" in df else df
