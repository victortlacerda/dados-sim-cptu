"""Gera UM perfil CPTu sintético completo (verdade + medição + interpretação de rotina)."""
import numpy as np

from . import geologia, medicao, interpretacao

DZ = 0.02            # m: registro padrão do CPTu (2 cm)
EXTRA = 1.2          # m de solo abaixo do fim do ensaio (o cone "sente" ~30 dc abaixo)


def rng_do_caso(semente, id_perfil):
    """Semente por perfil: o banco é reprodutível e paralelizável."""
    return np.random.default_rng(np.random.SeedSequence([int(semente), int(id_perfil)]))


def sortear_cenario(rng):
    return dict(
        cenario=str(rng.choice(list(geologia.CENARIOS))),
        L=float(np.round(rng.uniform(10.0, 40.0) / DZ) * DZ),
        zw=float(rng.uniform(0.0, 2.0) if rng.random() < 0.6 else rng.uniform(2.0, 6.0)),
        delta_sigp=float(rng.uniform(0.0, 80.0) if rng.random() < 0.7 else 0.0),
        p_fina=float(rng.uniform(0.10, 0.35)),
    )


def gerar_perfil(semente, id_perfil, ruido=True, efeito_cone=True):
    """Devolve dict com: meta, camadas (lista), z e as séries verdade/medida/interpretada.

    efeito_cone=False desliga o filtro de camada fina (só para testes e figuras de comparação).
    """
    rng = rng_do_caso(semente, id_perfil)
    cen = sortear_cenario(rng)
    eq = medicao.sortear_equipamento(rng)
    L, zw = cen["L"], cen["zw"]
    camadas = geologia.sortear_camadas(rng, L + EXTRA, zw, cen["cenario"], cen["delta_sigp"],
                                       p_fina=cen["p_fina"])
    n_ext = int(round((L + EXTRA) / DZ))
    z_ext = np.arange(1, n_ext + 1) * DZ
    v = geologia.perfil_verdadeiro(rng, camadas, z_ext, zw)
    if efeito_cone:
        med = medicao.medir(rng, v, eq, zw, L, ruido=ruido)
    else:
        eq0 = dict(eq, dc_m=1e-4, fs_alinhado=True, luva_m=0.0, com_paradas=False, dessaturado=False,
                   lam_u_m=1e-4)
        med = medicao.medir(rng, v, eq0, zw, L, ruido=ruido)
    n = len(med["qc"])
    z = z_ext[:n]
    zw_inf = max(0.0, zw + eq["erro_na_m"])
    itp = interpretacao.interpretar(z, med["qt"], med["fs"], med["u2"], zw_inf)
    # distância de cada ponto à fronteira de camada mais próxima (útil na análise)
    fronteiras = np.array([c["topo"] for c in camadas[1:]])
    dist = np.min(np.abs(z[:, None] - fronteiras[None, :]), axis=1) if len(fronteiras) else np.full(n, 99.0)
    esp = np.array([camadas[i]["espessura"] for i in v["id_camada"][:n]])
    meta = dict(id=int(id_perfil), semente=int(semente), **cen, zw_informado=zw_inf, **eq,
                n_camadas=sum(c["topo"] < L for c in camadas),
                n_camadas_finas=sum((c["topo"] < L) and c["fina"] for c in camadas))
    verd = {k: v[k][:n] for k in ("sv", "u0", "qt", "fs", "u2", "Qtn", "Fr", "Bq", "Ic", "sbtn", "sbt2016",
                                  "zona_camada", "id_camada", "gamma", "su", "OCR", "Dr", "St")}
    return dict(meta=meta, camadas=[c for c in camadas if c["topo"] < L], z=z, verdade=verd,
                medido=med, interpretado=itp, dist_fronteira=dist, espessura_camada=esp)
