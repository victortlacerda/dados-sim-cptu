"""Gera UM perfil, imprime as camadas e salva figura + CSV em saida/.

Uso: python exemplo.py --semente 42 --id 3
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from cptu_sim.perfil import gerar_perfil
from cptu_sim import sbtn

AZUL = (21 / 255, 102 / 255, 209 / 255)


def faixa_zonas(ax, z, zona, titulo):
    for i in range(len(z)):
        ax.add_patch(Rectangle((0, z[i] - 0.01), 1, 0.02, color=sbtn.CORES_ZONA[int(zona[i])], lw=0))
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_title(titulo, fontsize=9)


def figura_perfil(p, caminho):
    z, v, m, it = p["z"], p["verdade"], p["medido"], p["interpretado"]
    fig, axs = plt.subplots(1, 7, figsize=(15, 9), sharey=True,
                            gridspec_kw=dict(width_ratios=[3, 3, 3, 2.5, 0.6, 0.6, 0.6]))
    axs[0].plot(v["qt"] / 1000, z, color="0.6", lw=1.5, label="verdadeiro")
    axs[0].plot(m["qt"] / 1000, z, color=AZUL, lw=0.8, label="medido")
    axs[0].set_xlabel("qt (MPa)")
    axs[0].legend(fontsize=8, loc="lower right")
    axs[1].plot(v["fs"], z, color="0.6", lw=1.5)
    axs[1].plot(m["fs"], z, color=AZUL, lw=0.8)
    axs[1].set_xlabel("fs (kPa)")
    axs[2].plot(v["u2"], z, color="0.6", lw=1.5)
    axs[2].plot(m["u2"], z, color=AZUL, lw=0.8)
    axs[2].plot(v["u0"], z, "k--", lw=0.8, label="u0")
    axs[2].set_xlabel("u2 (kPa)")
    axs[2].legend(fontsize=8, loc="lower right")
    axs[3].plot(v["Ic"], z, color="0.6", lw=1.5)
    axs[3].plot(it["Ic"], z, color=AZUL, lw=0.8)
    for lim in sbtn.IC_LIMITES:
        axs[3].axvline(lim, color="0.85", lw=0.6)
    axs[3].set_xlim(1, 4.2)
    axs[3].set_xlabel("Ic")
    faixa_zonas(axs[4], z, v["zona_camada"], "camada\n(alvo)")
    faixa_zonas(axs[5], z, v["sbtn"], "SBTn\nverdade")
    faixa_zonas(axs[6], z, it["sbtn"], "SBTn\nmedido")
    for ax in axs[:4]:
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("profundidade (m)")
    axs[0].set_ylim(z[-1], 0)
    meta = p["meta"]
    fig.suptitle(f"Perfil {meta['id']} — {meta['cenario']}, NA = {meta['zw']:.2f} m, cone {meta['area_cm2']:.0f} cm², "
                 f"a = {meta['a']:.2f}, pré-furo = {meta['pre_furo_m']:.2f} m, "
                 f"{'dessaturado' if meta['dessaturado'] else 'u2 saturado'}", fontsize=10)
    handles = [Rectangle((0, 0), 1, 1, color=sbtn.CORES_ZONA[k]) for k in range(1, 10)]
    fig.legend(handles, [sbtn.NOMES_CURTOS[k] for k in range(1, 10)], loc="lower center", ncol=9, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(caminho, dpi=130)
    plt.close(fig)


def tabela_pontos(p):
    """CSV no formato de um ensaio real + colunas de verdade (rótulos)."""
    v, m, it = p["verdade"], p["medido"], p["interpretado"]
    return pd.DataFrame({
        "z_m": p["z"], "qc_MPa": m["qc"] / 1000, "fs_kPa": m["fs"], "u2_kPa": m["u2"], "qt_MPa": m["qt"] / 1000,
        "Ic_medido": it["Ic"], "SBTn_medido": it["sbtn"],
        "SBTn_verdade": v["sbtn"], "zona_camada": v["zona_camada"], "id_camada": v["id_camada"],
        "su_kPa": v["su"], "OCR": v["OCR"], "Dr": v["Dr"], "St": v["St"], "Ic_verdade": v["Ic"],
        "qt_verdade_MPa": v["qt"] / 1000, "fs_verdade_kPa": v["fs"], "u2_verdade_kPa": v["u2"],
        "sigma_v0_kPa": v["sv"], "u0_kPa": v["u0"]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--id", type=int, default=3)
    ap.add_argument("--saida", default="saida")
    a = ap.parse_args()
    os.makedirs(a.saida, exist_ok=True)
    p = gerar_perfil(a.semente, a.id)
    meta = p["meta"]
    print(f"Perfil {meta['id']}: {meta['cenario']}, L = {meta['L']:.2f} m, NA = {meta['zw']:.2f} m, "
          f"{meta['n_camadas']} camadas ({meta['n_camadas_finas']} finas < 40 cm)\n")
    print(f"{'topo':>6} {'base':>6} {'esp':>5}  zona-alvo                                          parâmetros")
    for c in p["camadas"]:
        if c["comportamento"] == "fino":
            par = f"OCR_base={c['OCR_base']:.2f} S={c['S']:.2f} Nkt={c['Nkt']:.1f}"
        else:
            par = f"Dr={c['Dr']:.2f} OCR={c['OCR']:.2f} QC={c['QC']:.2f}"
        print(f"{c['topo']:6.2f} {c['base']:6.2f} {c['espessura']:5.2f}  {c['zona_alvo']} "
              f"{sbtn.NOMES_ZONA[c['zona_alvo']]:<50s} {par}{'  (fina)' if c['fina'] else ''}")
    ok = np.isfinite(p["medido"]["qc"])
    ac = (p["interpretado"]["sbtn"] == p["verdade"]["sbtn"])[ok].mean()
    print(f"\nAcerto do ábaco aplicado aos dados medidos neste perfil: {100 * ac:.1f}%")
    figura_perfil(p, os.path.join(a.saida, "exemplo_perfil.png"))
    tabela_pontos(p).to_csv(os.path.join(a.saida, "exemplo_perfil.csv"), sep=";", decimal=",",
                            index=False, float_format="%.4f")
    print(f"Figura: {a.saida}/exemplo_perfil.png   Tabela: {a.saida}/exemplo_perfil.csv")


if __name__ == "__main__":
    main()
