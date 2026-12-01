"""Análises do banco: figuras F1–F7 em saida/figuras/ e tabelas em saida/resumo.md.

F1 ábaco Qtn–Fr com os pontos verdadeiros (confere a inversão)
F2 distribuição das zonas e das espessuras de camada
F3 efeito de camada fina: qt medido / qt verdadeiro × espessura/dc
F4 matrizes de confusão: ábaco nos dados medidos × classificador (SBTn 1990 e SBT 2016)
F5 acerto × espessura da camada e × distância à fronteira
F6 su, OCR e Dr pelas correlações de rotina × verdade
F7 curva de aprendizado (macro-F1 × nº de perfis de treino)

Uso: python analisar.py [--saida saida] [--sem-curva]
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

from cptu_sim import sbtn
from cptu_sim.banco import carregar, tabela_pontos
from cptu_sim.perfil import DZ

AZUL = (21 / 255, 102 / 255, 209 / 255)
CINZA = "0.45"
ZONAS = list(range(1, 10))
warnings.filterwarnings("ignore", category=UserWarning)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


# ------------------------------------------------------------------ atributos para ML
COLS = ["qc_kPa", "fs_kPa", "u2_kPa", "qt_kPa", "Ic_med", "Qtn_med", "Fr_med", "Bq_med", "sbtn_med",
        "sbtn", "sbt2016", "sbt2016_med", "zona_camada", "dist_fronteira_m", "espessura_camada_m", "su_kPa", "OCR", "Dr",
        "su_med_kPa", "OCR_med", "Dr_med"]


def atributos(df):
    """Atributos ponto a ponto + janelas móveis (o classificador "vê" o entorno como o engenheiro)."""
    X = pd.DataFrame(index=df.index)
    X["lqt"] = np.log10(df["qt_kPa"].clip(lower=10))
    X["lfs"] = np.log10(df["fs_kPa"].clip(lower=0.1))
    X["lRf"] = np.log10((100 * df["fs_kPa"] / df["qt_kPa"]).clip(lower=0.01))
    X["Bq"] = df["Bq_med"].clip(-1, 2)
    X["du"] = df["u2_kPa"] - df.get("u0_est", 0)
    X["Ic"] = df["Ic_med"]
    X["lQtn"] = np.log10(df["Qtn_med"].clip(lower=0.1))
    X["lFr"] = np.log10(df["Fr_med"].clip(lower=0.01))
    X["z"] = df["z_m"]
    X["area"] = df["area_cm2"]
    g = df["id"]
    for col in ("lqt", "lfs", "Ic", "Bq"):
        s = X[col]
        for w in (5, 15, 41):
            r = s.groupby(g).rolling(w, center=True, min_periods=1)
            X[f"{col}_m{w}"] = r.mean().reset_index(level=0, drop=True)
            X[f"{col}_s{w}"] = r.std().reset_index(level=0, drop=True)
    r = X["lqt"].groupby(g).rolling(41, center=True, min_periods=1)
    X["lqt_max41"] = r.max().reset_index(level=0, drop=True)
    X["lqt_min41"] = r.min().reset_index(level=0, drop=True)
    X["dlqt"] = X["lqt"].groupby(g).diff().fillna(0)
    return X


def metricas(y, p, rotulos=ZONAS):
    return dict(acerto=accuracy_score(y, p), acerto_balanceado=balanced_accuracy_score(y, p),
                f1_macro=f1_score(y, p, average="macro", labels=rotulos, zero_division=0))


def treinar(Xtr, ytr, semente=0):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                         class_weight="balanced", early_stopping=True,
                                         validation_fraction=0.1, random_state=semente)
    return clf.fit(Xtr, ytr)


# ------------------------------------------------------------------ figuras
def f1_abaco(d, meta, pasta, n_max=60000):
    rng = np.random.default_rng(0)
    m = d["sbtn"] > 0
    Q, F, Z = d["Qtn_verd"][m], d["Fr_verd"][m], d["sbtn"][m]
    i = rng.choice(len(Q), min(n_max, len(Q)), replace=False)
    fig, ax = plt.subplots(figsize=(7, 6.5))
    for k in ZONAS:
        s = Z[i] == k
        ax.scatter(F[i][s], Q[i][s], s=1.5, color=sbtn.CORES_ZONA[k], label=sbtn.NOMES_CURTOS[k], alpha=0.5)
    fr = np.logspace(-1, 1, 400)
    for Ic in sbtn.IC_LIMITES:
        q = 10 ** (3.47 - np.sqrt(np.clip(Ic ** 2 - (np.log10(fr) + 1.22) ** 2, 0, None)))
        ok = Ic ** 2 - (np.log10(fr) + 1.22) ** 2 >= 0
        ax.plot(fr[ok], q[ok], "k-", lw=0.7)
    ax.plot(fr, 12 * np.exp(-1.4 * fr), "k--", lw=0.7)
    x8 = np.linspace(1.5, 4.5, 100)
    ax.plot(x8, 1 / (0.005 * (x8 - 1) - 0.0003 * (x8 - 1) ** 2 - 0.002), "k--", lw=0.7)
    x9 = np.linspace(4.5, 15, 100)
    ax.plot(x9, 1 / (0.006 * (x9 - 0.9) - 0.0004 * (x9 - 0.9) ** 2 - 0.002), "k--", lw=0.7)
    ax.set(xscale="log", yscale="log", xlim=(0.1, 15), ylim=(1, 1000), xlabel="Fr (%)", ylabel="Qtn",
           title="F1 – Pontos verdadeiros no ábaco SBTn (Robertson 1990/2009/2010)")
    ax.legend(markerscale=6, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "F1_abaco_sbtn.png"), dpi=150)
    plt.close(fig)


def f2_distribuicao(d, cam, pasta):
    ok = ~np.isnan(d["qc_kPa"])
    cont = np.bincount(d["sbtn"][ok], minlength=10)[1:]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].bar([sbtn.NOMES_CURTOS[k] for k in ZONAS], 100 * cont / cont.sum(),
               color=[sbtn.CORES_ZONA[k] for k in ZONAS])
    axs[0].set(ylabel="% dos pontos", title="F2a – Zonas SBTn verdadeiras")
    axs[0].tick_params(axis="x", rotation=45)
    axs[1].hist(cam["espessura"], bins=np.logspace(np.log10(0.04), np.log10(8), 40), color=AZUL)
    axs[1].set(xscale="log", xlabel="espessura (m)", ylabel="nº de camadas", title="F2b – Espessura das camadas")
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "F2_distribuicao.png"), dpi=150)
    plt.close(fig)


def tabela_camadas_finas(d, meta, cam):
    """Por camada < 1,5 m: razão entre o extremo medido e o qt verdadeiro e o contraste com os vizinhos."""
    linhas = []
    idx_perfil = {int(i): j for j, i in enumerate(d["id"])}
    for _, c in cam[cam["espessura"] < 1.5].iterrows():
        j = idx_perfil[int(c["id"])]
        npt = int(d["n_pontos"][j])
        i0, i1 = int(np.ceil(c["topo"] / DZ)), int(np.floor(c["base"] / DZ)) - 1
        viz = int(round(0.5 / DZ))
        if i0 - viz < 0 or i1 + viz >= npt or i1 < i0:
            continue
        qv = d["qt_verd_kPa"][j]
        qm = d["qt_kPa"][j]
        if not np.all(np.isfinite(qm[i0 - viz:i1 + viz + 1])):
            continue
        q_cam = np.median(qv[i0:i1 + 1])
        q_viz = np.sqrt(np.median(qv[i0 - viz:i0]) * np.median(qv[i1 + 1:i1 + viz + 1]))
        contraste = q_cam / q_viz
        medido = qm[i0:i1 + 1].max() if contraste > 1 else qm[i0:i1 + 1].min()
        dc = float(meta["dc_m"].iat[j])
        linhas.append(dict(id=c["id"], h_m=c["espessura"], h_dc=c["espessura"] / dc, contraste=contraste,
                           razao=medido / q_cam, area=meta["area_cm2"].iat[j]))
    return pd.DataFrame(linhas)


def f3_camada_fina(tf, pasta):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, (nome, sel, cor) in zip(axs, [("rígida em solo mole (contraste > 3)", tf["contraste"] > 3, AZUL),
                                          ("mole em solo rígido (contraste < 1/3)", tf["contraste"] < 1 / 3, "#c0392b")]):
        t = tf[sel]
        ax.scatter(t["h_dc"], t["razao"], s=6, alpha=0.4, color=cor)
        bins = np.logspace(np.log10(1), np.log10(45), 12)
        c = np.digitize(t["h_dc"], bins)
        med = [t["razao"][c == k].median() if (c == k).sum() > 5 else np.nan for k in range(1, len(bins))]
        ax.plot(np.sqrt(bins[1:] * bins[:-1]), med, "k-o", ms=3, label="mediana")
        ax.axhline(1, color=CINZA, lw=0.8)
        ax.set(xscale="log", yscale="log", xlabel="espessura / diâmetro do cone", ylabel="qt medido / qt verdadeiro",
               title=f"F3 – Camada {nome}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "F3_camada_fina.png"), dpi=150)
    plt.close(fig)


def f4_confusao(y, p_abaco, p_ml, pasta, rotulos=ZONAS, nomes=None, arquivo="F4_confusao.png",
                sistema="SBTn 1990"):
    nomes = nomes or rotulos
    nr = len(rotulos)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, p, tit in zip(axs, (p_abaco, p_ml), (f"Ábaco {sistema} nos dados medidos",
                                                  f"Classificador treinado no banco ({sistema})")):
        cm = confusion_matrix(y, p, labels=rotulos).astype(float)
        cm /= np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for a in range(nr):
            for b in range(nr):
                if cm[a, b] >= 0.01:
                    ax.text(b, a, f"{100 * cm[a, b]:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if cm[a, b] > 0.5 else "black")
        ax.set(xticks=range(nr), yticks=range(nr), xticklabels=nomes, yticklabels=nomes,
               xlabel="classe prevista", ylabel="classe verdadeira",
               title=f"F4 – {tit}\nacerto bal. = {100 * balanced_accuracy_score(y, p):.1f}%")
        ax.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, arquivo), dpi=150)
    plt.close(fig)


def f5_espessura(te, p_ml, pasta):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, bins, xl in [
        (axs[0], "espessura_camada_m", [0.04, 0.1, 0.2, 0.4, 0.7, 1, 1.5, 2.5, 4, 10], "espessura da camada (m)"),
        (axs[1], "dist_fronteira_m", [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1, 2, 10], "distância à fronteira mais próxima (m)")]:
        c = np.digitize(te[col], bins) - 1
        xs, a1, a2 = [], [], []
        for k in range(len(bins) - 1):
            s = c == k
            if s.sum() < 30:
                continue
            xs.append(f"{bins[k]:g}–{bins[k + 1]:g}")
            a1.append(100 * (te["sbtn_med"][s] == te["sbtn"][s]).mean())
            a2.append(100 * (p_ml[s] == te["sbtn"][s]).mean())
        x = np.arange(len(xs))
        ax.bar(x - 0.2, a1, 0.4, color=CINZA, label="ábaco (medido)")
        ax.bar(x + 0.2, a2, 0.4, color=AZUL, label="classificador")
        ax.set(xticks=x, xlabel=xl, ylabel="acerto (%)", ylim=(0, 100))
        ax.set_xticklabels(xs, rotation=45)
        ax.legend()
    axs[0].set_title("F5a – Acerto × espessura da camada")
    axs[1].set_title("F5b – Acerto × distância à fronteira")
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "F5_acerto_espessura.png"), dpi=150)
    plt.close(fig)


def f6_parametros(te, pasta, n_max=20000):
    rng = np.random.default_rng(1)
    pares = [("su_kPa", "su_med_kPa", "su (kPa) — Nkt = 14", True),
             ("OCR", "OCR_med", "OCR — 0,33·Qt (finos)", True),
             ("Dr", "Dr_med", "Dr — Kulhawy & Mayne", False)]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3))
    res = {}
    for ax, (v, m, tit, log) in zip(axs, pares):
        s = np.isfinite(te[v]) & np.isfinite(te[m]) & (te[m] > 0)
        t = te[s]
        if len(t) == 0:
            continue
        i = rng.choice(len(t), min(n_max, len(t)), replace=False)
        ax.scatter(t[v].values[i], t[m].values[i], s=1, alpha=0.3, color=AZUL)
        lo, hi = np.nanpercentile(np.r_[t[v], t[m]], [0.5, 99.5])
        ax.plot([lo, hi], [lo, hi], "k-", lw=0.8)
        if log:
            ax.set(xscale="log", yscale="log")
            e = np.log10(t[m] / t[v])
            res[v] = dict(vies_log10=float(e.median()), dispersao_log10=float(e.std()),
                          dentro_30pct=float((np.abs(t[m] / t[v] - 1) < 0.3).mean()))
        else:
            e = t[m] - t[v]
            res[v] = dict(vies=float(e.median()), desvio=float(e.std()), dentro_0_1=float((np.abs(e) < 0.1).mean()))
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="verdade", ylabel="correlação de rotina", title=f"F6 – {tit}")
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "F6_parametros.png"), dpi=150)
    plt.close(fig)
    return res


def f7_curva(tr, Xtr, ytr, Xte, yte, pasta):
    ids = tr["id"].unique()
    rng = np.random.default_rng(5)
    rng.shuffle(ids)
    ns = [n for n in (10, 25, 50, 100, 200, 400, 800) if n < len(ids)] + [len(ids)]
    out = []
    for n in ns:
        s = tr["id"].isin(ids[:n]).values
        clf = treinar(Xtr[s], ytr[s])
        p = clf.predict(Xte)
        out.append(dict(n_perfis=n, **metricas(yte, p)))
    df = pd.DataFrame(out)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["n_perfis"], 100 * df["f1_macro"], "o-", color=AZUL, label="F1 macro")
    ax.plot(df["n_perfis"], 100 * df["acerto_balanceado"], "s--", color=CINZA, label="acerto balanceado")
    ax.set(xscale="log", xlabel="perfis no treino", ylabel="%", title="F7 – Curva de aprendizado")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "F7_curva_aprendizado.png"), dpi=150)
    plt.close(fig)
    return df


# ------------------------------------------------------------------ principal
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--saida", default="saida")
    ap.add_argument("--passo-treino", type=int, default=2, help="usa 1 a cada N pontos no treino")
    ap.add_argument("--sem-curva", action="store_true", help="pula a curva de aprendizado (F7)")
    a = ap.parse_args()
    t0 = time.time()
    pasta = os.path.join(a.saida, "figuras")
    os.makedirs(pasta, exist_ok=True)
    d, meta = carregar(a.saida)
    cam = pd.read_csv(os.path.join(a.saida, "camadas.csv"), sep=";", decimal=",")
    print(f"{len(meta)} perfis, {len(cam)} camadas")

    f1_abaco(d, meta, pasta)
    f2_distribuicao(d, cam, pasta)
    tf = tabela_camadas_finas(d, meta, cam)
    f3_camada_fina(tf, pasta)

    print("Montando tabelas de pontos e atributos...")
    tr = tabela_pontos(d, meta, COLS, passo=a.passo_treino, divisoes=["treino"])
    te = tabela_pontos(d, meta, COLS, passo=1, divisoes=["teste"])
    tr, te = tr[tr["sbtn"] > 0].reset_index(drop=True), te[te["sbtn"] > 0].reset_index(drop=True)
    Xtr, Xte = atributos(tr), atributos(te)
    ytr, yte = tr["sbtn"].values, te["sbtn"].values
    print(f"Treinando o classificador ({len(tr)} pontos de treino, {Xtr.shape[1]} atributos)...")
    clf = treinar(Xtr, ytr)
    p_ml = clf.predict(Xte)
    m_abaco = metricas(yte, te["sbtn_med"].values)
    m_ml = metricas(yte, p_ml)
    f4_confusao(yte, te["sbtn_med"].values, p_ml, pasta)
    f5_espessura(te, p_ml, pasta)
    # SBT de Robertson (2016): 7 classes com fronteiras publicadas como equações
    print("Treinando o classificador para o SBT 2016...")
    R16 = list(range(1, 8))
    s16 = (tr["sbt2016"] > 0).values
    clf16 = treinar(Xtr[s16], tr["sbt2016"].values[s16])
    y16 = te["sbt2016"].values
    v16 = y16 > 0
    p16 = clf16.predict(Xte[v16])
    m16_abaco = metricas(y16[v16], te["sbt2016_med"].values[v16], R16)
    m16_ml = metricas(y16[v16], p16, R16)
    f4_confusao(y16[v16], te["sbt2016_med"].values[v16], p16, pasta, R16,
                [sbtn.SIGLAS_SBT2016[k] for k in R16], "F4b_confusao_sbt2016.png", "SBT 2016")
    par = f6_parametros(te, pasta)
    curva = None
    if not a.sem_curva:
        print("Curva de aprendizado...")
        curva = f7_curva(tr, Xtr, ytr, Xte, yte, pasta)

    # por zona
    por_zona = []
    for k in ZONAS:
        s = yte == k
        por_zona.append(dict(zona=sbtn.NOMES_CURTOS[k], pontos_teste=int(s.sum()),
                             recall_abaco=100 * (te["sbtn_med"].values[s] == k).mean() if s.any() else np.nan,
                             recall_ml=100 * (p_ml[s] == k).mean() if s.any() else np.nan))
    fina = te["espessura_camada_m"] < 0.4
    linhas = [
        "# dados-sim-cptu — resumo das análises", "",
        f"Gerado em {time.strftime('%Y-%m-%d %H:%M')} | {len(meta)} perfis | teste: {te['id'].nunique()} perfis, "
        f"{len(te)} pontos | treino: {tr['id'].nunique()} perfis ({len(tr)} pontos, 1 a cada {a.passo_treino})", "",
        "## Classificação SBTn (conjunto de teste, separado por perfil)", "",
        "| método | acerto | acerto balanceado | F1 macro | acerto em camadas < 40 cm |",
        "|---|---|---|---|---|",
        f"| ábaco nos dados medidos | {100 * m_abaco['acerto']:.1f}% | {100 * m_abaco['acerto_balanceado']:.1f}% | "
        f"{100 * m_abaco['f1_macro']:.1f}% | {100 * (te['sbtn_med'][fina] == te['sbtn'][fina]).mean():.1f}% |",
        f"| classificador (HistGradientBoosting) | {100 * m_ml['acerto']:.1f}% | {100 * m_ml['acerto_balanceado']:.1f}% | "
        f"{100 * m_ml['f1_macro']:.1f}% | {100 * (p_ml[fina.values] == te['sbtn'][fina]).mean():.1f}% |", "",
        "## Classificação SBT de Robertson (2016) — 7 classes, fronteiras publicadas (IB, CD, Fr < 2%)", "",
        "| método | acerto | acerto balanceado | F1 macro |", "|---|---|---|---|",
        f"| ábaco 2016 nos dados medidos | {100 * m16_abaco['acerto']:.1f}% | {100 * m16_abaco['acerto_balanceado']:.1f}% | "
        f"{100 * m16_abaco['f1_macro']:.1f}% |",
        f"| classificador | {100 * m16_ml['acerto']:.1f}% | {100 * m16_ml['acerto_balanceado']:.1f}% | "
        f"{100 * m16_ml['f1_macro']:.1f}% |", "",
        "### Recall por zona (SBTn 1990)", "", pd.DataFrame(por_zona).round(1).to_markdown(index=False), "",
        "## Efeito de camada fina (F3)", "",
        f"{len(tf)} camadas < 1,5 m analisadas. Mediana de qt medido/qt verdadeiro:", "",
    ]
    for nome, sel in [("rígida em mole (contraste > 3)", tf["contraste"] > 3),
                      ("mole em rígida (contraste < 1/3)", tf["contraste"] < 1 / 3)]:
        for lo, hi in [(0, 5), (5, 10), (10, 20), (20, 45)]:
            s = sel & (tf["h_dc"] >= lo) & (tf["h_dc"] < hi)
            if s.sum() >= 5:
                linhas.append(f"- {nome}, h/dc {lo}–{hi}: {tf['razao'][s].median():.2f} ({int(s.sum())} camadas)")
    linhas += ["", "## Parâmetros por correlações de rotina (F6)", ""]
    for k, v in par.items():
        linhas.append(f"- **{k}**: " + ", ".join(f"{a_}={b:.3f}" for a_, b in v.items()))
    if curva is not None:
        linhas += ["", "## Curva de aprendizado (F7)", "", curva.round(4).to_markdown(index=False)]
    linhas += ["", f"Tempo da análise: {time.time() - t0:.0f} s"]
    with open(os.path.join(a.saida, "resumo.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print("\n".join(linhas))


if __name__ == "__main__":
    main()
