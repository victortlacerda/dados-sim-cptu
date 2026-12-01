"""Do perfil verdadeiro ao que o equipamento registra.

1. Efeito de camada fina e de transição — o cone "sente" o solo acima e abaixo da ponta.
   Modelo direto de Boulanger & DeJong (2018), convolução com pesos que dependem da
   distância normalizada pelo diâmetro do cone e da rigidez relativa:

     z'   = (z − z_ponta)/dc                      (positivo abaixo da ponta)
     w1   = C1 / [1 + |z'/z'50|^mz]
     C1   = 1 (abaixo) ; 1 + z'/8 (−4 ≤ z' < 0) ; 0,5 (z' < −4)
     z'50 = 1 + 2·(C2·z'50,ref − 1)·[1 − 1/(1 + (qt_ponta/qt(z'))^m50)],  C2 = 1 abaixo, 0,8 acima
     w2   = √{2 / [1 + (qt(z')/qt_ponta)^mq]}     (solo mais fraco pesa mais)
     wc   = w1·w2 / Σ(w1·w2)  na janela de ±30 dc

   z'50,ref = 4, mz = 3, m50 = 0,5, mq = 2 (valores de base dos autores).
   (eqs. 3–8 de B&DJ 2018, conferidas no original.)
   O fs passa pelos mesmos pesos e depois pela média ao longo da luva. ATENÇÃO: B&DJ não propõem
   filtro para o fs (dizem que o fs é mais sensível a camadas finas que o qt); esta é uma hipótese
   do gerador.
2. Luva de atrito: média em 134 mm (cone 10 cm²) ou 164 mm (15 cm²), com centro ~0,10–0,12 m
   acima da ponta; em metade dos perfis o software alinhou o fs à ponta, na outra metade não.
3. u2: suavização curta (≈ 0,5 dc) e atraso de primeira ordem (saturação do filtro).
   Em parte dos perfis o filtro chega dessaturado abaixo do NA e só recupera depois de alguns metros.
4. Paradas a cada 1 m (acréscimo de haste): Δu dissipa parcialmente e o qc cai um pouco ao reiniciar.
5. Sensores: qc é o que a célula mede (qc = qt − (1 − a)·u2); ruído, resolução (quantização),
   deriva de zero linear com a profundidade e transiente térmico no início.
6. Pré-furo: em parte dos perfis o ensaio começa entre 0,2 e 1,0 m.
"""
import numpy as np


# ------------------------------------------------------------------ 1. camada fina / transição
def pesos_bdj(z, q, dc, z_topo=0.0, zref=4.0, mz=3.0, m50=0.5, mq=2.0, janela=30.0):
    """Matriz de pesos (n × 2k+1) e índices do filtro de Boulanger & DeJong (2018)."""
    dz = z[1] - z[0]
    k = int(np.ceil(janela * dc / dz))
    n = len(z)
    offs = np.arange(-k, k + 1)
    idx = np.arange(n)[:, None] + offs[None, :]
    valido = (idx >= 0) & (idx < n)
    idx = np.clip(idx, 0, n - 1)
    valido &= z[idx] >= z_topo - 1e-9          # acima do topo do ensaio não há solo (pré-furo)
    zp = (offs * dz / dc)[None, :]
    razao = np.clip(q[idx] / q[:, None], 1e-4, 1e4)
    C1 = np.where(zp >= 0, 1.0, np.where(zp >= -4, 1.0 + zp / 8.0, 0.5))
    C2 = np.where(zp >= 0, 1.0, 0.8)
    # eq. (7): a razão é qt na PONTA / qt no ponto z' (solo mais fraco longe da ponta é sentido mais longe)
    z50 = 1.0 + 2.0 * (C2 * zref - 1.0) * (1.0 - 1.0 / (1.0 + (1.0 / razao) ** m50))
    w1 = C1 / (1.0 + np.abs(zp / z50) ** mz)
    w2 = np.sqrt(2.0 / (1.0 + razao ** mq))
    w = w1 * w2 * valido
    w /= w.sum(axis=1, keepdims=True)
    return w, idx


def filtrar(w, idx, x):
    return (w * x[idx]).sum(axis=1)


# ------------------------------------------------------------------ 2. luva / 3. u2
def media_movel(x, n_pontos):
    n_pontos = max(1, int(round(n_pontos)))
    if n_pontos == 1:
        return x.copy()
    k = np.ones(n_pontos) / n_pontos
    xp = np.pad(x, (n_pontos // 2, n_pontos - 1 - n_pontos // 2), mode="edge")
    return np.convolve(xp, k, mode="valid")


def deslocar(x, n_pontos):
    """Valor em z = valor da propriedade em z − n_pontos·dz (sensor acima da ponta)."""
    if n_pontos <= 0:
        return x.copy()
    return np.concatenate([np.full(n_pontos, x[0]), x[:-n_pontos]])


def suavizar_gauss(x, sigma_pontos):
    if sigma_pontos < 0.3:
        return x.copy()
    r = int(np.ceil(3 * sigma_pontos))
    t = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (t / sigma_pontos) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(x, r, mode="edge"), k, mode="valid")


def atraso(x, dz, lam):
    """Resposta de 1ª ordem ao longo da cravação: y' = (x − y)/λ."""
    a = 1.0 - np.exp(-dz / lam)
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y


# ------------------------------------------------------------------ sorteio do equipamento
def sortear_equipamento(rng):
    area = 10.0 if rng.random() < 0.7 else 15.0
    dc = np.sqrt(4 * area * 1e-4 / np.pi)                    # m: 35,7 mm ou 43,7 mm
    return dict(
        area_cm2=area, dc_m=float(dc),
        a=float(rng.uniform(0.70, 0.85)),                      # razão de áreas
        luva_m=0.134 if area == 10.0 else 0.164,
        luva_centro_m=0.10 if area == 10.0 else 0.12,
        fs_alinhado=bool(rng.random() < 0.5),
        pre_furo_m=float(rng.uniform(0.2, 1.0)) if rng.random() < 0.5 else 0.0,
        # u2
        lam_u_m=float(rng.uniform(0.005, 0.03)),
        dessaturado=bool(rng.random() < 0.15),
        dessat_comprimento_m=float(rng.uniform(0.5, 3.0)),
        dessat_atenuacao=float(rng.uniform(0.2, 0.7)),
        dessat_lam_m=float(rng.uniform(0.05, 0.30)),
        # paradas para acréscimo de haste
        com_paradas=bool(rng.random() < 0.7),
        parada_queda_qc=float(rng.uniform(0.0, 0.10)),
        parada_lam_qc_m=float(rng.uniform(0.02, 0.06)),
        parada_dissip=float(rng.uniform(0.1, 0.6)),
        parada_lam_u_m=float(rng.uniform(0.03, 0.12)),
        # ruído (desvio absoluto em kPa e relativo) e resolução
        ruido_qc_abs=float(rng.uniform(5, 20)), ruido_qc_rel=float(rng.uniform(0.003, 0.015)),
        ruido_fs_abs=float(rng.uniform(0.5, 2.0)), ruido_fs_rel=float(rng.uniform(0.01, 0.04)),
        ruido_u2_abs=float(rng.uniform(1.0, 5.0)), ruido_u2_rel=float(rng.uniform(0.005, 0.02)),
        res_qc=float(rng.choice([1.0, 2.0, 5.0])), res_fs=float(rng.choice([0.1, 0.2, 0.5])),
        res_u2=float(rng.choice([0.1, 0.5, 1.0])),
        # deriva de zero ao fim do ensaio (kPa) e transiente térmico inicial
        deriva_qc=float(np.clip(rng.normal(0, 60), -200, 200)),
        deriva_fs=float(np.clip(rng.normal(0, 5), -15, 15)),
        deriva_u2=float(np.clip(rng.normal(0, 10), -30, 30)),
        termico_qc=float(rng.normal(0, 30)), termico_lam_m=float(rng.uniform(0.5, 2.0)),
        # nível d'água informado (medido no furo, com erro)
        erro_na_m=float(rng.normal(0, 0.3)),
    )


# ------------------------------------------------------------------ medição completa
def medir(rng, v, eq, zw, L, ruido=True):
    """Aplica os efeitos de medição ao perfil verdadeiro `v` (grade estendida além de L).

    Devolve dict com qc, fs, u2, qt (kPa) na grade até L; NaN antes do pré-furo.
    `ruido=False` desliga ruído, deriva e quantização (útil nos testes).
    """
    z = v["z"]
    dz = z[1] - z[0]
    z0 = eq["pre_furo_m"]

    # 1) camada fina e transição
    w, idx = pesos_bdj(z, v["qt"], eq["dc_m"], z_topo=z0)
    qt_f = filtrar(w, idx, v["qt"])
    fs_f = filtrar(w, idx, v["fs"])

    # 2) luva de atrito
    fs_f = media_movel(fs_f, eq["luva_m"] / dz)
    if not eq["fs_alinhado"]:
        fs_f = deslocar(fs_f, int(round(eq["luva_centro_m"] / dz)))

    # 3) u2: suavização + atraso; dessaturação abaixo do NA
    u0 = v["u0"]
    du = suavizar_gauss(v["u2"] - u0, 0.5 * eq["dc_m"] / dz)
    lam = np.full_like(z, eq["lam_u_m"])
    if eq["dessaturado"]:
        t = np.clip((z - max(zw, z0)) / eq["dessat_comprimento_m"], 0, 1)
        fator = eq["dessat_atenuacao"] + (1 - eq["dessat_atenuacao"]) * t
        du = np.where(z > zw, du * fator, du)
        lam = np.where((z > zw) & (t < 1), eq["dessat_lam_m"], lam)
    du = _atraso_var(du, dz, lam)
    u2_f = np.where(z > zw, u0 + du, np.minimum(du, 0.0))   # acima do NA: ~0 (ou leve sucção)

    # 4) paradas a cada 1 m de haste
    if eq["com_paradas"]:
        Ic = np.nan_to_num(v["Ic"], nan=2.5)
        fd = np.clip((Ic - 2.2) / 0.7, 0, 1)                 # só onde há excesso de poropressão
        for zs in np.arange(z0 + 1.0, z[-1], 1.0):
            d = z - zs
            m = d >= 0
            ed = np.exp(-d[m] / eq["parada_lam_qc_m"])
            qt_f[m] *= 1.0 - eq["parada_queda_qc"] * fd[m] * ed
            eu = np.exp(-d[m] / eq["parada_lam_u_m"])
            u2_f[m] -= eq["parada_dissip"] * fd[m] * (u2_f[m] - u0[m]) * eu * (z[m] > zw)

    # 5) sensores
    a = eq["a"]
    qc_s = qt_f - (1 - a) * u2_f
    fs_s, u2_s = fs_f.copy(), u2_f.copy()
    if ruido:
        frac = (z - z[0]) / max(z[-1] - z[0], 1e-9)
        qc_s = qc_s + rng.normal(0, 1, len(z)) * np.hypot(eq["ruido_qc_abs"], eq["ruido_qc_rel"] * qc_s)
        fs_s = fs_s + rng.normal(0, 1, len(z)) * np.hypot(eq["ruido_fs_abs"], eq["ruido_fs_rel"] * np.abs(fs_s))
        u2_s = u2_s + rng.normal(0, 1, len(z)) * np.hypot(eq["ruido_u2_abs"], eq["ruido_u2_rel"] * np.abs(u2_s))
        qc_s += eq["deriva_qc"] * frac + eq["termico_qc"] * np.exp(-(z - z0).clip(0) / eq["termico_lam_m"])
        fs_s += eq["deriva_fs"] * frac
        u2_s += eq["deriva_u2"] * frac
        qc_s = np.round(qc_s / eq["res_qc"]) * eq["res_qc"]
        fs_s = np.round(fs_s / eq["res_fs"]) * eq["res_fs"]
        u2_s = np.round(u2_s / eq["res_u2"]) * eq["res_u2"]
    qc_s = np.maximum(qc_s, eq["res_qc"] if ruido else 1.0)
    qt_m = qc_s + (1 - a) * u2_s

    # 6) corta na profundidade final e aplica o pré-furo
    m = z <= L + 1e-9
    out = dict(qc=qc_s[m], fs=fs_s[m], u2=u2_s[m], qt=qt_m[m],
               qt_filtrado=qt_f[m], fs_filtrado=fs_f[m])
    sem = z[m] < z0
    for k in out:
        out[k] = np.where(sem, np.nan, out[k])
    return out


def _atraso_var(x, dz, lam):
    a = 1.0 - np.exp(-dz / lam)
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = y[i - 1] + a[i] * (x[i] - y[i - 1])
    return y
