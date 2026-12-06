> Manual técnico original do repositório (antes era o README da raiz). O README da raiz agora traz a introdução e o rascunho do artigo.

# dados-sim-cptu — CPTu sintético pela inversão do ábaco SBTn

Banco de **perfis de CPTu (qc, fs, u2)** gerados de forma que cada ponto caia, de propósito, numa zona
conhecida do ábaco **SBTn de Robertson**. Como a estratigrafia e o estado do solo são conhecidos, cada perfil
sai **rotulado** com a zona SBTn (Robertson 1990), a classe de comportamento de Robertson (2016), su, OCR,
Dr e St, pronto para treinar um classificador de estratigrafia.

O que torna o banco útil para ML é que o "medido" **não** é a verdade. Ele passa pelos efeitos que atrapalham
a interpretação de um ensaio real:

1. **transição e camada fina**: o cone "sente" o solo de 10 a 30 cm acima e abaixo da ponta
   (modelo de Boulanger & DeJong 2018);
2. **luva de atrito** com comprimento e distância da ponta reais, com e sem alinhamento de profundidade;
3. **u2 com atraso e dessaturação** do filtro, **paradas para emenda de haste** a cada 1 m;
4. **ruído, resolução e deriva de zero** dos sensores, transiente térmico e **pré-furo**.

Fundamentação: Robertson (1990, 2009, 2016, 2021/2022); Robertson & Wride (1998); Robertson & Cabal (2010, 2022);
Ladd & Foott (1974, SHANSEP); Kulhawy & Mayne (1990); Boulanger & DeJong (2018). Referências completas no fim.

---

## Como usar (Windows)

| arquivo | o que faz |
|---|---|
| `0_instalar.bat` | instala numpy, scipy, pandas, matplotlib, scikit-learn, tabulate e pytest |
| `1_exemplo_um_perfil.bat` | gera **um** perfil, lista as camadas e abre `saida/exemplo_perfil.png` (+ CSV) |
| `2_gerar_banco.bat` | gera o banco (padrão: 1000 perfis, ~1,3 milhão de pontos) em todos os núcleos |
| `3_analisar.bat` | figuras F1–F7 em `saida/figuras/` e tabelas em `saida/resumo.md` |
| `4_testes.bat` | verificações físicas e de consistência do modelo |
| `5_atualizar_github.bat` | envia as mudanças da pasta para o GitHub (na 1ª vez liga a pasta ao repositório) |
| `RODAR_TUDO.bat` | testes → exemplo → banco → análises, em sequência |

Pela linha de comando: `python gerar_banco.py --help`, `python exemplo.py --id 16`,
`python analisar.py --sem-curva` (pula a curva de aprendizado, que é a parte mais demorada).

Velocidade: cerca de 25 perfis/s por núcleo. 1000 perfis levam menos de 1 min; a análise completa leva de 10 a 20 min
(o classificador é treinado 7 vezes por causa da curva de aprendizado).

---

## O modelo, passo a passo

### 1. Estratigrafia

- Profundidade final de 10 a 40 m, registro a cada **2 cm**, NA de 0 a 6 m.
- Três **cenários geológicos** com pesos diferentes para as zonas: `costeiro_mole`, `aluvial_intercalado` e
  `sobreadensado_rigido`.
- As camadas são sorteadas de cima para baixo por uma cadeia de Markov: nunca repete a zona anterior e prefere
  vizinhos no ábaco (sequências graduais), com 40% de chance de "salto" (areia sobre argila mole, por exemplo).
  Orgânicos e finos sensíveis ficam mais rasos, e areias muito rijas/cimentadas ficam mais profundas.
- **Camadas finas:** de 10% a 35% das camadas (sorteado por perfil) têm de 4 a 40 cm. As demais seguem uma
  lognormal (mediana de 1,5 a 2 m, entre 0,4 e 8 m).

### 2. Estado de cada camada → qt, fs, u2 (a "inversão" do ábaco)

Cada camada recebe uma **zona-alvo** e dois ingredientes independentes: o **tipo** de solo (o Ic-alvo) e o
**estado**, que define a resistência.

**Finos** (zonas 1, 2, 3, 4 e 9): comportamento não drenado.

```
OCR(z)  = (σ'v0·OCR_base + Δσ'p) / σ'v0            crosta pré-adensada: o OCR cai com a profundidade
su      = S · OCR^m · σ'v0                          SHANSEP (S 0,18–0,42; m 0,75–0,88)
qt − σv0 = Nkt · su                                 Nkt ~ N(14; 2,5), de 8 a 20
```

**Grossos** (zonas 5, 6, 7 e 8): comportamento drenado.

```
Qtn,cs = 305 · QC · OCR^0,18 · QA · Dr²             Kulhawy & Mayne (1990): compressibilidade, OCR, envelhecimento
Qtn    = Qtn,cs / Kc(Ic)                            areia limpa equivalente: Kc = 1 (Ic ≤ 1,7);
                                                    Kc ≈ 15 − 14/[1 + (Ic/2,95)^11] (Ic ≤ 3,0)
                                                    Robertson (2021/2022), conforme o CPT Guide (2022)
qt − σv0 = Qtn · pa · (σ'v0/pa)^n                   com n = 0,381·Ic + 0,05·σ'v0/pa − 0,15 ≤ 1  (Robertson 2009)
```

**Inversão de Ic → Fr.** Com Qtn e Ic conhecidos, a definição de Ic

```
Ic = [(3,47 − log Qtn)² + (log Fr + 1,22)²]^0,5
```

é resolvida para Fr: `log Fr = √[Ic² − (3,47 − log Qtn)²] − 1,22`. Então `fs = Fr·(qt − σv0)/100`.
No fino sensível (zona 1), Fr vem da sensibilidade: `Fr = 7,1/St` (Robertson 2009).

**Poropressão.** Bq "não drenado" cai com o OCR (`Bq = Bq_NC − b·log OCR`, de modo que argilas muito
sobreadensadas ficam com Bq ≈ 0 ou negativo). Em grossos drenados, Δu ≈ 0 (Bq drenado entre −0,0015 e +0,001). A drenagem é parcial em função de Ic:
`fd = (Ic − 2,2)/0,7`, limitado a [0, 1], e `Bq = fd·Bq_u + (1 − fd)·Bq_drenado`.
Assim `u2 = u0 + Bq·(qt − σv0)`, com u2 = 0 acima do NA e u2 ≥ −90 kPa (cavitação).

**Amostragem por rejeição.** Os parâmetros são sorteados até que o ponto no meio da camada caia na zona-alvo
e dentro de faixas usuais de campo (qt ≤ 50 MPa, fs ≤ 800 kPa e uma faixa de Fr por zona, que evita cantos do
ábaco onde solos reais quase não caem). Se a zona for impossível naquela profundidade, outra zona é sorteada.

**Variabilidade natural.** Dentro da camada, qt − σv0 e Fr variam por um campo lognormal correlacionado
(CV de 4–12% e 5–15%, comprimento de correlação de 0,2 a 0,8 m).

**Rótulos de classe.** São dois, ambos recalculados a partir dos valores verdadeiros:

- `sbtn`: zona 1–9 de Robertson (1990). Zonas 2–7 pelos limites de Ic (Robertson & Wride 1998); zonas 1, 8 e 9
  por ajustes aproximados das curvas da figura de 1990 (ver Limitações).
- `sbt2016`: classe 1–7 de Robertson (2016, Fig. 4), toda definida por equações publicadas:
  `IB = 100(Qtn + 10)/(Qtn·Fr + 70)` (> 32 arenoso, 22–32 transicional, < 22 argiloso),
  `CD = (Qtn − 11)(1 + 0,06Fr)^17` (> 70 dilatante) e CCS onde Qtn < 10 e Fr < 2% (St > ~3,5).
  Classes: 1 CCS, 2 CC, 3 CD, 4 TC, 5 TD, 6 SC, 7 SD.

**Rótulo SBTn 1990.** O SBTn de cada ponto é **recalculado pelo ábaco** a partir dos valores verdadeiros (σv0 e u0
verdadeiros). Rótulo e sinal nunca se contradizem. Cerca de 94% dos pontos ficam na zona-alvo da camada; o
resto está perto das fronteiras do ábaco por causa da variabilidade. Os dois rótulos ficam no banco:
`sbtn` (ponto) e `zona_camada` (unidade geológica).

### 3. Do verdadeiro ao medido

**Camada fina e transição** (Boulanger & DeJong 2018), convolução na janela de ±30 diâmetros (dc):

```
z'   = (z − z_ponta)/dc                                    (positivo abaixo da ponta)
w1   = C1 / [1 + |z'/z'50|^mz]
C1   = 1 abaixo da ponta ;  1 + z'/8 entre −4 e 0 ;  0,5 acima de −4 dc
z'50 = 1 + 2·(C2·z'50,ref − 1)·[1 − 1/(1 + (qt_ponta/qt(z'))^m50)],   C2 = 1 abaixo, 0,8 acima
w2   = √{2 / [1 + (qt(z')/qt_ponta)^mq]}                   (o solo mais fraco pesa mais)
qt_medido(z) = Σ w1·w2·qt / Σ w1·w2
```

z'50,ref = 4, mz = 3, m50 = 0,5, mq = 2 (eqs. 3–8 do artigo, conferidas no original). O fs passa pelos mesmos
pesos e depois pela média ao longo da luva. **Isso é uma hipótese do gerador:** B&DJ não propõem um filtro para o
fs; observam que o fs é mais sensível a camadas finas que o qt e obtêm o fs corrigido a partir do qt, mantendo o
par (Q, F) na mesma linha radial do Ic.

| efeito | como entra | faixa sorteada |
|---|---|---|
| cone | 10 cm² (70%) ou 15 cm² | dc = 35,7 ou 43,7 mm |
| razão de áreas | qc = qt − (1 − a)·u2 | a = 0,70–0,85 |
| luva | média em 134/164 mm, centro 0,10/0,12 m acima da ponta | 50% alinhado à ponta pelo "software" |
| u2 | suavização ≈ 0,5 dc + atraso de 1ª ordem | λ = 0,5–3 cm |
| dessaturação | 15% dos perfis: Δu atenuado (20–70%) e lento logo abaixo do NA | recupera em 0,5–3 m |
| paradas de haste | a cada 1 m: qc cai até 10% e Δu dissipa 10–60%, recuperando em poucos cm | 70% dos perfis |
| ruído | gaussiano, absoluto + relativo | qc 5–20 kPa + 0,3–1,5%; fs 0,5–2 kPa + 1–4%; u2 1–5 kPa + 0,5–2% |
| resolução | quantização | qc 1–5 kPa; fs 0,1–0,5 kPa; u2 0,1–1 kPa |
| deriva de zero | linear até o fim do ensaio | qc ±60 kPa (máx. 200); fs ±5; u2 ±10 |
| transiente térmico | exponencial no início do ensaio | qc ±30 kPa, 0,5–2 m |
| pré-furo | sem dado no topo | 50% dos perfis, 0,2–1,0 m |
| NA informado | o "engenheiro" conhece o NA com erro | ±0,3 m |

### 4. Interpretação de rotina (o baseline)

`cptu_sim/interpretacao.py` faz o que um engenheiro faria **sem conhecer a verdade**: γ pelo CPT
(Robertson & Cabal 2010), u0 pelo NA informado, Qtn/Fr/Bq/Ic iterativos, zona no ábaco,
`su = qn/14`, `OCR = 0,33·Qt` (finos) e `Dr = √(Kc·Qtn/350)` (grossos, forma recomendada no CPT Guide).

**Rótulo recomendado para o artigo:** `sbt2016`. O Guide to CPT (2022) usa o ábaco de Robertson (2016) em todo o
texto e diz que o Ic não se aplica às zonas 1, 8 e 9 do ábaco de 1990.

---

## Arquivos gerados (`saida/`)

- **`perfis_cptu.npz`**: matrizes [n_perfis × 2000] (40 m a cada 2 cm, NaN depois do fim do perfil e no pré-furo):
  - medido: `qc_kPa`, `fs_kPa`, `u2_kPa`, `qt_kPa`;
  - verdade: `qt_verd_kPa`, `fs_verd_kPa`, `u2_verd_kPa`, `sv0_kPa`, `u0_kPa`, `gamma_kN_m3`, `Ic_verd`,
    `Qtn_verd`, `Fr_verd`, `Bq_verd`;
  - **rótulos**: `sbtn` (zona do ponto, 1990), `sbt2016` (classe 2016), `zona_camada`, `id_camada`, `su_kPa` (só finos), `OCR`,
    `Dr` (só grossos), `St` (só finos, pela relação 7,1/Fr);
  - baseline: `Ic_med`, `Qtn_med`, `Fr_med`, `Bq_med`, `sbtn_med`, `sbt2016_med`, `su_med_kPa`, `OCR_med`, `Dr_med`;
  - auxiliares: `dist_fronteira_m`, `espessura_camada_m`, `z_m`, `id`, `n_pontos`, `divisao`, `nomes_zona`.
- **`perfis.csv`** (`;` e vírgula decimal, abre no Excel): uma linha por perfil com cenário, NA, cone,
  razão de áreas, ruídos, derivas, flags (pré-furo, dessaturado, paradas, fs alinhado), semente e **`divisao`**.
- **`camadas.csv`**: uma linha por camada com topo, base, espessura, zona-alvo, `fina` e todos os parâmetros
  sorteados (S, m, OCR_base, Nkt, Dr, QC, QA, cimentação, Ic-alvo, Bq...).
- **`log_execucao.txt`**: tempo, perfis/s, pontos por zona e acerto do ábaco em cada geração.

Para ler em Python:

```python
from cptu_sim.banco import carregar, tabela_pontos
d, meta = carregar("saida")
df = tabela_pontos(d, meta, divisoes=["treino"])   # uma linha por ponto medido
```

### Amostragem para machine learning

- **Divisão por perfil** 80/10/10 (treino/validação/teste), estratificada por cenário, na coluna `divisao`.
  Pontos do mesmo perfil **nunca** ficam em conjuntos diferentes (evita vazamento por autocorrelação).
- **Semente por perfil** (`SeedSequence([semente, id])`): o banco é reprodutível e paralelo, e
  `gerar_perfil(semente, id)` refaz qualquer perfil.
- As zonas raras (orgânico, SA/cimentados) têm peso maior no sorteio; mesmo assim o banco não é perfeitamente
  balanceado, por isso as métricas principais são o **acerto balanceado** e o **F1 macro**.

## Análises (`analisar.py`)

| figura | conteúdo |
|---|---|
| F1 | pontos verdadeiros no ábaco Qtn–Fr com as fronteiras (confere a inversão) |
| F2 | distribuição das zonas e das espessuras |
| F3 | efeito de camada fina: qt medido/verdadeiro × espessura/dc, rígida em mole e mole em rígida |
| F4 | matrizes de confusão: ábaco nos dados medidos × classificador (SBTn 1990) |
| F4b | o mesmo para as 7 classes de Robertson (2016) |
| F5 | acerto × espessura da camada e × distância à fronteira |
| F6 | su (Nkt = 14), OCR (0,33·Qt) e Dr (Kulhawy & Mayne) contra a verdade |
| F7 | curva de aprendizado: F1 macro × nº de perfis de treino |

O classificador de referência é um `HistGradientBoostingClassifier` (com pesos balanceados) que usa, em cada
ponto, log qt, log fs, Rf, Bq, Ic, Qtn, Fr, z e área do cone, mais médias, desvios e extremos em janelas móveis
de 5, 15 e 41 pontos (10, 30 e 82 cm). É um ponto de partida para o artigo, não o modelo final.

### Resultados iniciais (1000 perfis, semente 2026, teste = 100 perfis / 130 mil pontos)

Rodada de 01/12/2026, com o z'50 de Boulanger & DeJong corrigido, o Kc atualizado e o Dr de rotina do CPT Guide.

| rótulo | método | acerto | acerto balanceado | F1 macro | camadas < 40 cm |
|---|---|---|---|---|---|
| **SBT 2016 (7 classes)** | ábaco nos dados medidos | 87,2% | 84,4% | 84,2% | — |
| **SBT 2016 (7 classes)** | classificador | 89,4% | 88,1% | 87,0% | — |
| SBTn 1990 (9 zonas) | ábaco nos dados medidos | 82,8% | 79,5% | 81,9% | 52,9% |
| SBTn 1990 (9 zonas) | classificador (gradient boosting + janelas) | 90,4% | 90,8% | 90,3% | 65,9% |

- O ábaco de 1990 erra mais o **fino sensível** (recall de 55%, confundido com argila), o **orgânico** (70%) e a
  **areia densa** (73%, que perde pico em camadas finas). O classificador leva esses três para 84–96%.
- **Camada fina** (F3): uma camada rígida em solo mole com menos de 5 dc (~18 cm) é lida com ~39% do qt
  verdadeiro, com 5–10 dc com ~65% e só passa de 95% acima de ~20 dc. Uma camada mole em solo rígido é resolvida
  bem melhor (1,5× o valor verdadeiro abaixo de 5 dc e ~1,0 acima de 10 dc), como descrevem Boulanger & DeJong.
- **Curva de aprendizado** (F7): F1 macro de 84% com 10 perfis, 90% com 100 e 90–91% com 200–800. Acima de
  ~200 perfis o ganho é pequeno para este classificador; modelos com mais capacidade (redes 1D) podem aproveitar mais.
- **Correlações de rotina** (F6): su com Nkt = 14 fica dentro de ±30% em 81% dos pontos; OCR = 0,33·Qt
  em 58%; Dr = √(Qtn,cs/350) com erro absoluto < 0,10 em 82% (viés de +0,02).

## Verificações (`testes/`)

1. Pontos conhecidos caem nas zonas certas do ábaco.
2. A inversão Ic → Fr é exata.
3. A normalização iterativa recupera Qtn e Ic do ponto gerado.
4. Toda camada aceita está na zona-alvo no ponto médio.
5. Filtro de Boulanger & DeJong: perfil homogêneo não muda e os pesos somam 1.
6. Camada rígida fina (10 cm) é subestimada; o meio de uma camada de 3 m é recuperado (> 98%).
7. O termo w2 puxa a leitura para o solo mais fraco.
8. Sem ruído, qt = qc + (1 − a)·u2; a mesma semente gera o mesmo perfil.
9. Sem efeito de cone nem ruído, o medido reproduz a verdade.
10. Rótulos coerentes: su só em finos, Dr só em grossos, OCR ≥ 1, qt > σv0, fs > 0 e u2 ≈ u0 em areia limpa.
11. z'50 de B&DJ: solo mais fraco abaixo da ponta é sentido mais longe (direção da eq. 7).
12. Pontos conhecidos caem nas classes certas de Robertson (2016).
13. Kc do CPT Guide: 1 em areia limpa, contínuo em Ic = 1,7, igual a 8 em Ic = 2,95, crescente e limitado a Ic = 3,0.

## Limitações (para escrever no artigo)

- **Rótulos condicionados ao ábaco.** O SBTn é *comportamento*, não granulometria. O banco ensina o classificador
  a reproduzir o ábaco aplicado ao solo sem efeitos de medição. Para "SUCS verdadeira" seria preciso um modelo
  granulometria → resposta do cone, que não existe de forma confiável.
- **Fronteiras das zonas 1, 8 e 9 (1990)**: são ajustes aproximados das curvas da figura de Robertson (1990),
  como costumam aparecer em software. **Não estão em Robertson (2010), Robertson (2016) nem no Guide to CPT
  (7ª ed., 2022)** (conferido nos três). O guia diz explicitamente que o índice Ic não se aplica às zonas 1, 8 e 9
  e passa a usar, em todo o texto, o ábaco de Robertson (2016). **Por isso o rótulo principal do artigo deve ser o
  `sbt2016`**; o `sbtn` de 1990 fica como comparação, com as zonas 1, 8 e 9 descritas como aproximação gráfica.
- As equações do filtro de Boulanger & DeJong (2018) foram conferidas no original (eqs. 3–8). Uma versão anterior
  do código tinha a razão de qt do z'50 invertida; corrigida em 01/12/2026.
- Solos residuais e saprolíticos (comuns no Brasil) **não** seguem o ábaco de solos sedimentares; o banco não os
  representa. Uma validação com sondagens brasileiras tende a cair nas zonas 8/9 ou fora delas.
- O filtro de camada fina é calibrado para areias/argilas (B&DJ); não há efeito de inclinação da haste, atrito
  das hastes nem desvio de verticalidade.
- O St vem de 7,1/Fr (não é independente do sinal); o su verdadeiro inclui a variabilidade do qt; o Dr dos
  grossos segue Kulhawy & Mayne, então a análise F6 do Dr mede só o efeito da medição e do QC/QA/OCR.
- Pressão neutra hidrostática (sem artesianismo nem rebaixamento) e u2 = 0 acima do NA (sem sucção na crosta).

## Estrutura

```
cptu_sim/
  sbtn.py           ábaco: Qtn, Fr, Bq, Ic, zonas 1–9, Kc, γ pelo CPT e as funções inversas
  geologia.py       cenários, camadas (Markov), parâmetros de estado, perfil verdadeiro
  medicao.py        camada fina (B&DJ), luva, u2, paradas, ruído, deriva, pré-furo
  interpretacao.py  interpretação de rotina dos dados medidos (baseline)
  perfil.py         gera um perfil completo (verdade + medido + interpretado)
  banco.py          geração em paralelo, gravação e leitura em formato de tabela
exemplo.py  gerar_banco.py  analisar.py
testes/test_modelo.py
```

## Referências

- Boulanger, R.W. & DeJong, J.T. (2018). Inverse filtering procedure to correct cone penetration data for
  thin-layer and transition effects. In: Hicks, Pisanò & Peuchen (eds.), *Cone Penetration Testing 2018*,
  Delft University of Technology / CRC Press, p. 25–44.
- Kulhawy, F.H. & Mayne, P.W. (1990). *Manual on estimating soil properties for foundation design*. EPRI EL-6800.
- Ladd, C.C. & Foott, R. (1974). New design procedure for stability of soft clays. *J. Geotech. Eng. Div.*, ASCE, 100(GT7).
- Robertson, P.K. (1990). Soil classification using the cone penetration test. *Can. Geotech. J.*, 27(1), 151–158.
- Robertson, P.K. (2009). Interpretation of cone penetration tests — a unified approach. *Can. Geotech. J.*, 46(11), 1337–1355.
- Robertson, P.K. (2010). Soil behaviour type from the CPT: an update. *2nd Int. Symp. on Cone Penetration Testing
  (CPT'10)*, Huntington Beach (ábaco não normalizado; não contém as fronteiras das zonas 1, 8 e 9).
- Robertson, P.K. (2016). Cone penetration test (CPT)-based soil behaviour type (SBT) classification system — an
  update. *Can. Geotech. J.*, 53(12), 1910–1927. doi:10.1139/cgj-2016-0044
- Robertson, P.K. & Cabal, K.L. (2010). Estimating soil unit weight from CPT. *CPT'10*, Huntington Beach.
- Robertson, P.K. & Cabal, K.L. (2022). *Guide to Cone Penetration Testing for Geotechnical Engineering*,
  7th ed. Gregg Drilling LLC, Signal Hill, California (γ, n, Nkt, k = 0,33, St ≈ 7/Fr, Dr² = Qtn,cs/350, IB, CD e o Kc atualizado
  de Robertson 2021/2022 conferidos aqui).
- Robertson, P.K. & Wride, C.E. (1998). Evaluating cyclic liquefaction potential using the cone penetration test.
  *Can. Geotech. J.*, 35(3), 442–459.

As referências de 1990, 2009, Kulhawy & Mayne, Ladd & Foott e Robertson & Wride foram escritas de memória:
conferir volume e páginas antes de publicar.

## Próximos passos sugeridos

- Validar o classificador treinado no sintético em CPTu reais públicos (base holandesa BRO, USGS).
- Testar redes 1D (CNN/U-Net sobre o perfil inteiro) contra o gradient boosting com janelas.
- Regressão de su, OCR e Dr com incerteza; e a inversão de Boulanger & DeJong como pré-processamento.
- Ensaios de dissipação sintéticos (Teh & Houlsby) no mesmo banco, para t50 e ch.
