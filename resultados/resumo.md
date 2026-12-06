# dados-sim-cptu — resumo das análises

Gerado em 2026-12-02 12:30 | 1000 perfis | teste: 100 perfis, 130555 pontos | treino: 800 perfis (500851 pontos, 1 a cada 2)

## Classificação SBTn (conjunto de teste, separado por perfil)

| método | acerto | acerto balanceado | F1 macro | acerto em camadas < 40 cm |
|---|---|---|---|---|
| ábaco nos dados medidos | 82.8% | 79.5% | 81.9% | 52.9% |
| classificador (HistGradientBoosting) | 90.4% | 90.8% | 90.3% | 66.7% |

## Classificação SBT de Robertson (2016) — 7 classes, fronteiras publicadas (IB, CD, Fr < 2%)

| método | acerto | acerto balanceado | F1 macro |
|---|---|---|---|
| ábaco 2016 nos dados medidos | 87.2% | 84.4% | 84.2% |
| classificador | 90.6% | 89.2% | 88.5% |

### Recall por zona (SBTn 1990)

| zona            |   pontos_teste |   recall_abaco |   recall_ml |
|:----------------|---------------:|---------------:|------------:|
| 1 fino sensível |          11163 |           55.1 |        93.9 |
| 2 orgânico      |           4817 |           69.8 |        96   |
| 3 argila        |          23093 |           88.1 |        87.2 |
| 4 mist. siltosa |          25345 |           84.4 |        88.9 |
| 5 mist. arenosa |          16926 |           89.2 |        91.6 |
| 6 areia         |          23728 |           92.1 |        94   |
| 7 areia densa   |          10766 |           72.6 |        84.8 |
| 8 areia rija/SA |           6069 |           80.7 |        88.8 |
| 9 fino rijo/SA  |           8648 |           83.1 |        91.7 |

## Efeito de camada fina (F3)

7675 camadas < 1,5 m analisadas. Mediana de qt medido/qt verdadeiro:

- rígida em mole (contraste > 3), h/dc 0–5: 0.39 (405 camadas)
- rígida em mole (contraste > 3), h/dc 5–10: 0.65 (468 camadas)
- rígida em mole (contraste > 3), h/dc 10–20: 0.85 (447 camadas)
- rígida em mole (contraste > 3), h/dc 20–45: 0.98 (1024 camadas)
- mole em rígida (contraste < 1/3), h/dc 0–5: 1.51 (366 camadas)
- mole em rígida (contraste < 1/3), h/dc 5–10: 1.08 (475 camadas)
- mole em rígida (contraste < 1/3), h/dc 10–20: 0.99 (254 camadas)
- mole em rígida (contraste < 1/3), h/dc 20–45: 0.93 (782 camadas)

## Parâmetros por correlações de rotina (F6)

- **su_kPa**: vies_log10=-0.004, dispersao_log10=0.117, dentro_30pct=0.812
- **OCR**: vies_log10=0.041, dispersao_log10=0.179, dentro_30pct=0.582
- **Dr**: vies=0.015, desvio=0.088, dentro_0_1=0.819

## Curva de aprendizado (F7)

|   n_perfis |   acerto |   acerto_balanceado |   f1_macro |
|-----------:|---------:|--------------------:|-----------:|
|         10 |   0.8471 |              0.8452 |     0.8429 |
|         25 |   0.8633 |              0.8653 |     0.8618 |
|         50 |   0.8789 |              0.8819 |     0.8784 |
|        100 |   0.8968 |              0.8954 |     0.8966 |
|        200 |   0.9031 |              0.9023 |     0.9023 |
|        400 |   0.9058 |              0.9051 |     0.9059 |
|        800 |   0.904  |              0.9077 |     0.9029 |

Tempo da análise: 1708 s
