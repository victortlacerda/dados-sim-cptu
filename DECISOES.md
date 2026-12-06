# Registro de decisões — dados-sim-cptu

Cada entrada diz **o que** foi decidido, **por quê** e **onde** está no repositório.

### D01 — Gerar o sinal pela inversão do ábaco SBTn (Ic, Qtn, Fr, Bq)
- **Por quê:** garante rótulo conhecido em cada ponto
- **Onde:** `cptu_sim/sbtn.py`

### D02 — Filtro de camada fina de Boulanger & DeJong (2018), eq. 7 com razão qt ponta/vizinho
- **Por quê:** efeito de transição realista
- **Onde:** `cptu_sim/medicao.py`; commit de 01/12

### D03 — Dr de rotina por Qtn,cs/350 e SBT 2016 como rótulo recomendado
- **Por quê:** conferência com o Guide to CPT (7ª ed.)
- **Onde:** commits de 01/12

### D04 — Kc atualizado de Robertson (2021/2022)
- **Por quê:** versão atual do Guide to CPT
- **Onde:** commit de 01/12

### D05 — Divisão treino/teste por perfil (não por ponto)
- **Por quê:** evita vazamento entre pontos vizinhos
- **Onde:** `analisar.py`

### D06 — `perfis_cptu.npz` (88 MB) e `camadas.csv` ficam fora do Git
- **Por quê:** regeneráveis pela semente
- **Onde:** `.gitignore`

### D07 — Estrutura padrão da série artigos-dados (README = introdução + rascunho do artigo; ROADMAP.md; DECISOES.md; docs/; figuras/; referencias/)
- **Por quê:** deixar todos os repositórios com a mesma cara e o artigo pronto para preencher no formato COBRAMSEG 2026
- **Onde:** raiz do repositório; regras em docs/COBRAMSEG2026.md

### D08 — O README técnico anterior foi preservado em docs/README_tecnico.md (links corrigidos)
- **Por quê:** o README da raiz passou a ser o texto do artigo; o manual de uso continua disponível
- **Onde:** docs/README_tecnico.md

### D09 — figuras/ guarda cópias numeradas na ordem do artigo; os scripts não foram alterados
- **Por quê:** organizar as imagens sem arriscar quebrar caminhos dos scripts já validados
- **Onde:** figuras/README.md (índice com legenda, origem e script) e organizar_figuras.py
