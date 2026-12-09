# AGENTS.md — Regras do Projeto (COE241 / COS868)

Regras operacionais sempre ativas neste repositório para manter rigor estatístico, código limpo e reprodutibilidade do relatório.

## 1. Documentos de Referência (Ler Antes de Executar)

- [`docs/context.md`](./docs/context.md): contexto da disciplina, regras de entrega (PDF único, prazo 20/12/2026 23:59) e perfil verificado do dataset `data/raw/ndt_tests_corrigido.csv`.
- [`docs/project-spec.md`](./docs/project-spec.md): checklist completo das entregas da Parte 1 e Parte 2.
- [`docs/math-reference.md`](./docs/math-reference.md): fonte única de verdade para fórmulas (Normal–Normal, Beta–Binomial, Gama–Gama e LRT) e mapeamento para Python.
- [`docs/decisions.md`](./docs/decisions.md): decisões metodológicas em aberto/definidas (`D01`–`D06`).
- [`docs/ai-usage-log.md`](./docs/ai-usage-log.md): histórico contínuo para a seção obrigatória de uso de IA.

## 2. Regras de Engenharia e Boas Práticas

- **Lógica em `src/`, notebooks finos:** implementar limpeza, EDA, MLE, Bayes, LRT e gráficos como funções puras e testáveis em `src/`. Notebooks em `notebooks/` devem apenas orquestrar chamadas a `src/`.
- **Simplicidade (`ponytail`):** evitar abstrações especulativas ou frameworks desnecessários; escrever o código mínimo claro, legível e bem tipado que resolve o problema.
- **Sem números mágicos no relatório:** todos os valores numéricos, tabelas e figuras citados em `reports/latex/` e `reports/markdown/` devem ser gerados por scripts em `src/` (exportados para `reports/tables/` e `reports/figures/`).
- **Relatório dual sincronizado:** manter a versão principal em `reports/latex/` (que compila o PDF de entrega) e a versão espelho em `reports/markdown/` consistentes entre si.
- **Dados brutos imutáveis:** nunca editar manualmente arquivos em `data/raw/`. Qualquer tratamento gera artefatos em `data/processed/` via código determinístico.

## 3. Guardrails Estatísticos e de Dados

- **Dataset (`data/raw/ndt_tests_corrigido.csv`):**
  - Tratar valores `< 0` (incluindo `-1.0` e `-0.001` em `rtt_download_sec`) como sentinela ausente (`NaN`).
  - `packet_loss_percent` está na escala `[0, 100]`: dividir por `100` para converter em fração `[0, 1]` antes do Beta–Binomial.
  - Ordenar por `timestamp` antes de qualquer split temporal (o CSV bruto não vem ordenado cronologicamente).
- **`scipy.stats.gamma`:** usa `scale = 1 / beta` (não `rate`) e `floc=0` no ajuste.
- **Variância Normal:** `ddof=0` para $\hat{\sigma}^2_{\text{MLE}}$; `ddof=1` para variância amostral na EDA.
- **LRT:** usar sempre logaritmo natural (`np.log`) e comparar $W_{\text{obs}} > \chi^2_{1, 1-\alpha}$.
- **Preditiva Gama–Gama:** checar $a_n > 1$ (média) e $a_n > 2$ (variância).

## 4. Skills Locais Disponíveis (`.agents/skills/`)

- `ponytail`: manter código e diffs enxutos, sem overengineering.
- `tdd`: fluxo red-green-refactor com dados sintéticos para validar implementações estatísticas em `tests/`.
- `grill-me` / `grilling`: alinhar e fechar decisões metodológicas (`docs/decisions.md`) antes de codar.
- `handoff`: resumir estado e decisões ao trocar de sessão entre fases do trabalho.
- `teach`: revisar passo a passo as derivações teóricas (posterior, preditiva, LRT).
- `probest-math-verify`: verificação de parametrizações, domínios e testes sintéticos.
- `publication-plots`: padrão visual e de nomenclatura para gráficos em `reports/figures/`.
- `ai-usage-log`: atualização contínua de `docs/ai-usage-log.md` ao fim de cada marco.
