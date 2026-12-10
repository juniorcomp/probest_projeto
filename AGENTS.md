# AGENTS.md — Regras do Projeto (COE241 / COS868)

Regras operacionais sempre ativas neste repositório para manter rigor estatístico, código limpo, versionamento rastreável e reprodutibilidade integral do relatório.

## 1. Documentos de Referência (Ler Antes de Executar)

- [`docs/context.md`](./docs/context.md): contexto da disciplina, regras de entrega (PDF único, prazo 20/12/2026 23:59) e perfil verificado do dataset `data/raw/ndt_tests_corrigido.csv`.
- [`docs/project-spec.md`](./docs/project-spec.md): checklist completo das entregas da Parte 1 e Parte 2.
- [`docs/math-reference.md`](./docs/math-reference.md): fonte única de verdade para fórmulas (Normal–Normal, Beta–Binomial, Gama–Gama e LRT) e mapeamento para Python.
- [`docs/decisions.md`](./docs/decisions.md): decisões metodológicas em aberto/definidas (`D01`–`D09`).
- [`docs/ai-usage-log.md`](./docs/ai-usage-log.md): histórico contínuo para a seção obrigatória de uso de IA.
- [`docs/prompt-decisions-log.md`](./docs/prompt-decisions-log.md): histórico cronológico das decisões e alternativas discutidas durante os prompts.
- [`README.md`](./README.md): guia de reprodução do projeto (será o ponto de entrada do link de código entregue no relatório).

## 2. Regras de Engenharia e Boas Práticas de Programação

- **Lógica em `src/`, notebooks finos:** implementar limpeza, EDA, MLE, Bayes, LRT, tabelas e gráficos como funções puras e testáveis em `src/`. Notebooks em `notebooks/` devem apenas orquestrar chamadas a `src/` e nunca conter lógica de negócio duplicada.
- **Simplicidade (`ponytail`):** evitar abstrações especulativas, classes desnecessárias ou frameworks pesados; escrever o código mínimo, claro e legível que resolve o problema.
- **Tipagem e contratos explícitos:** usar *type hints* em todas as funções públicas de `src/` e docstrings objetivas (padrão NumPy ou Google) declarando **unidades** (`bps`, `s`, fração `[0, 1]`) e **parametrizações** (`rate` vs. `scale`).
- **Imutabilidade de dados e DataFrames:** nunca editar manualmente arquivos em `data/raw/` e evitar mutação silenciosa de DataFrames em funções (usar `.copy()` quando modificar colunas). Todo tratamento gera artefatos em `data/processed/` via código determinístico.
- **Reprodutibilidade de ponta a ponta:**
  - Fixar sementes (`SEED = 42`) em qualquer rotina estocástica (ex.: dados sintéticos em testes).
  - Manter dependências travadas em `pyproject.toml` / `requirements.txt` com versão do Python explícita.
  - Garantir execução limpa via comando único (ex.: `make all` ou `python -m src.pipeline`) que regenera tabelas e figuras do zero.
- **Qualidade, lint e testes:**
  - Rodar `ruff check` e `ruff format` antes de finalizar alterações em `src/` e `tests/`.
  - Cobrir toda função estatística em `tests/` com `pytest` usando dados sintéticos de parâmetros conhecidos (recuperação de $\hat{\theta}_{\text{MLE}}$, atualização conjugada, comportamento do LRT sob $H_0$ e $H_1$) e casos de borda (valores negativos, `NaN`, perda `0%`/`100%`, amostras vazias).
  - Não deixar `print()` de debug em `src/`; retornar estruturas tipadas (`dict`, `dataclass`, `DataFrame`).
- **Sem números mágicos no relatório:** todos os valores numéricos, tabelas e figuras citados em `reports/latex/` e `reports/markdown/` devem ser gerados por scripts em `src/` e exportados para `reports/tables/` e `reports/figures/`.
- **Relatório dual sincronizado:** manter a versão principal em `reports/latex/` (que compila o PDF de entrega) e a versão espelho em `reports/markdown/` consistentes entre si.

## 3. Versionamento e Fluxo Git / GitHub

- **Proteção da `main`:** manter `main` sempre funcional (testes passando e LaTeX compilando). Desenvolver cada etapa em branch dedicada: `feat/eda`, `feat/mle`, `feat/bayes`, `feat/lrt`, `docs/report-part1`, `fix/<escopo>`.
- **Conventional Commits e atomicidade estrita:** fazer commits pequenos, autocontidos e no imperativo, com **1 objetivo lógico por commit**:
  - Nunca misturar no mesmo commit código funcional (`feat`/`fix`), reformatação/lint de arquivos não relacionados (`style`/`chore`), análise/documentação/ADRs (`docs`) e alterações de governança (`AGENTS.md`, logs).
  - Usar `git add` seletivo por arquivo ou trecho (evitar `git add -A` cego quando houver mudanças de escopos distintos), rodar `ruff format` nos arquivos alterados antes de commitar e manter o título no imperativo com até ~72 caracteres seguindo o padrão:
    - `feat(mle): implementa ajuste Gamma e QQ-plot diagnóstico`
    - `fix(data): trata sentinelas negativos em rtt_download_sec`
    - `test(bayes): valida recuperação de parâmetros na preditiva Beta-Binomial`
    - `docs(report): adiciona derivação analítica do LRT para throughput`
    - `refactor(...)`, `chore(...)`, `style(...)`.
- **Higiene de repositório (`.gitignore`):** nunca versionar `.venv/`, `__pycache__/`, `.pytest_cache/`, `.ipynb_checkpoints/`, arquivos temporários de LaTeX (`*.aux`, `*.log`, `*.out`, `*.toc`, `*.fls`, `*.fdb_latexmk`, `*.synctex.gz`), `.env` ou arquivos de sistema (`.DS_Store`, `Thumbs.db`).
- **Notebooks e binários no Git:** limpar outputs pesados/desnecessários dos notebooks antes de commitar (ou usar `nbstripout`) para manter diffs legíveis. Evitar commitar PDFs compilados a cada ajuste menor — atualizar o PDF final apenas em marcos ou releases.
- **Pull Requests, Issues e Tags de marco:**
  - Vincular issues no corpo da PR com `Closes #N` / `Fixes #N` e **não fechar issues manualmente antes do merge na `main`**; manter os checkboxes das issues atualizados.
  - Revisar o próprio diff antes de abrir ou mesclar na `main` (conferindo `pytest`, `ruff`, inspeção visual das figuras e `docs/ai-usage-log.md`).
  - Marcar entregas intermediárias com tags semânticas (`v0.1-eda`, `v0.2-mle`, `v0.3-bayes`, `v0.4-lrt`, `v1.0-entrega`).
- **Prontidão para avaliação pública:** como o link do repositório é obrigatório no relatório, manter `README.md` atualizado com estrutura de pastas, comandos de instalação, execução do pipeline, testes e compilação do PDF.

## 4. Guardrails Estatísticos e de Dados

- **Dataset (`data/raw/ndt_tests_corrigido.csv`):**
  - Tratar valores `< 0` (incluindo `-1.0` e `-0.001` em `rtt_download_sec`) como sentinela ausente (`NaN`).
  - `packet_loss_percent` está na escala `[0, 100]`: dividir por `100` para converter em fração `[0, 1]` antes do Beta–Binomial.
  - Ordenar por `timestamp` antes de qualquer split temporal (o CSV bruto não vem ordenado cronologicamente).
  - Validar suporte estritamente positivo (`y > 0`) antes do ajuste Gamma e documentar eventuais zeros/descartes.
- **Prevenção de *Data Leakage* no split 70/30:** na Inferência Bayesiana, o split 70% treino / 30% teste deve preceder o cálculo das estatísticas da posterior e dos parâmetros fixos da likelihood ($\hat{\sigma}^2_{\text{MLE}}$ no Normal–Normal e $\hat{k}_{\text{MLE}}$ no Gama–Gama). Qualquer escolha sobre usar 100% vs. 70% na Seção 3.2 deve estar registrada em `docs/decisions.md`.
- **Conversão de unidades e parametrização:**
  - Explicitar unidades em toda tabela/gráfico (`bps` ou `Mbps`, `s` ou `ms`, fração ou `%`).
  - Se converter throughput para `Mbps` (fator $c = 10^{-6}$), lembrar que na Gamma $k$ é invariante, mas $\beta_{\text{Mbps}} = \beta_{\text{bps}} / c$; na Normal, $\mu \mapsto c\mu$ e $\sigma^2 \mapsto c^2\sigma^2$. Nunca misturar escalas entre likelihood, prior e teste.
- **`scipy.stats.gamma`:** usa `scale = 1 / beta` (não `rate`) e `floc=0` no ajuste.
- **Variância Normal:** `ddof=0` para $\hat{\sigma}^2_{\text{MLE}}$; `ddof=1` para variância amostral na EDA.
- **Beta–Binomial (`n_t` fixo):** declarar explicitamente o valor fixado de $n_t$ (ex.: $n_t = 1000$) e $n_{\text{tot}}$ no relatório; validar $0 \le x_t \le n_t$; reportar média e variância preditivas tanto em contagem ($X_{\text{novo}}$) quanto em fração ($X_{\text{novo}}/n_*$), lembrando que $\text{Var}[X_{\text{novo}}/n_* \mid D] = \text{Var}[X_{\text{novo}} \mid D] / n_*^2$.
- **Preditiva Gama–Gama:** checar $a_n > 1$ (existência da média) e $a_n > 2$ (existência da variância).
- **Análise do efeito da prior:** comparar $\mathbb{E}[\theta \mid D]$ com $\hat{\theta}_{\text{MLE}}$ e incluir breve verificação de sensibilidade (prior fracamente informativa vs. informativa) para fundamentar a discussão exigida.
- **LRT (Parte 2):**
  - Usar sempre logaritmo natural (`np.log`), comparar $W_{\text{obs}} > \chi^2_{1, 1-\alpha}$ e reportar também o p-valor (`scipy.stats.chi2.sf(W_obs, df=1)`).
  - Documentar em `docs/decisions.md` a origem exata de $k$ e $\sigma^2$ usados no LRT (ex.: estimativa combinada $A \cup B$).
  - Incluir no relatório as **derivações algébricas completas** ($L_0$, $L_1$ e prova da forma fechada de $-2\log\Lambda$) para throughput e RTT, não apenas os valores numéricos.
- **Interpretação obrigatória em todas as etapas:** nenhuma tabela ou gráfico pode aparecer sem comentário analítico (justificativa de quantis de cauda como P90/P99 em redes, comparação entre os 13 clientes e 7 servidores, diagnóstico de ajuste via QQ-plot e limitações dos modelos como hipótese i.i.d., variância/shape fixos e $n_t$ constante).

## 5. Skills Locais Disponíveis (`.agents/skills/`)

### Engenharia, Fluxo e Versionamento
- `ponytail`: manter código e diffs enxutos, sem *overengineering*.
- `tdd`: fluxo *red-green-refactor* com dados sintéticos para validar implementações estatísticas em `tests/`.
- `git-workflow`: padronização de branches, Conventional Commits, limpeza de notebooks, verificação de `.gitignore` e checklist pré-PR/merge.
- `handoff`: resumir estado, decisões e próximos passos ao trocar de sessão entre fases do trabalho.

### Estatística, Modelagem e Dados de Rede
- `grill-me` / `grilling`: alinhar e fechar decisões metodológicas (`docs/decisions.md`) antes de codar.
- `probest-math-verify`: verificação de parametrizações (`rate` vs. `scale`, `ddof`), domínios, unidades e testes sintéticos.
- `eda-network-diagnostics`: checklist para dados M-Lab NDT (caudas pesadas P90/P95/P99, comparação entre clientes/servidores, seleção fundamentada dos pares e escolha de modelos candidatos).
- `teach`: revisar passo a passo as derivações teóricas (posterior conjugada, posterior predictive e demonstrações do LRT).

### Relatório, Visualização e Conformidade
- `publication-plots`: padrão visual, unidades nos eixos, legibilidade e nomenclatura para gráficos em `reports/figures/`.
- `latex-report-sync`: manter `reports/latex/` e `reports/markdown/` sincronizados, com tabelas importadas de `reports/tables/`, compilação limpa e estrutura aderente às Seções 5 e 6.3 do enunciado.
- `rubric-audit`: auditoria final contra `docs/project-spec.md` e o enunciado oficial antes de cada entrega/tag.
- `ai-usage-log`: atualização contínua de `docs/ai-usage-log.md` ao fim de cada marco.

## 6. Definição de Pronto (Checklist por Marco)

Antes de encerrar uma fase ou abrir PR para `main`, verificar:
1. `pytest` passa integralmente (incluindo testes sintéticos da fase atual).
2. `ruff check` e `ruff format --check` sem erros.
3. Tabelas e figuras da fase foram regeneradas via script em `src/` (sem valores digitados manualmente).
4. `reports/latex/` compila sem erros e está sincronizado com `reports/markdown/`.
5. `docs/decisions.md`, `docs/prompt-decisions-log.md` e `docs/ai-usage-log.md` foram atualizados.
6. Commits seguem Conventional Commits e não há lixo temporário ou outputs pesados rastreados no Git.