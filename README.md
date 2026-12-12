# Projeto do Curso — COE241 / COS868 (2026/2)

Análise estatística, Estimação por Máxima Verossimilhança (MLE), Inferência Bayesiana com *priors* conjugadas e Testes de Razão de Verossimilhança (LRT) aplicados ao dataset **M-Lab NDT** (medições de desempenho de rede Internet).

- **Disciplinas:** COE241 — Estatística e Modelos Probabilísticos / COS868 — Probabilidade e Estatística para Aprendizado de Máquina
- **Professora:** Rosa Maria Meri Leão
- **Grupo:** `<Integrante 1>`, `<Integrante 2>` *(preenchido na entrega final em [`docs/context.md`](./docs/context.md))*
- **Repositório:** https://github.com/juniorcomp/probest_projeto
- **Prazo de entrega:** 20 de dezembro de 2026 até as 23:59 (PDF único seguindo o padrão `nome_partipantes_grupo.pdf`)

---

## Estrutura do Repositório

```text
probest_project/
├── AGENTS.md                  # Regras de engenharia, reprodutibilidade e guardrails estatísticos
├── README.md                  # Guia de setup, reprodução integral e compilação do relatório
├── pyproject.toml             # Configuração do projeto (Python >= 3.11) e pytest
├── requirements.txt           # Dependências Python fixadas + versões validadas
├── .agents/skills/            # Skills locais do projeto
├── docs/
│   ├── context.md             # Contexto da disciplina, entrega e perfil do dataset
│   ├── project-spec.md        # Checklist completo da Parte 1 e Parte 2
│   ├── math-reference.md      # Equações (1)–(25), LRT e mapeamento para Python
│   ├── decisions.md           # Registro de decisões metodológicas (D01–D10)
│   ├── eda-analysis.md        # Notas analíticas da EDA e seleção client13 vs. client10
│   ├── mle-analysis.md        # Diagnósticos dos modelos MLE (PDF/PMF e QQ-plots)
│   ├── bayes-analysis.md      # Inferência Bayesiana, preditiva 70/30 e sensibilidade
│   ├── lrt-analysis.md        # Derivações algébricas e resultados dos LRTs (Parte 2)
│   ├── ai-usage-log.md        # Registro contínuo do uso de IA e verificação humana
│   └── prompt-decisions-log.md# Histórico cronológico de decisões de projeto
├── guide/                     # Enunciado oficial (projeto_completo.pdf)
├── data/
│   ├── raw/                   # Dataset bruto imutável (ndt_tests_corrigido.csv)
│   └── processed/             # Dataset limpo e ordenado em UTC (ndt_tests_clean.csv)
├── src/
│   ├── data.py                # Limpeza de sentinelas (< 0), escala [0, 1] e split temporal
│   ├── eda.py                 # Estatísticas descritivas (13 clientes, 7 servidores) e CSVs EDA
│   ├── mle.py                 # Ajustes Gamma, Normal (ddof=0) e Binomial (n_t = 1000)
│   ├── bayes.py               # Atualizações conjugadas, preditiva posterior e sensibilidade
│   ├── lrt.py                 # LRT Gama–Gama (throughput) e Normal–Normal (RTT)
│   ├── plots.py               # Gráficos padronizados em reports/figures/ (300 DPI)
│   ├── report_tables.py       # Exportador determinístico de tabelas booktabs (.tex)
│   └── pipeline.py            # Orquestrador único ponta a ponta (python -m src.pipeline)
├── notebooks/                 # Notebooks finos chamando exclusivamente funções de src/
│   ├── 01_eda.ipynb
│   ├── 02_mle.ipynb
│   ├── 03_bayes.ipynb
│   └── 04_lrt.ipynb
├── tests/                     # Suíte de testes unitários e de reprodutibilidade (pytest)
└── reports/
    ├── figures/               # 18 figuras geradas deterministicamente por src/
    ├── tables/                # 17 tabelas CSV + 11 fragmentos booktabs em tables/latex/
    ├── latex/                 # Fonte modular LaTeX do relatório PDF final (main.tex)
    ├── markdown/              # Versão espelho sincronizada (relatorio_completo.md)
    └── build/                 # Saída compilada do PDF (ignorada pelo Git)
```

---

## Requisitos e Instalação

- **Python:** compatível com `Python >= 3.11` (desenvolvido e validado integralmente em **`Python 3.14.5`**).
- **Compilação do PDF (opcional para apenas código):** `pdflatex` / `latexmk` (MiKTeX ou TeX Live com `babel-portuges`, `booktabs`, `amsmath`, `graphicx`, `hyperref`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Em Linux/macOS, ativar com `source .venv/bin/activate`.)*

---

## Como Reproduzir Todos os Resultados

### 1. Pipeline completo (dados limpos, tabelas CSV/LaTeX e 18 figuras)

```powershell
.\.venv\Scripts\python.exe -m src.pipeline
```

Para regenerar rapidamente apenas o dataset limpo e todas as tabelas (`.csv` e `.tex`) sem re-renderizar as figuras:

```powershell
.\.venv\Scripts\python.exe -m src.pipeline --skip-figures
```

### 2. Testes unitários, determinismo e integridade

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 3. Lint e formatação (`ruff`)

```powershell
.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\ruff.exe format --check src tests
```

### 4. Compilação do relatório PDF (LaTeX)

A partir de `reports/latex/`:

```powershell
cd reports\latex
pdflatex -interaction=nonstopmode -halt-on-error "-output-directory=../build" main.tex
pdflatex -interaction=nonstopmode -halt-on-error "-output-directory=../build" main.tex
```

*(Ou com `latexmk -pdf -outdir=../build main.tex`.)* O PDF compilado será gerado em `reports/build/main.pdf`.

---

## Documentação Metodológica

- Contexto e regras da entrega: [`docs/context.md`](./docs/context.md)
- Checklist completo da rubrica: [`docs/project-spec.md`](./docs/project-spec.md)
- Equações de referência (1)–(25) e LRT: [`docs/math-reference.md`](./docs/math-reference.md)
- Registro de decisões (`D01`–`D10`): [`docs/decisions.md`](./docs/decisions.md)
- Relatório espelho em Markdown: [`reports/markdown/relatorio_completo.md`](./reports/markdown/relatorio_completo.md)
