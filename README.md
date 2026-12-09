# Projeto do Curso — COE241 / COS868 (2026/2)

Análise estatística, Estimação por Máxima Verossimilhança (MLE), Inferência Bayesiana com priors conjugadas e Testes de Razão de Verossimilhança (LRT) aplicados ao dataset **M-Lab NDT** (medições de desempenho de rede Internet).

- **Disciplinas:** COE241 — Estatística e Modelos Probabilísticos / COS868 — Probabilidade e Estatística para Aprendizado de Máquina
- **Professora:** Rosa Maria Meri Leão
- **Grupo:** `<Integrante 1>`, `<Integrante 2>`
- **Repositório:** https://github.com/juniorcomp/probest_projeto
- **Prazo de entrega:** 20 de dezembro de 2026 até as 23:59 (upload somente em `.pdf` seguindo o padrão `nome_partipantes_grupo.pdf`)

## Estrutura do Repositório

```text
probest_project/
├── AGENTS.md                  # Regras do workspace e guardrails estatísticos
├── README.md                  # Visão geral e instruções de reprodução
├── .agents/skills/            # Skills locais (ponytail, tdd, grill-me, handoff, teach + skills do projeto)
├── docs/
│   ├── context.md             # Contexto da tarefa, regras de entrega e alerta do CSV
│   ├── project-spec.md        # Checklist detalhado da Parte 1 e Parte 2
│   ├── math-reference.md      # Equações (1)-(25), LRT e mapeamento para Python
│   ├── decisions.md           # Registro de decisões metodológicas (ADRs)
│   └── ai-usage-log.md        # Registro de uso de ferramentas de IA para o relatório
├── guide/                     # Enunciado oficial (projeto_completo.pdf)
├── data/
│   ├── raw/                   # Dataset bruto imutável
│   └── processed/             # Dataset limpo gerado por código
├── src/                       # Módulos Python reutilizáveis
├── notebooks/                 # Notebooks exploratórios finos chamando src/
├── tests/                     # Testes unitários (pytest)
└── reports/
    ├── figures/               # Gráficos gerados por src/ (PNG 300 DPI / PDF)
    ├── tables/                # Tabelas resumo exportadas por src/
    ├── latex/                 # Fonte LaTeX do relatório PDF final
    ├── markdown/              # Versão espelho do relatório em Markdown
    └── build/                 # Saídas compiladas (ex.: PDF final, ignorado pelo Git)
```

## Documentos Essenciais

- Contexto, entrega e alerta sobre o CSV: [`docs/context.md`](./docs/context.md)
- Checklist de requisitos: [`docs/project-spec.md`](./docs/project-spec.md)
- Referência matemática: [`docs/math-reference.md`](./docs/math-reference.md)
- Decisões em aberto: [`docs/decisions.md`](./docs/decisions.md)

## Setup Planejado (Python)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```
