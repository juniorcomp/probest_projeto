---
name: ai-usage-log
description: >-
  Use this skill at the end of every project milestone (setup, data cleaning,
  EDA, MLE, Bayesian inference, LRT, or report writing) to record AI assistance
  and human verification in docs/ai-usage-log.md.
---

# Registro Contínuo de Uso de Ferramentas de IA

Os relatórios da Parte 1 (Seção 5.6) e da Parte 2 (Seção 6.3) em `guide/projeto_completo.pdf` exigem explicitamente a descrição de **como as ferramentas de IA ajudaram na elaboração do projeto** e o link para o código.

## Procedimento por Marco

Ao concluir uma etapa relevante do projeto, adicionar uma linha objetiva na tabela de `docs/ai-usage-log.md` contendo:

1. **Data:** `AAAA-MM-DD`.
2. **Etapa:** nome curto do marco (ex.: `Setup & Documentação`, `Limpeza de Dados`, `EDA`, `MLE`, `Inferência Bayesiana`, `Teste LRT`, `Relatório LaTeX/MD`).
3. **Como a IA auxiliou:** descrição concreta e honesta das tarefas (ex.: estruturação de módulos, geração de testes unitários, formatação de tabelas/gráficos, revisão de derivações LaTeX).
4. **Verificação humana:** como os resultados gerados/sugeridos foram validados pelo grupo (ex.: `pytest` com dados sintéticos, conferência manual das equações (1)–(25), inspeção visual das figuras, revisão de texto).

## Regra de Concisão e Honestidade

- Registrar apenas ferramentas, arquivos e verificações realmente executadas.
- Manter entradas curtas (1–2 frases por coluna) para facilitar a síntese direta nas seções 5.6 e 6.3 do relatório final.
