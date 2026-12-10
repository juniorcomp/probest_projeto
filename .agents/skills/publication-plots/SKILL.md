---
name: publication-plots
description: >-
  Use this skill when generating, styling, or saving any chart for EDA, MLE
  diagnostics, Bayesian inference, or LRT hypothesis tests into reports/figures/.
---

# Padronização de Gráficos para Relatório (LaTeX + Markdown)

Padrão visual único para manter todos os gráficos legíveis no PDF final (LaTeX) e na versão Markdown, com rastreabilidade total pelo código.

## 1. Regras de Geração e Armazenamento

- **Centralização:** toda função de plotagem deve morar em `src/plots.py` (ou submódulo dedicado), nunca espalhada com estilos ad-hoc em notebooks.
- **Diretório de saída:** salvar exclusivamente em `reports/figures/`.
- **Nomenclatura determinística (snake_case):**
  - EDA: `eda_<tipo>_<variavel>_<entidade>.png` (ex.: `eda_hist_rtt_download_client01.png`, `eda_box_throughput_clientes.png`).
  - MLE: `mle_diag_<variavel>_<entidades>.png` (painel 2×2 pareando Hist+PDF/PMF e QQ-plot; ou avulsos `mle_fit_<variavel>_<entidade>.png` / `mle_qq_<variavel>_<entidade>.png`).
  - Bayes: `bayes_prior_post_<variavel>_<entidade>.png`, `bayes_pred_vs_test_<variavel>_<entidade>.png`.
  - LRT: `lrt_<variavel>_<entidadeA>_vs_<entidadeB>.png`.

## 2. Requisitos Visuais Obrigatórios

- **Idioma e Unidades:** títulos, legendas e rótulos de eixos em **português**, sempre com unidade explícita entre parênteses ou colchetes — ex.: `Throughput de Download (Mbps)` ou `(bps)`, `RTT de Download (s)` ou `(ms)`, `Fração de Perda (%)`.
- **Resolução e Formato:** exportar em PNG com `dpi=300` e `bbox_inches="tight"`. Opcionalmente exportar também `.pdf` vetorial se necessário para o LaTeX.
- **Legibilidade em página A4:** definir tamanhos de fonte legíveis após redução para `0.85\textwidth` ou `0.48\textwidth` (mínimo ~10–11 pt no gráfico base).
- **Paleta acessível:** usar paleta amigável a daltonismo (ex.: Okabe-Ito ou `seaborn` `colorblind`) e manter a mesma cor para o mesmo papel semântico (ex.: dados empíricos vs curva MLE vs prior vs posterior).
- **Sem sobreposição:** rotacionar rótulos de clientes/servidores quando necessário e posicionar legendas fora da região de alta densidade dos dados.

## 3. Verificação Visual

Após gerar novas figuras, inspecionar visualmente (via `read_file` nas imagens `.png` geradas) para confirmar ausência de textos cortados, escalas distorcidas ou legendas ilegíveis antes de referenciá-las no relatório.
