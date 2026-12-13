# Especificação do Projeto (Checklist Completo)

Fonte: [`guide/projeto_completo.pdf`](../guide/projeto_completo.pdf). Todos os itens abaixo devem estar cobertos por código reproduzível em `src/` e documentados nos relatórios em `reports/latex/` e `reports/markdown/`.

---

## Parte 1 — EDA, MLE e Inferência Bayesiana

### 3.1 Análise Exploratória de Dados (EDA)
- [x] Calcular estatísticas descritivas: **média**, **mediana**, **variância**, **desvio padrão** e **quantis selecionados** (ex.: `0,90`, `0,99`, etc.).
- [x] Justificar a escolha dos quantis mais relevantes para análise de desempenho de rede (ex.: observar a cauda da latência). *(Registrado em [`docs/decisions.md`](./decisions.md) `D03`.)*
- [x] Calcular essas estatísticas para **cada uma das 5 variáveis de interesse** (`download_throughput_bps`, `upload_throughput_bps`, `rtt_download_sec`, `rtt_upload_sec`, `packet_loss_percent`), **para cada cliente (13)** e **para cada servidor (7)**.
- [x] Elaborar tabelas de resumo e comentar as diferenças observadas entre clientes e entre servidores. *(Tabelas exportadas em `reports/tables/eda_by_*.csv` e `reports/tables/latex/tab_eda_*.tex`; análise comparativa integrada nos relatórios em `reports/latex/` e `reports/markdown/`.)*
- [x] Selecionar **dois clientes** ou **um cliente e um servidor** com comportamentos distintos ou interessantes para análise gráfica e modelagem. *(Selecionados **`client13` e `client10`** — ver [`docs/decisions.md`](./decisions.md) `D02` e [`docs/eda-analysis.md`](./eda-analysis.md).)*
- [x] Para os selecionados, gerar os gráficos:
  - [x] Histograma *(gerados em `src/plots.py`: `eda_hist_throughput_*.png`, `eda_hist_rtt_*.png`, `eda_hist_packet_loss_*.png`)*
  - [x] Boxplot *(gerados em `src/plots.py`: `eda_box_metrics_*.png`, `eda_box_overview_*.png`)*
  - [x] Scatter plot (escolher par de variáveis relevante) *(gerado em `src/plots.py`: `eda_scatter_throughput_vs_rtt_*.png`)*
- [x] Analisar e comentar as distribuições observadas. *(Registrado em [`docs/eda-analysis.md`](./eda-analysis.md) Seção 5; integrar ao texto final na Issue #7.)*
- [x] Definir um **modelo paramétrico candidato** (Normal, Gamma, Binomial, etc.) para cada uma das **5 variáveis** a partir dos gráficos. *(Registrado em [`docs/decisions.md`](./decisions.md) `D08` e [`docs/eda-analysis.md`](./eda-analysis.md) Seção 5.)*

### 3.2 Máxima Verossimilhança (MLE)
- [x] Definir e calcular o estimador $\hat{\theta}_{\text{MLE}}$ para cada modelo escolhido; apresentar valores numéricos. *(Implementado em [`src/mle.py`](../src/mle.py) com tabelas exportadas em [`reports/tables/mle_estimates_display.csv`](../reports/tables/mle_estimates_display.csv) e [`reports/tables/mle_estimates_si.csv`](../reports/tables/mle_estimates_si.csv); notas em [`docs/mle-analysis.md`](./mle-analysis.md).)*
- [x] Avaliação do ajuste — criar gráficos diagnósticos para cada modelo:
  - [x] Histograma dos dados reais + função densidade/massa de probabilidade (PDF/PMF) ajustada com $\hat{\theta}_{\text{MLE}}$. *(Gerados em [`src/plots.py`](../src/plots.py): `reports/figures/mle_diag_*.png`.)*
  - [x] **QQ-plot** dos dados reais versus quantis teóricos do modelo ajustado. *(Painel pareado em cada figura `reports/figures/mle_diag_*.png` e análise em [`docs/mle-analysis.md`](./mle-analysis.md).)*

### 3.3 Inferência Bayesiana (Priors Conjugadas)
- [x] Especificar uma **prior conjugada** para cada modelo e justificar brevemente os hiperparâmetros iniciais (não informativa, fracamente informativa, etc.). *(Fechado em [`docs/decisions.md`](./decisions.md) `D05` e implementado em [`src/bayes.py`](../src/bayes.py).)*
- [x] Especificar a **likelihood** (usando $\hat{\sigma}^2_{\text{MLE}}$ no Normal–Normal e $\hat{k}_{\text{MLE}}$ no Gama–Gama; explicitar o $n_t$ fixo escolhido no Beta–Binomial, ex.: $n_t = 1000$). *(Calculado estritamente no treino 70% sem *data leakage*, `D09`.)*
- [x] Calcular os parâmetros da **posterior**. *(Exportados em `reports/tables/bayes_posterior_*.csv` e plotados em `reports/figures/bayes_posterior_*.png`.)*
- [x] Cálculo Preditivo e Comparação:
  - [x] Dividir o dataset em **treino (70%)** (para calcular a posterior) e **teste (30%)** (dados reais a prever).
  - [x] Definir a equação da **posterior predictive** e calcular o valor esperado e a variância preditivos. *(Documentado em [`docs/math-reference.md`](./math-reference.md) e [`docs/bayes-analysis.md`](./bayes-analysis.md).)*
  - [x] Comparar o valor esperado e a variância da posterior predictive com a média e a variância reais observadas nos dados de teste. *(Tabelas `bayes_*.csv`, figuras `bayes_pred_*.png` e [`docs/bayes-analysis.md`](./bayes-analysis.md).)*
- [x] Comparação **MLE vs Bayes**: comparar estimativas pontuais bayesianas ($\mathbb{E}[\theta \mid \text{dados}]$) com $\hat{\theta}_{\text{MLE}}$ e discutir diferenças e o efeito da prior. *(Análise de sensibilidade *weak* vs. *informative* em `reports/tables/bayes_sensitivity_summary.csv` e [`docs/bayes-analysis.md`](./bayes-analysis.md).)*

### 5 Estrutura Obrigatória do Relatório (Parte 1)
- [x] 1. **Introdução:** objetivo, análises e hipóteses iniciais.
- [x] 2. **Descrição do Dataset:** variáveis, unidades, intervalo de coleta e pré-processamento.
- [x] 3. **Análise Exploratória (EDA):** estatísticas descritivas (com comentário sobre quantis), gráficos essenciais e justificativa dos modelos candidatos.
- [x] 4. **Modelagem e Inferência:** MLE ($\hat{\theta}_{\text{MLE}}$ + diagnósticos) e Bayesiana (prior, $\theta_n$, preditiva: fórmula, média e variância).
- [x] 5. **Discussão e Conclusão:** interpretação, MLE vs Bayes (impacto da prior), previsão Bayesiana vs teste e limitações.
- [x] 6. **Uso de Ferramentas de IA e Link para o código:** descrição de como a IA auxiliou e link para o código.

---

## Parte 2 — Teste de Hipótese (LRT)

### 6 Requisitos Gerais
- [x] Selecionar **dois clientes** ou **dois servidores** com comportamentos distintos/interessantes (justificando com referência à EDA). *(Selecionados **`client13` e `client10`** — ver [`docs/decisions.md`](./decisions.md) `D02`, `D10` e [`docs/eda-analysis.md`](./eda-analysis.md).)*
- [x] Realizar **dois testes de Razão de Verossimilhança (LRT)**: um para **throughput** e um para **RTT**. *(Implementados em [`src/lrt.py`](../src/lrt.py) para download principal e upload complementar.)*

### 6.1 LRT Modelo Gama–Gama para Throughput
- [x] Modelo $Y_{gi} \mid \beta_g \sim \text{Gamma}(k, \beta_g)$, com $k = \hat{k}_{\text{MLE}}$ conhecido, testando $H_0: \beta_A = \beta_B = \beta$ vs $H_1: \beta_A \neq \beta_B$.
- [x] Item 1: Calcular a verossimilhança sob $H_0$ ($L_0(\hat{\beta})$). *(Derivado em [`docs/lrt-analysis.md`](./lrt-analysis.md) e computado em `src/lrt.py`.)*
- [x] Item 2: Calcular a verossimilhança sob $H_1$ ($L_1(\hat{\beta}_A, \hat{\beta}_B)$).
- [x] Item 3: Mostrar algebricamente que:
  $$-2\log \Lambda = 2k \left[ n_A \log\left(\frac{\bar{Y}}{\bar{Y}_A}\right) + n_B \log\left(\frac{\bar{Y}}{\bar{Y}_B}\right) \right]$$
- [x] Item 4: Para nível de significância $\alpha$ (ex.: $0{,}05$), calcular $\bar{Y}_A, \bar{Y}_B, \bar{Y}, k, W_{\text{obs}}$, obter o quantil crítico $\chi^2_{1, 1-\alpha}$ e concluir pela rejeição ou não de $H_0$. *(Resultados em `reports/tables/lrt_results_*.csv` e gráficos `reports/figures/lrt_*.png`.)*

### 6.2 LRT Modelo Normal–Normal para RTT
- [x] Modelo $Y_{gi} \mid \mu_g \sim \mathcal{N}(\mu_g, \sigma^2)$, com $\sigma^2$ conhecida estimada por MLE, testando $H_0: \mu_A = \mu_B = \mu$ vs $H_1: \mu_A \neq \mu_B$.
- [x] Item 1: Calcular a verossimilhança sob $H_0$ ($L_0(\hat{\mu})$). *(Derivado em [`docs/lrt-analysis.md`](./lrt-analysis.md) e computado em `src/lrt.py`.)*
- [x] Item 2: Calcular a verossimilhança sob $H_1$ ($L_1(\hat{\mu}_A, \hat{\mu}_B)$).
- [x] Item 3: Mostrar algebricamente que:
  $$W = -2\log \Lambda = \frac{1}{\sigma^2} \frac{n_A n_B}{n_A + n_B} (\bar{Y}_A - \bar{Y}_B)^2$$
- [x] Item 4: Para nível de significância $\alpha$ (ex.: $0{,}05$), calcular $\bar{Y}_A, \bar{Y}_B, n_A, n_B, \sigma^2, W_{\text{obs}}$, obter $\chi^2_{1, 1-\alpha}$ e concluir pela rejeição ou não de $H_0$.

### 6.3 Estrutura Obrigatória do Relatório (Parte 2)
- [x] 1. **Teste de Hipótese:** respostas completas aos itens 6.1 e 6.2.
- [x] 2. **Discussão e Conclusão:** interpretação dos resultados e limitações dos modelos.
- [x] 3. **Uso de Ferramentas de IA e Link para o código.**

*(Nota de entrega: o conteúdo técnico das Partes 1 e 2, os nomes dos integrantes — João Batista Alves Brasil Junior e Jeson Wen Chen — e ambas as disciplinas `COE241 / COS868` estão preenchidos e compilados em `reports/build/main.pdf` e `reports/build/JoaoBatistaAlvesBrasilJunior_JesonWenChen.pdf`.)*
