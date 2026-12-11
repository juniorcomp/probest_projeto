# Inferência Bayesiana e Preditiva Posterior (Seção 3.3)

Análise dos modelos conjugados aplicados aos clientes selecionados (**`client13`** e **`client10`**, `D02`) respeitando o **split temporal 70% treino / 30% teste** (`D04`, `D09`) sem *data leakage* (`client13`: $n_{\text{treino}} = 450$, $n_{\text{teste}} = 194$; `client10`: $n_{\text{treino}} = 464$, $n_{\text{teste}} = 200$).

Todos os resultados foram gerados por [`src/bayes.py`](../src/bayes.py) e exportados para [`reports/tables/bayes_posterior_display.csv`](../reports/tables/bayes_posterior_display.csv), [`reports/tables/bayes_posterior_si.csv`](../reports/tables/bayes_posterior_si.csv) e [`reports/tables/bayes_sensitivity_summary.csv`](../reports/tables/bayes_sensitivity_summary.csv).

---

## 1. Especificação das *Priors* e Prevenção de *Data Leakage* (`D05`, `D09`)

Os parâmetros fixos da *likelihood* ($\hat{\sigma}^2_{\text{MLE, treino}}$ com `ddof=0` no Normal–Normal e $\hat{k}_{\text{MLE, treino}}$ com `floc=0` no Gama–Gama) foram estimados **exclusivamente nos 70% iniciais (treino)**.

| Modelo (Variáveis) | Parâmetro Fixo da *Likelihood* | *Prior* Principal (`"weak"`) | *Prior* de Sensibilidade (`"informative"`) | Justificativa |
| :--- | :--- | :--- | :--- | :--- |
| **Normal–Normal** (RTT down/up, `ms`) | $\sigma^2 = \hat{\sigma}^2_{\text{MLE, treino}}$ | $\mu \sim \mathcal{N}(50{,}0;\; 10\,000)$ ($\tau_0 = 100\text{ ms}$) | $\mu \sim \mathcal{N}(20{,}0;\; 25{,}0)$ ($\tau_0 = 5\text{ ms}$) | *Prior* fraca cobre enlaces locais (`~10 ms`) a intercontinentais (`~250 ms`); *prior* informativa testa viés de baixa latência. |
| **Beta–Binomial** (Perda, fração `[0,1]`) | $n_t = 1000$ pacotes/teste | $p \sim \text{Beta}(1{,}0;\; 1{,}0)$ | $p \sim \text{Beta}(500;\; 99\,500)$ | $\text{Beta}(1, 1)$ é uniforme não informativa; $\text{Beta}(500, 99500)$ concentra-se em $0{,}5\%$ com peso de 100 testes. |
| **Gama–Gama** (Throughput, `Mbps`) | $k = \hat{k}_{\text{MLE, treino}}$ | $\beta \sim \text{Gamma}(1{,}0;\; 1{,}0)$ | $\beta \sim \text{Gamma}(200;\; 20\,000)$ | Própria e fracamente informativa (`a_n >> 2` assegura existência da média e variância preditivas nas Eqs. 24–25). |

---

## 2. Parâmetros da *Posterior* e *Posterior Predictive* (*Prior* Principal `"weak"`)

| Cliente | Variável (Modelo) | Parâmetros Fixos / *Posterior* | $\mathbb{E}[\theta \mid D]$ vs. $\hat{\theta}_{\text{MLE, treino}}$ | Preditiva Posterior (Média ± DP) | Teste 30% (Média ± DP) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `client13` | `download_throughput_bps` (Gama–Gama) | $k=306{,}72$, $a_n=138\,026{,}7$, $b_n=267\,349{,}7$ | `0,5163` vs. `0,5163 Mbps⁻¹` | `594,11 ± 33,96 Mbps` | `593,53 ± 21,61 Mbps` |
| `client13` | `upload_throughput_bps` (Gama–Gama) | $k=260{,}03$, $a_n=117\,013{,}1$, $b_n=132\,660{,}9$ | `0,8820` vs. `0,8820 Mbps⁻¹` | `294,80 ± 18,30 Mbps` | `294,68 ± 20,39 Mbps` |
| `client13` | `rtt_download_sec` (Normal–Normal) | $\sigma^2=32{,}47$, $\mu_n=11{,}71$, $\tau_n^2=0{,}0722$ | `11,71` vs. `11,71 ms` | `11,71 ± 5,70 ms` | `11,83 ± 5,56 ms` |
| `client13` | `rtt_upload_sec` (Normal–Normal) | $\sigma^2=8{,}72$, $\mu_n=12{,}79$, $\tau_n^2=0{,}0194$ | `12,79` vs. `12,79 ms` | `12,79 ± 2,96 ms` | `13,44 ± 7,90 ms` |
| `client13` | `packet_loss_percent` (Beta–Binomial) | $a_n=23\,938$, $b_n=426\,064$ ($n_{\text{tot}}=450\,000$) | `0,05320` vs. `0,05319` | `53,20 ± 7,10` (`5,32%`) | `53,76 ± 12,43` (`5,37%`) |
| `client10` | `download_throughput_bps` (Gama–Gama) | $k=1{,}42$, $a_n=659{,}6$, $b_n=114\,541{,}6$ | `0,00576` vs. `0,00575 Mbps⁻¹` | `246,86 ± 207,58 Mbps` | `196,84 ± 164,85 Mbps` |
| `client10` | `upload_throughput_bps` (Gama–Gama) | $k=9{,}28$, $a_n=4\,304{,}6$, $b_n=17\,339{,}4$ | `0,2483` vs. `0,2482 Mbps⁻¹` | `37,37 ± 12,29 Mbps` | `37,30 ± 8,96 Mbps` |
| `client10` | `rtt_download_sec` (Normal–Normal) | $\sigma^2=10\,852{,}4$, $\mu_n=87{,}43$, $\tau_n^2=23{,}33$ | `87,43` vs. `87,52 ms` | `87,43 ± 104,29 ms` | `86,46 ± 101,64 ms` |
| `client10` | `rtt_upload_sec` (Normal–Normal) | $\sigma^2=8\,953{,}1$, $\mu_n=68{,}44$, $\tau_n^2=19{,}26$ | `68,44` vs. `68,48 ms` | `68,44 ± 94,72 ms` | `65,99 ± 91,64 ms` |
| `client10` | `packet_loss_percent` (Beta–Binomial) | $a_n=6\,131$, $b_n=457\,871$ ($n_{\text{tot}}=464\,000$) | `0,01321` vs. `0,01321` | `13,21 ± 3,61` (`1,32%`) | `18,43 ± 32,02` (`1,84%`) |

*(Na Beta–Binomial, em escala de fração $X_{\text{novo}}/n_\star$: `client13` tem variância preditiva `5,048e-05` vs. teste `1,545e-04`; `client10` tem `1,307e-05` vs. teste `1,024e-03`.)*

---

## 3. Comparação MLE vs. Bayes e Sensibilidade da *Prior*

Os gráficos comparativos constam em [`bayes_posterior_rtt_loss_client13_vs_client10.png`](../reports/figures/bayes_posterior_rtt_loss_client13_vs_client10.png) e [`bayes_posterior_throughput_client13_vs_client10.png`](../reports/figures/bayes_posterior_throughput_client13_vs_client10.png):

1. **Regime *prior* fraca vs. MLE de treino:** com $n = 450\text{--}464$ observações (e $n_{\text{tot}} \ge 450\,000$ no Beta–Binomial), a *likelihood* domina completamente a *prior* fraca: todas as médias da *posterior* diferem de $\hat{\theta}_{\text{MLE, treino}}$ em menos de **`0,16%`** (ex.: `0,0024%` em `client13` RTT download e `-0,10%` em `client10` RTT download).
2. **Regime *prior* informativa (quando a *prior* desloca a *posterior*):**
   - Em **`client13` RTT**, a baixa variância amostral ($\sigma^2 = 32{,}47$ e $8{,}72\text{ ms}^2$) gera precisão dos dados muito superior à precisão da *prior* ($1/\tau_0^2 = 0{,}04$), limitando o deslocamento de $\mu_n$ a `+0,20%` (download) e `+0,04%` (upload).
   - Em **`client10` RTT**, a alta variância induzida pela bimodalidade ($\sigma^2 = 10\,852{,}4$ e $8\,953{,}1\text{ ms}^2$) torna a precisão dos dados ($n/\sigma^2 \approx 0{,}043\text{--}0{,}052$) da mesma ordem da *prior* informativa (`0,04`), puxando $\mu_n$ fortemente em direção a `20 ms`: **`-37,29%`** em download (`87,52` para `54,88 ms`) e **`-30,84%`** em upload (`68,48` para `47,36 ms`).
   - Em **perda de pacotes**, $a_0 + b_0 = 100\,000$ corresponde a ~22% do peso da amostra, reduzindo $\mathbb{E}[p \mid D]$ em **`-16,47%`** (`client13`) e **`-11,02%`** (`client10`).
   - Em **throughput (`Gamma–Gamma`)**, o hiperparâmetro $b_0 = 20\,000\text{ Mbps}$ soma-se a $\sum y_i$, causando impacto maior onde a soma de vazão no treino é menor — caso do upload de `client10` ($\sum y_i = 17\,338\text{ Mbps}$), onde $\mathbb{E}[\beta \mid \mathbf{y}]$ cai **`-51,41%`** (elevando a média preditiva de `37,37` para `76,91 Mbps`).

---

## 4. Avaliação Preditiva vs. Dados de Teste (30%)

Confrontando as distribuições preditivas em [`bayes_pred_throughput_client13_vs_client10.png`](../reports/figures/bayes_pred_throughput_client13_vs_client10.png), [`bayes_pred_rtt_client13_vs_client10.png`](../reports/figures/bayes_pred_rtt_client13_vs_client10.png) e [`bayes_pred_packet_loss_client13_vs_client10.png`](../reports/figures/bayes_pred_packet_loss_client13_vs_client10.png):

- **Aderência em cenário estacionário (`client13`):** as médias preditivas reproduzem com alta precisão o período de teste (`594,11` vs. `593,53 Mbps` em download; `294,80` vs. `294,68 Mbps` em upload; `11,71` vs. `11,83 ms` em RTT download; `53,20` vs. `53,76` perdas). As divergências concentram-se na dispersão onde há poucos picos extremos no teste (`rtt_upload_sec`: DP predito `2,96 ms` vs. teste `7,90 ms`) ou sobredispersão na perda (`7,10` vs. `12,43` pacotes).
- **Limitações em cenário não estacionário / multimodal (`client10`):**
  - O *drift* temporal em `download_throughput_bps` faz a preditiva superestimar a média do teste (`246,86` vs. `196,84 Mbps`, `+25,4%` acima do realizado), e em `packet_loss_percent` o aumento de perda no fim do mês (`1,32%` no treino para `1,84%` no teste) soma-se à inflação de zeros, deixando o DP observado no teste **`8,9×` maior** que o previsto pela Beta–Binomial (`32,02` vs. `3,61` pacotes).
  - Em RTT do `client10`, a média e o DP preditivos aproximam bem os momentos do teste (`87,43 ± 104,29 ms` vs. `86,46 ± 101,64 ms`), mas a forma unimodal da Normal continua incapaz de representar os dois clusters separados (`~15 ms` e `~225 ms`).
