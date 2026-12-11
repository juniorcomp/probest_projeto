# Testes de Razão de Verossimilhança — LRT (Parte 2, Seção 6)

Análise estatística e derivações algébricas completas dos Testes de Razão de Verossimilhança (*Likelihood Ratio Tests*, LRT) comparando **`client13`** (grupo $A$, $n_A = 644$) e **`client10`** (grupo $B$, $n_B = 664$, total $n = 1.308$) em **throughput** (modelo Gama–Gama) e **RTT** (modelo Normal–Normal), ao nível de significância $\alpha = 0{,}05$ ($\chi^2_{1, 0.95} = 3{,}8415$).

Todos os resultados foram gerados por [`src/lrt.py`](../src/lrt.py) e exportados em [`reports/tables/lrt_results_display.csv`](../reports/tables/lrt_results_display.csv) (`Mbps`, `ms`) e [`reports/tables/lrt_results_si.csv`](../reports/tables/lrt_results_si.csv) (`bps`, `s`).

---

## 1. Justificativa da Escolha (`client13` vs. `client10`, `D02` e `D10`)

Conforme a EDA ([`docs/eda-analysis.md`](./eda-analysis.md)), **`client13`** e **`client10`** são duas das maiores amostras completas sem sentinelas negativas e representam regimes operacionais opostos:
- **`client13` ($n_A = 644$):** vazão elevada e concentrada (`593,93 Mbps` em download; `294,76 Mbps` em upload) e latência uniformemente baixa entre todos os servidores (`11,75 ms` em download; `12,99 ms` em upload).
- **`client10` ($n_B = 664$):** vazão muito menor (`231,79 Mbps` em download; `37,35 Mbps` em upload) e latência média ~6–7× maior com forte cauda longa (`87,20 ms` em download; `67,73 ms` em upload).

Conforme **`D10`**, os parâmetros comuns de incômodo ($k$ na Gamma e $\sigma^2$ com `ddof=0` na Normal) são estimados via MLE sobre a **amostra combinada $A \cup B$** ($n = 1.308$), garantindo consistência com a hipótese nula $H_0$. Adotam-se os sentidos de **download** como testes principais e **upload** como análise complementar.

---

## 2. Derivação Algébrica: LRT Gama–Gama para Throughput (Seção 6.1)

Seja $Y_{gi} \mid \beta_g \sim \text{Gamma}(k, \beta_g)$ com $k > 0$ conhecido e densidade $f(y \mid \beta_g) = \frac{\beta_g^k}{\Gamma(k)} y^{k-1} e^{-\beta_g y}$ ($y > 0$), para $g \in \{A, B\}$ e $i = 1, \dots, n_g$. Testamos:
$$H_0: \beta_A = \beta_B = \beta \quad \text{vs.} \quad H_1: \beta_A \neq \beta_B.$$

### 2.1 Verossimilhança sob $H_0$ ($L_0(\hat{\beta})$)

Sob $H_0$, a verossimilhança conjunta das $n = n_A + n_B$ observações é:
$$L_0(\beta) = \prod_{g \in \{A, B\}} \prod_{i=1}^{n_g} \frac{\beta^k}{\Gamma(k)} y_{gi}^{k-1} e^{-\beta y_{gi}} = \frac{\beta^{nk}}{\Gamma(k)^n} \left(\prod_{g, i} y_{gi}^{k-1}\right) \exp\left(-\beta (n_A \bar{Y}_A + n_B \bar{Y}_B)\right).$$
Como $n \bar{Y} = n_A \bar{Y}_A + n_B \bar{Y}_B$, o log-verossimilhança é $\ell_0(\beta) = nk\log\beta - n\log\Gamma(k) + (k-1)\sum_{g,i}\log y_{gi} - \beta n\bar{Y}$. Derivando em $\beta$ e igualando a zero:
$$\frac{\partial \ell_0}{\partial \beta} = \frac{nk}{\beta} - n\bar{Y} = 0 \implies \hat{\beta} = \frac{k}{\bar{Y}}.$$
Substituindo $\hat{\beta} = k/\bar{Y}$, obtemos:
$$L_0(\hat{\beta}) = \left(\frac{k}{\bar{Y}}\right)^{nk} \frac{1}{\Gamma(k)^n} \left(\prod_{g, i} y_{gi}^{k-1}\right) e^{-nk}.$$

### 2.2 Verossimilhança sob $H_1$ ($L_1(\hat{\beta}_A, \hat{\beta}_B)$)

Sob $H_1$, os grupos têm taxas independentes $\beta_A$ e $\beta_B$, e o mesmo passo de maximização por grupo fornece $\hat{\beta}_A = k/\bar{Y}_A$ e $\hat{\beta}_B = k/\bar{Y}_B$:
$$L_1(\hat{\beta}_A, \hat{\beta}_B) = \left(\frac{k}{\bar{Y}_A}\right)^{n_A k} \left(\frac{k}{\bar{Y}_B}\right)^{n_B k} \frac{1}{\Gamma(k)^n} \left(\prod_{g, i} y_{gi}^{k-1}\right) e^{-(n_A + n_B)k}.$$

### 2.3 Prova da Forma Fechada de $-2\log\Lambda$

Dividindo $L_0(\hat{\beta})$ por $L_1(\hat{\beta}_A, \hat{\beta}_B)$, os termos $\Gamma(k)^n$, $\prod y_{gi}^{k-1}$, $k^{nk}$ e $e^{-nk}$ cancelam-se exatamente:
$$\Lambda = \frac{L_0(\hat{\beta})}{L_1(\hat{\beta}_A, \hat{\beta}_B)} = \frac{\bar{Y}^{-nk}}{\bar{Y}_A^{-n_A k} \bar{Y}_B^{-n_B k}} = \left(\frac{\bar{Y}_A}{\bar{Y}}\right)^{n_A k} \left(\frac{\bar{Y}_B}{\bar{Y}}\right)^{n_B k}.$$
Aplicando $-2\log(\cdot)$ (logaritmo natural):
$$-2\log\Lambda = -2\left[n_A k \log\left(\frac{\bar{Y}_A}{\bar{Y}}\right) + n_B k \log\left(\frac{\bar{Y}_B}{\bar{Y}}\right)\right] = 2k\left[n_A \log\left(\frac{\bar{Y}}{\bar{Y}_A}\right) + n_B \log\left(\frac{\bar{Y}}{\bar{Y}_B}\right)\right]. \quad \blacksquare$$

---

## 3. Derivação Algébrica: LRT Normal–Normal para RTT (Seção 6.2)

Seja $Y_{gi} \mid \mu_g \sim \mathcal{N}(\mu_g, \sigma^2)$ com $\sigma^2 > 0$ conhecida, testando $H_0: \mu_A = \mu_B = \mu$ vs. $H_1: \mu_A \neq \mu_B$.

### 3.1 Verossimilhança sob $H_0$ ($L_0(\hat{\mu})$)

Sob $H_0$, $\hat{\mu} = \bar{Y} = \frac{n_A \bar{Y}_A + n_B \bar{Y}_B}{n_A + n_B}$ e:
$$L_0(\hat{\mu}) = (2\pi\sigma^2)^{-n/2} \exp\left(-\frac{1}{2\sigma^2} \sum_{g \in \{A, B\}} \sum_{i=1}^{n_g} (y_{gi} - \bar{Y})^2\right).$$

### 3.2 Verossimilhança sob $H_1$ ($L_1(\hat{\mu}_A, \hat{\mu}_B)$)

Sob $H_1$, os MLEs são $\hat{\mu}_A = \bar{Y}_A$ e $\hat{\mu}_B = \bar{Y}_B$:
$$L_1(\hat{\mu}_A, \hat{\mu}_B) = (2\pi\sigma^2)^{-n/2} \exp\left(-\frac{1}{2\sigma^2}\left[\sum_{i=1}^{n_A}(y_{Ai} - \bar{Y}_A)^2 + \sum_{i=1}^{n_B}(y_{Bi} - \bar{Y}_B)^2\right]\right).$$

### 3.3 Prova da Forma Fechada de $W = -2\log\Lambda$

Decompondo a soma de quadrados total dentro de cada grupo em torno de $\bar{Y}$ (o termo cruzado $\sum (y_{gi} - \bar{Y}_g)(\bar{Y}_g - \bar{Y})$ anula-se):
$$\sum_{i=1}^{n_g} (y_{gi} - \bar{Y})^2 = \sum_{i=1}^{n_g} (y_{gi} - \bar{Y}_g)^2 + n_g (\bar{Y}_g - \bar{Y})^2.$$
Logo, em $-2\log\Lambda = -2\left(\log L_0(\hat{\mu}) - \log L_1(\hat{\mu}_A, \hat{\mu}_B)\right)$, as somas intra-grupo cancelam-se exatamente:
$$W = \frac{1}{\sigma^2}\left[n_A(\bar{Y}_A - \bar{Y})^2 + n_B(\bar{Y}_B - \bar{Y})^2\right].$$
Usando $\bar{Y}_A - \bar{Y} = \frac{n_B}{n_A + n_B}(\bar{Y}_A - \bar{Y}_B)$ e $\bar{Y}_B - \bar{Y} = -\frac{n_A}{n_A + n_B}(\bar{Y}_A - \bar{Y}_B)$:
$$W = \frac{(\bar{Y}_A - \bar{Y}_B)^2}{\sigma^2 (n_A + n_B)^2}\left(n_A n_B^2 + n_B n_A^2\right) = \frac{1}{\sigma^2} \frac{n_A n_B}{n_A + n_B} (\bar{Y}_A - \bar{Y}_B)^2. \quad \blacksquare$$

---

## 4. Resultados Numéricos e Decisão Estatística ($\alpha = 0{,}05$)

Valores extraídos diretamente de [`reports/tables/lrt_results_display.csv`](../reports/tables/lrt_results_display.csv) (`client13` = $A$, $n_A = 644$; `client10` = $B$, $n_B = 664$; quantil crítico $\chi^2_{1, 0.95} = 3{,}8415$):

| Papel | Variável (Modelo) | Parâmetro Comum ($A \cup B$) | $\bar{Y}_A$ / $\bar{Y}_B$ / $\bar{Y}$ | $\log L_0$ | $\log L_1$ | $W_{\text{obs}}$ | $p$-valor | Decisão ($H_0$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Principal** | `download_throughput_bps` (Gamma) | $k = 1{,}6771$ | `593,93 / 231,79 / 410,09 Mbps` | `-9087,00` | `-8851,67` | **`470,65`** | `2,31e-104` | **Rejeita $H_0$** |
| **Principal** | `rtt_download_sec` (Normal) | $\sigma^2 = 6860{,}50\text{ ms}^2$ | `11,75 / 87,20 / 50,05 ms` | `-7633,10` | `-7497,45` | **`271,31`** | `5,89e-61` | **Rejeita $H_0$** |
| Complementar | `upload_throughput_bps` (Gamma) | $k = 1{,}1579$ | `294,76 / 37,35 / 164,09 Mbps` | `-7970,84` | `-7269,67` | **`1402,34`** | `6,53e-307` | **Rejeita $H_0$** |
| Complementar | `rtt_upload_sec` (Normal) | $\sigma^2 = 5215{,}78\text{ ms}^2$ | `12,99 / 67,73 / 40,78 ms` | `-7453,85` | `-7359,92` | **`187,85`** | `9,37e-43` | **Rejeita $H_0$** |

*(Em unidades SI `bps` e `s`, $W_{\text{obs}}$ e os $p$-valores são idênticos — ver [`lrt_results_si.csv`](../reports/tables/lrt_results_si.csv).)*

---

## 5. Interpretação Prática e Limitações (Figuras `lrt_*.png`)

Conforme ilustrado em [`lrt_group_comparison_client13_vs_client10.png`](../reports/figures/lrt_group_comparison_client13_vs_client10.png) e [`lrt_chi2_summary_client13_vs_client10.png`](../reports/figures/lrt_chi2_summary_client13_vs_client10.png):

1. **Evidência esmagadora contra a igualdade de desempenho:** em todos os quatro testes, $W_{\text{obs}} \in [187{,}85;\; 1402{,}34]$ excede em **49× a 365×** o limiar crítico $\chi^2_{1, 0.95} = 3{,}8415$ ($p \le 9{,}37 \times 10^{-43}$). Há diferença estatística altamente significativa entre `client13` e `client10` tanto em throughput ($\beta_{13} \neq \beta_{10}$) quanto em latência ($\mu_{13} \neq \mu_{10}$). O contraste mais extremo ocorre no **upload** ($W_{\text{obs}} = 1402{,}34$, pois a vazão média de `client13` é `7,9×` a de `client10`).
2. **Efeito conservador da estimação combinada ($A \cup B$):** como os dois clientes diferem fortemente, a mistura $A \cup B$ inflaciona $\sigma^2$ (`6860,5 ms²` vs. `31,9 ms²` em `client13`) e reduz $k$ (`1,68` vs. `348,8` em `client13`), diminuindo artificialmente $W_{\text{obs}}$ em comparação com o uso da variância intra-grupo (`W_within = 342,31` no RTT download). Mesmo sob essa penalidade conservadora, $H_0$ é rejeitada com ampla margem.
3. **Limitações dos modelos aplicados:** os testes assumem observações i.i.d. e parâmetro de dispersão/forma idêntico entre os dois grupos ($k_A = k_B$ na Gamma e $\sigma_A^2 = \sigma_B^2$ na Normal), hipóteses violadas pela bimodalidade de `client10` (`~15 ms` vs. `~225 ms`) e pela heterocedasticidade severa entre os clientes (`DP RTT = 5,65 ms` vs. `103,35 ms`). Além disso, `client10` apresenta *drift* temporal em download no fim do mês.
