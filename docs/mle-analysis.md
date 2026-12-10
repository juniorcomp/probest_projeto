# Análise de Máxima Verossimilhança (MLE) e Diagnósticos de Ajuste

Notas estruturadas para a **Seção 3.2 / Seção 5.4 (Modelagem e Inferência — MLE)** do relatório, com todos os valores exportados deterministicamente por [`src/mle.py`](../src/mle.py) em [`reports/tables/mle_estimates_display.csv`](../reports/tables/mle_estimates_display.csv) e [`reports/tables/mle_estimates_si.csv`](../reports/tables/mle_estimates_si.csv), sobre **100% das observações válidas** de `client13` ($n = 644$) e `client10` ($n = 664$) conforme [`docs/decisions.md`](./decisions.md) (`D09`).

---

## 1. Parametrizações e Estimadores $\hat{\theta}_{\text{MLE}}$

1. **Throughput (`download_throughput_bps`, `upload_throughput_bps`) — $\text{Gamma}(k, \beta)$ (shape–rate):**
   - Densidade: $f(y \mid k, \beta) = \frac{\beta^k}{\Gamma(k)} y^{k-1} e^{-\beta y}$ ($y > 0$).
   - Ajuste via `scipy.stats.gamma.fit(y, floc=0)` com $\hat{\beta}_{\text{MLE}} = 1 / \widehat{\text{scale}}$.
   - Sob mudança de escala $c = 10^{-6}$ (`bps` $\to$ `Mbps`), $k$ é invariante e $\hat{\beta}_{\text{Mbps}} = \hat{\beta}_{\text{bps}} / c = 10^6 \hat{\beta}_{\text{bps}}$.
2. **RTT (`rtt_download_sec`, `rtt_upload_sec`) — $\mathcal{N}(\mu, \sigma^2)$:**
   - Estimadores fechados: $\hat{\mu}_{\text{MLE}} = \bar{r}$ e $\hat{\sigma}^2_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^n (r_i - \bar{r})^2$ (`ddof=0`).
3. **Perda de pacotes (`packet_loss_percent`) — $\text{Binomial}(n_t, p)$ com $n_t = 1000$ (`D05`):**
   - Conversão de percentual para contagem: $p_t = \text{packet\_loss\_percent} / 100 \in [0, 1]$ e $x_t = \operatorname{round}(p_t \cdot n_t) \in \{0, \dots, 1000\}$.
   - Estimador fechado: $\hat{p}_{\text{MLE}} = \frac{\sum_{t=1}^n x_t}{n \cdot n_t} = \frac{x_{\text{tot}}}{n_{\text{tot}}}$.

---

## 2. Tabela Consolidada das Estimativas MLE

### 2.1 Unidades de Exibição (`Mbps`, `ms`, contagens com $n_t = 1000$)

| Entidade | Variável | Modelo | Unidade | $n$ | Parâm. 1 ($\hat{\theta}_1$) | Parâm. 2 ($\hat{\theta}_2$) | Média Ajustada / Obs. | Variância Ajustada / Obs. | Log-Verossimilhança |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `client13` | `download_throughput_bps` | $\text{Gamma}(k, \beta)$ | `Mbps` | 644 | $k = 348{,}7817$ | $\beta = 0{,}587241$ | `593,93 / 593,93` | `1.011,40 / 485,09` | `-3.141,13` |
| `client13` | `upload_throughput_bps` | $\text{Gamma}(k, \beta)$ | `Mbps` | 644 | $k = 173{,}1347$ | $\beta = 0{,}587366$ | `294,76 / 294,76` | `501,84 / 275,06` | `-2.914,84` |
| `client13` | `rtt_download_sec` | $\mathcal{N}(\mu, \sigma^2)$ | `ms` | 644 | $\mu = 11{,}7478$ | $\sigma^2 = 31{,}9420$ | `11,75 / 11,75` | `31,94 / 31,99` | `-2.029,18` |
| `client13` | `rtt_upload_sec` | $\mathcal{N}(\mu, \sigma^2)$ | `ms` | 644 | $\mu = 12{,}9864$ | $\sigma^2 = 24{,}9094$ | `12,99 / 12,99` | `24,91 / 24,95` | `-1.949,11` |
| `client13` | `packet_loss_percent` | $\text{Bin}(n_t, p)$ | `contagem` | 644 | $p = 0{,}053365$ | $n_t = 1000$ | `53,36 / 53,36` | `50,52 / 146,82` | `-2.878,24` |
| `client10` | `download_throughput_bps` | $\text{Gamma}(k, \beta)$ | `Mbps` | 664 | $k = 1{,}3012$ | $\beta = 0{,}005614$ | `231,79 / 231,79` | `41.291,59 / 27.568,48` | `-4.266,82` |
| `client10` | `upload_throughput_bps` | $\text{Gamma}(k, \beta)$ | `Mbps` | 664 | $k = 9{,}9355$ | $\beta = 0{,}266025$ | `37,35 / 37,35` | `140,39 / 85,90` | `-2.560,88` |
| `client10` | `rtt_download_sec` | $\mathcal{N}(\mu, \sigma^2)$ | `ms` | 664 | $\mu = 87{,}2024$ | $\sigma^2 = 10.680{,}2035$ | `87,20 / 87,20` | `10.680,20 / 10.696,31` | `-4.021,86` |
| `client10` | `rtt_upload_sec` | $\mathcal{N}(\mu, \sigma^2)$ | `ms` | 664 | $\mu = 67{,}7309$ | $\sigma^2 = 8.774{,}7379$ | `67,73 / 67,73` | `8.774,74 / 8.787,97` | `-3.956,61` |
| `client10` | `packet_loss_percent` | $\text{Bin}(n_t, p)$ | `contagem` | 664 | $p = 0{,}014782$ | $n_t = 1000$ | `14,78 / 14,78` | `14,56 / 828,99` | `-14.694,82` |

*(No Binomial: `client13` soma $x_{\text{tot}} = 34.367$ em $n_{\text{tot}} = 644.000$; `client10` soma $x_{\text{tot}} = 9.815$ em $n_{\text{tot}} = 664.000$. Os equivalentes em SI `bps` e `s` constam em [`mle_estimates_si.csv`](../reports/tables/mle_estimates_si.csv): ex. $\hat{\beta}_{\text{bps}} = 5{,}8724 \times 10^{-7}$ para download de `client13` e $5{,}6135 \times 10^{-9}$ para `client10`.)*

---

## 3. Diagnóstico Visual dos 5 Modelos (`reports/figures/mle_diag_*.png`)

1. **Throughput de Download — $\text{Gamma}(k, \beta)$ ([`mle_diag_download_throughput_client13_vs_client10.png`](../reports/figures/mle_diag_download_throughput_client13_vs_client10.png)):**
   - **`client13`:** o *inset* `Zoom P01–P99` (`583–601 Mbps`) evidencia como a concentração abrupta perto do teto de `600 Mbps` combinada a dois *outliers* na cauda esquerda (`132,99` e `305 Mbps`) puxa o ajuste MLE para baixo do pico empírico ($\hat{k} = 348{,}78$, variância ajustada `1.011,40 Mbps²` vs. observada `485,09 Mbps²`), pois o termo $\log y_i$ na verossimilhança Gamma penaliza fortemente valores pequenos. No QQ-plot, o platô horizontal próximo a `600 Mbps` confirma o teto físico do link frente à cauda direita teórica (`~700 Mbps`).
   - **`client10`:** distribuição fortemente bimodal (`~80 Mbps` em servidores remotos vs. `~420 Mbps` em locais/misto), fazendo com que o ajuste unimodal $\text{Gamma}(1{,}30; 0{,}0056)$ gere uma curva quase monotônica decrescente sobre o vale intermediário. O QQ-plot exibe uma curva em "S" e saturação horizontal em `~425 Mbps` enquanto os quantis teóricos ultrapassam `1.400 Mbps`.

2. **Throughput de Upload — $\text{Gamma}(k, \beta)$ ([`mle_diag_upload_throughput_client13_vs_client10.png`](../reports/figures/mle_diag_upload_throughput_client13_vs_client10.png)):**
   - **`client13`:** assimetria negativa (cauda à esquerda até `56,83 Mbps` e acúmulo em `~300 Mbps`), oposta à assimetria positiva típica da família Gamma; o QQ-plot acompanha a diagonal no núcleo intermediário (`240–290 Mbps`) e achata no teto de `302,86 Mbps`.
   - **`client10`:** mesmo padrão de assimetria à esquerda (teto em `46,52 Mbps`), com a PDF ajustada $\text{Gamma}(9{,}94; 0{,}2660)$ centrada em torno da média (`37,35 Mbps`) e superestimando a cauda superior teórica acima de `46 Mbps` no QQ-plot.

3. **RTT de Download — $\mathcal{N}(\mu, \sigma^2)$ ([`mle_diag_rtt_download_client13_vs_client10.png`](../reports/figures/mle_diag_rtt_download_client13_vs_client10.png)):**
   - **`client13`:** captura bem a escala central ($\hat{\mu} = 11{,}75\text{ ms}$, $\hat{\sigma} = 5{,}65\text{ ms}$, massa negativa teórica $P(R < 0) = 1{,}88\%$), mas o *inset* `Zoom P01–P99` revela **quantização discreta em milissegundos inteiros** (`8, 9, 10, 12, 14, 15 ms`) em **todos os 7 servidores** (`87,1%` das medições no geral; faixa de `81,2%` em `server07` a `100,0%` em `server03`, incluindo `89,8%` em `server04`, `91,1%` em `server05` e `96,4%` em `server06`), produzindo pequenos degraus no QQ-plot além de dois *outliers* superiores (`80` e `117 ms`).
   - **`client10`:** a bimodalidade de roteamento (`~15 ms` vs. `~227 ms`) inflaciona $\hat{\sigma}_{\text{MLE}}$ para `103,35 ms` ($\hat{\sigma}_{\text{MLE}} > \hat{\mu}_{\text{MLE}}$). Como consequência, o modelo Normal atribui **`19,94%` de probabilidade a RTTs negativos fisicamente impossíveis ($r < 0$)** (quantis teóricos até `-240 ms` no QQ-plot), enquanto os dados reais exibem uma quebra em degrau entre o cluster local (`~15 ms`) e o remoto (`~220–250 ms`).

4. **RTT de Upload — $\mathcal{N}(\mu, \sigma^2)$ ([`mle_diag_rtt_upload_client13_vs_client10.png`](../reports/figures/mle_diag_rtt_upload_client13_vs_client10.png)):**
   - **`client13`:** comportamento análogo ao RTT de download ($\hat{\mu} = 12{,}99\text{ ms}$, $\hat{\sigma} = 4{,}99\text{ ms}$, $P(R < 0) = 0{,}46\%$), com núcleo bem enquadrado e desvios nos extremos (`80` e `89 ms`).
   - **`client10`:** mesma falha estrutural da suposição unimodal Normal ($\hat{\mu} = 67{,}73\text{ ms}$, $\hat{\sigma} = 93{,}67\text{ ms}$), atribuindo **`23,48%` de massa a RTTs negativos** (quantis teóricos até `-225 ms`) e salto abrupto no QQ-plot entre os dois regimes de rota.

5. **Perda de Pacotes — $\text{Binomial}(n_t = 1000, p)$ ([`mle_diag_packet_loss_client13_vs_client10.png`](../reports/figures/mle_diag_packet_loss_client13_vs_client10.png)):**
   - **Sobredispersão explícita:** em ambos os clientes a média é reproduzida exatamente por $\hat{p}_{\text{MLE}}$, mas a **variância observada das contagens supera em muito a variância teórica $n_t \hat{p}(1 - \hat{p})$**:
     - `client13` ($\hat{p} = 0{,}0534$): variância observada `146,82` vs. teórica `50,52` (**~2,91×**). A PMF concentra-se entre `35` e `75`, acompanhando razoavelmente a inclinação central do QQ-plot, porém subestimando a dispersão e os `0,2%` de zeros exatos.
     - `client10` ($\hat{p} = 0{,}0148$): variância observada `828,99` vs. teórica `14,56` (**~56,92×**). A combinação de **inflação de zeros** (`33,0%` de perdas exatas `0%` e `61,4%` com $x_t = 0$ após discretização com $n_t = 1000$, frente a $P_{\text{Bin}}(X = 0) \approx 3{,}41 \times 10^{-7}$ no *inset* `Zoom x_t ∈ [0, 35]`) com surtos esporádicos até $x_t = 193$ torna a Binomial muito estreita em torno de `15`, gerando inclinação quase vertical no QQ-plot. Cabe ressaltar que o modelo conjugado Beta–Binomial da Seção 4.2 assume um único parâmetro global $p$: com $n_{\text{tot, treino}} \approx 464.000 \gg n_\star = 1000$, sua variância preditiva ($\approx 14{,}59$, apenas `+0,2%` acima de `14,56`) **não absorve** a sobredispersão observada (`828,99`); capturar essa variabilidade exigiria um modelo hierárquico ($p_t \sim \text{Beta}(\alpha, \beta)$ por observação) ou inflacionado em zeros.
