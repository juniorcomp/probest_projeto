# Análise Comparativa da EDA e Seleção de Entidades (`D02`)

Notas analíticas estruturadas para a **Seção 3 (Análise Exploratória — EDA)** do relatório, com base nas tabelas exportadas em [`reports/tables/eda_overall_display.csv`](../reports/tables/eda_overall_display.csv), [`reports/tables/eda_by_client_display.csv`](../reports/tables/eda_by_client_display.csv), [`reports/tables/eda_by_server_display.csv`](../reports/tables/eda_by_server_display.csv), [`reports/tables/eda_cleaning_audit.csv`](../reports/tables/eda_cleaning_audit.csv), [`reports/tables/eda_client_server_summary.csv`](../reports/tables/eda_client_server_summary.csv), [`reports/tables/eda_temporal_split_selected.csv`](../reports/tables/eda_temporal_split_selected.csv) e [`reports/tables/eda_spearman_selected.csv`](../reports/tables/eda_spearman_selected.csv).

---

## 1. Panorama Geral do Dataset Limpo

O arquivo [`data/raw/ndt_tests_corrigido.csv`](../data/raw/ndt_tests_corrigido.csv) contém **7.087 medições** coletadas entre `2025-08-01 00:02:31 UTC` e `2025-08-30 23:54:52 UTC`, distribuídas entre **13 clientes** (`client01`–`client13`) e **7 servidores** (`server01`–`server07`). Após ordenação cronológica e substituição das sentinelas negativas (`< 0`, presentes em apenas **7 linhas = 0,0988%**: 5 falhas no sentido de download com `download_throughput_bps = -1.0`, `rtt_download_sec = -0.001` e `packet_loss_percent = -1.0`; e 2 falhas no sentido de upload com `upload_throughput_bps = -1.0` e `rtt_upload_sec = -1.0`), restam **7.082** observações válidas para download/perda e **7.085** para upload.

| Métrica | Unidade | $n$ | Média | Mediana (`p50`) | Desvio Padrão | `p10` | `p90` | `p95` | `p99` | Mín – Máx |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `download_throughput_bps` | `Mbps` | 7.082 | 506,66 | 596,13 | 335,06 | 86,14 | 908,16 | 912,53 | 925,68 | 0,95 – 933,27 |
| `upload_throughput_bps` | `Mbps` | 7.085 | 378,27 | 297,94 | 301,39 | 45,41 | 845,26 | 897,79 | 911,47 | 0,33 – 921,45 |
| `rtt_download_sec` | `ms` | 7.082 | 48,48 | 11,58 | 67,87 | 4,00 | 122,14 | 220,26 | 233,30 | 2,00 – 398,05 |
| `rtt_upload_sec` | `ms` | 7.085 | 37,49 | 10,86 | 61,11 | 3,44 | 119,84 | 219,83 | 236,53 | 2,00 – 360,23 |
| `packet_loss_percent` | `%` | 7.082 | 1,90 | 0,19 | 3,45 | 0,00 | 6,30 | 9,25 | 18,13 | 0,00 – 22,39 |

### Justificativa dos Quantis Selecionados (`D03`)

Adotou-se o conjunto `{0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99}`:
- **Caudas superiores (`p90`, `p95`, `p99`):** em desempenho de redes, médias e medianas mascaram picos intermitentes de congestionamento e enfileiramento (*bufferbloat*). No dataset global, a mediana de `rtt_download_sec` é apenas `11,58 ms`, mas `p90 = 122,14 ms` (~10,5× maior) e `p99 = 233,30 ms` (~20× maior). Da mesma forma, `packet_loss_percent` tem mediana `0,19%`, enquanto `p95 = 9,25%` e `p99 = 18,13%` expõem surtos severos de descarte que degradam o controle de congestionamento TCP.
- **Cauda inferior (`p10`) e quartis (`p25`, `p50`, `p75`):** para *throughput*, a degradação aparece na cauda esquerda (`p10 = 86,14 Mbps` no download e `45,41 Mbps` no upload, frente a medianas de `596,13 Mbps` e `297,94 Mbps`), enquanto a distância interquartil (`p75 - p25`) mede a dispersão robusta frente a outliers extremos.

---

## 2. Comparação entre os 7 Servidores

O volume de medições não é uniforme entre servidores: `server07` concentra **52,9%** do dataset (`n = 3.744` download / `3.746` upload), enquanto `server01`–`server06` têm entre `536` e `579` testes cada (~7,6%–8,2% por servidor). A análise descritiva revela **três clusters operacionais bem definidos**:

1. **Servidores locais / baixa latência (`server01`, `server02`, `server03`):**
   - `rtt_download_sec` baixíssimo e muito concentrado: médias entre `11,29 ms` (`server01`) e `11,47 ms` (`server03`), medianas idênticas de `11,00 ms` e desvios padrão reduzidos (`2,28`–`2,54 ms`; `p99 <= 18,65 ms`).
   - `rtt_upload_sec` igualmente baixo (`12,64`–`13,06 ms`, `dp 4,02`–`4,31 ms`).
   - Maiores vazões do conjunto: download médio entre `637,07` e `642,23 Mbps` (medianas `761,76`–`768,34 Mbps`) e upload médio entre `437,09` e `448,24 Mbps`.
   - Perda de pacotes moderada e parecida entre si: média `1,99%`–`2,26%` (mediana `0,80%`–`1,02%`, `p99` em `11,24%`–`11,67%`).

2. **Servidores remotos / alta latência (`server04`, `server05`, `server06`):**
   - RTT médio **~11× maior** que o cluster local: `rtt_download_sec` com médias entre `123,08 ms` (`server05`) e `129,43 ms` (`server06`), medianas em `118,39`–`118,95 ms`, `p90` entre `223,49` e `227,66 ms` e máximos até `398,05 ms`; padrão idêntico em `rtt_upload_sec` (`124,03`–`130,85 ms`).
   - *Throughput* severamente reduzido pelo produto banda-atraso (BDP) e janelas TCP: download médio cai para `196,92`–`205,37 Mbps` (~3,1× menor que `server01`–`03`) e upload médio para `157,25`–`158,27 Mbps`.
   - Perda assimétrica com excesso de zeros: mediana `0,00%` nos três servidores, mas médias entre `1,94%` e `2,75%` e cauda superior pesada (`p95` de `12,03%` a `17,38%`; `p99` de `18,99%` a `20,35%`).

3. **Servidor dominante / comportamento misto (`server07`, `n = 3.744` / `3.746`):**
   - Combina alta vazão (`download` médio `585,53 Mbps`, mediana `709,31 Mbps`; `upload` médio `449,14 Mbps`, mediana `513,25 Mbps`) e `rtt_upload_sec` muito baixo e estável (`7,64 ± 5,12 ms`, `p99 = 19,74 ms`), com um `rtt_download_sec` fortemente assimétrico/multimodal (mediana `9,00 ms`, média `29,63 ms`, `dp = 53,68 ms`, `p90 = 117,00 ms`, `p99 = 229,67 ms`).
   - Perda de pacotes com mediana baixa (`0,089%`), porém média de `1,67%` e `p99 = 13,48%`.

---

## 3. Comparação entre os 13 Clientes e Estrutura `client × server`

O cruzamento `client × server` confirma que **todos os 13 clientes realizam medições contra todos os 7 servidores** em proporções similares (~249–343 testes no `server07` e ~22–65 testes em cada um de `server01`–`server06`, totalizando entre `461` linhas no `client04` e `664` linhas no `client10`). Portanto, as diferenças observadas entre clientes refletem características próprias de acesso/roteamento de cada cliente e sua interação com os clusters de servidores.

Identificam-se **quatro perfis comportamentais** entre os 13 clientes:

1. **Alta vazão bimodal + baixa perda (`client01`, `client02`, `client03`, `client04`, `client06`, `client07`, `client09`):**
   - Atingem `~707–891 Mbps` de download nos servidores `server01`–`03` e `server07`, mas caem para `~141–176 Mbps` em `server04`–`06` (onde o RTT sobe para `~116–138 ms`), gerando distribuições bimodais de alta variância (`dp ≈ 288–351 Mbps`).
   - **`client01`** lidera o dataset em vazão média de download (`650,33 Mbps`, mediana `892,83 Mbps`) e upload (`714,05 Mbps`, mediana `878,88 Mbps`), com perda média baixa (`0,52%`, mediana `0,005%`). **`client09`** apresenta comportamento muito próximo em download (`645,24 Mbps`, mediana `894,13 Mbps`) e menor perda do grupo (`0,48%`), mas upload mais disperso (`452,65 ± 388,71 Mbps`).

2. **Alta perda / enlaces degradados (`client05`, `client08`):**
   - **`client05`** registra a maior perda média do dataset (`6,31%`, mediana `8,28%`, `p95 = 13,83%`), acompanhada de download reduzido (`309,53 Mbps`, mediana `106,96 Mbps`).
   - **`client08`** possui a menor mediana de download (`96,40 Mbps`, média `233,89 Mbps`), perda média elevada (`5,06%`, maior máximo do dataset: `22,39%`, `p99 = 20,86%`) e **quebra de regime não estacionária** ao longo do mês: nos primeiros 70% das amostras a média de download é `89,7 Mbps` (perda `6,99%`), saltando para `569,0 Mbps` (perda `0,57%`) nos 30% finais — o que comprometeria a hipótese i.i.d. no split temporal 70/30.

3. **Forte assimetria e rota longa extrema (`client10`, `client12`):**
   - Para os servidores `server04`–`06`, o RTT médio desses dois clientes salta para **`225,9–228,9 ms`** (praticamente o dobro dos `~120 ms` dos demais clientes), elevando o RTT global médio para `87,20 ms` (`client10`) e `86,49 ms` (`client12`), com `p99` acima de `243 ms`.
   - **`client10`** apresenta o menor upload de todo o dataset (`37,35 ± 9,27 Mbps`, mediana `40,76 Mbps`, máximo `46,52 Mbps`), download moderado/baixo (`231,79 ± 166,04 Mbps`) e maior RTT download médio (`87,20 ± 103,42 ms`, máx. `398,05 ms`), com perda média `1,48%` (mediana `0,007%`, `p90 = 6,29%`).
   - **`client12`** tem download maior (`464,77 ± 284,88 Mbps`), upload baixo (`92,17 ± 30,42 Mbps`) e a menor taxa de perda de pacotes do dataset (`0,064%`, mediana `0,006%`, `p99 = 0,28%`).

4. **Baixa latência homogênea entre servidores (`client11`, `client13`):**
   - Diferentemente de todos os outros clientes, mantêm RTT médio entre `10 ms` e `15 ms` inclusive ao testar `server04`–`06`.
   - **`client11`** tem RTT download `12,88 ± 6,24 ms`, download médio `504,63 ± 288,49 Mbps` (multimodal entre servidores) e perda `1,20%`.
   - **`client13`** exibe o comportamento **mais estável e unimodal** de todo o dataset: download `593,93 ± 22,02 Mbps` (mediana `596,14 Mbps`, `p10 = 591,23 Mbps`, `p99 = 600,70 Mbps`), upload `294,76 ± 16,58 Mbps` (mediana `298,96 Mbps`), RTT download `11,75 ± 5,66 ms` e RTT upload `12,99 ± 4,99 ms`. Em contrapartida, apresenta perda de pacotes persistentemente elevada (`5,34 ± 1,21%`, mediana `5,55%`, `p10 = 3,77%`).

---

## 4. Decisão `D02`: Seleção de `client13` e `client10` (Partes 1 e 2)

Selecionou-se o par **`client13` e `client10`** tanto para a **Parte 1** (gráficos exploratórios, MLE e Inferência Bayesiana) quanto para a **Parte 2** (Testes de Razão de Verossimilhança — LRT).

### Comparativo Direto das 5 Métricas

| Entidade | Variável (Unidade) | $n$ | Média | Mediana | Desvio Padrão | `p10` | `p90` | `p99` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `client13` | `download_throughput_bps` (`Mbps`) | 644 | 593,93 | 596,14 | 22,02 | 591,23 | 598,63 | 600,70 |
| `client10` | `download_throughput_bps` (`Mbps`) | 664 | 231,79 | 221,14 | 166,04 | 32,15 | 416,49 | 423,38 |
| `client13` | `upload_throughput_bps` (`Mbps`) | 644 | 294,76 | 298,96 | 16,58 | 281,26 | 301,40 | 302,63 |
| `client10` | `upload_throughput_bps` (`Mbps`) | 664 | 37,35 | 40,76 | 9,27 | 23,16 | 45,59 | 46,33 |
| `client13` | `rtt_download_sec` (`ms`) | 644 | 11,75 | 11,93 | 5,66 | 8,00 | 15,00 | 20,23 |
| `client10` | `rtt_download_sec` (`ms`) | 664 | 87,20 | 15,27 | 103,42 | 6,98 | 230,65 | 246,04 |
| `client13` | `rtt_upload_sec` (`ms`) | 644 | 12,99 | 14,28 | 4,99 | 8,63 | 15,34 | 23,67 |
| `client10` | `rtt_upload_sec` (`ms`) | 664 | 67,73 | 16,56 | 93,74 | 10,10 | 233,53 | 247,18 |
| `client13` | `packet_loss_percent` (`%`) | 644 | 5,34 | 5,55 | 1,21 | 3,77 | 6,70 | 7,43 |
| `client10` | `packet_loss_percent` (`%`) | 664 | 1,48 | 0,007 | 2,88 | 0,00 | 6,29 | 10,89 |

### Estabilidade Temporal (Split 70% Treino / 30% Teste)

Valores exportados em [`reports/tables/eda_temporal_split_selected.csv`](../reports/tables/eda_temporal_split_selected.csv) (`client13`: $n_{\text{treino}} = 450$, $n_{\text{teste}} = 194$; `client10`: $n_{\text{treino}} = 464$, $n_{\text{teste}} = 200$; janela `2025-08-01` .. `2025-08-30`):

| Entidade | Variável (`Unidade`) | Média Treino / Teste ($\Delta\%$) | Mediana Treino / Teste ($\Delta\%$) |
| :--- | :--- | :---: | :---: |
| `client13` | `download_throughput_bps` (`Mbps`) | `594,11 / 593,53` (`-0,10%`) | `595,97 / 596,64` (`+0,11%`) |
| `client13` | `upload_throughput_bps` (`Mbps`) | `294,80 / 294,68` (`-0,04%`) | `298,91 / 299,13` (`+0,07%`) |
| `client13` | `rtt_download_sec` (`ms`) | `11,71 / 11,83` (`+1,06%`) | `11,92 / 11,98` (`+0,48%`) |
| `client13` | `rtt_upload_sec` (`ms`) | `12,79 / 13,44` (`+5,10%`) | `14,44 / 12,64` (`-12,41%`) |
| `client13` | `packet_loss_percent` (`%`) | `5,32 / 5,37` (`+1,03%`) | `5,49 / 5,63` (`+2,53%`) |
| `client10` | `download_throughput_bps` (`Mbps`) | `246,85 / 196,84` (`-20,26%`) | `326,71 / 85,03` (`-73,97%`) |
| `client10` | `upload_throughput_bps` (`Mbps`) | `37,37 / 37,30` (`-0,17%`) | `40,91 / 39,71` (`-2,95%`) |
| `client10` | `rtt_download_sec` (`ms`) | `87,52 / 86,46` (`-1,21%`) | `15,16 / 15,70` (`+3,57%`) |
| `client10` | `rtt_upload_sec` (`ms`) | `68,48 / 65,99` (`-3,63%`) | `16,30 / 16,90` (`+3,65%`) |
| `client10` | `packet_loss_percent` (`%`) | `1,32 / 1,84` (`+39,40%`) | `0,007 / 0,010` (`+34,55%`) |

### Razões Metodológicas da Escolha

1. **Qualidade amostral:** são duas das maiores séries do dataset (`n = 644` e `n = 664`), cobrem integralmente o mês de agosto de 2025 e possuem **zero sentinelas negativas**.
2. **Comportamento temporal contrastante no split 70/30:** `client13` é praticamente estacionário nas cinco métricas (variação na média $\le 5,1\%$ e `< 1,1%` em download, RTT de download e perda). Já `client10` mantém upload e RTT estáveis, mas apresenta ***drift* temporal moderado** em `download_throughput_bps` (queda de `-20,3%` na média, de `246,85` para `196,84 Mbps`, e deslocamento da mediana de `326,71` para `85,03 Mbps`) e em `packet_loss_percent` (alta de `+39,4%` na média, de `1,32%` para `1,84%`). Diferentemente da quebra abrupta de ~6× observada em `client08` (`89,7` para `569,0 Mbps`), esse *drift* moderado enriquece a discussão da *posterior predictive* e das limitações da hipótese i.i.d. na Seção 3.3.
3. **Contraste estatístico e riqueza diagnóstica:**
   - Em *throughput* e *RTT*, `client13` representa um perfil **unimodal e concentrado** (ideal para testar aderência limpa aos modelos Gamma e Normal), enquanto `client10` exibe **assimetria acentuada, cauda pesada e multimodalidade** induzida por roteamento (`~15 ms` vs. `~227 ms` em `server04–06`), permitindo discutir objetivamente nos QQ-plots onde as hipóteses paramétricas funcionam e onde falham.
   - Em *perda de pacotes*, `client13` apresenta perda crônica (~`5,34%`, raramente zero), enquanto `client10` concentra-se próximo de zero (mediana `0,007%`) com surtos esporádicos (`p99 = 10,89%`).
4. **Continuidade direta para a Parte 2 (LRT):** usar o mesmo par `client13` vs. `client10` na Seção 6 conecta os modelos ajustados na Parte 1 aos testes de hipótese para igualdade de taxas ($\beta_A = \beta_B$ em throughput) e igualdade de médias ($\mu_A = \mu_B$ em RTT).


---

## 5. Análise Gráfica das Distribuições e Modelos Paramétricos Candidatos (`D08`)

As seis figuras geradas via [`src/plots.py`](../src/plots.py) em `reports/figures/` confirmam visualmente os padrões observados nas tabelas descritivas e fundamentam a escolha dos modelos paramétricos da Seção 3.1:

1. **Histogramas de Throughput ([`eda_hist_throughput_client13_vs_client10.png`](../reports/figures/eda_hist_throughput_client13_vs_client10.png)):**
   - **`client13`:** distribuição fortemente concentrada próximo ao teto de `600 Mbps` no download (média `593,93 Mbps`, mediana `596,14 Mbps`) e `300 Mbps` no upload (média `294,76 Mbps`, mediana `298,96 Mbps`), com raros outliers na cauda esquerda (`132,99 Mbps` em download; `56,83 Mbps` em upload); os painéis *Zoom P01–P99* detalham a assimetria negativa do núcleo sem ocultar os outliers do cálculo.
   - **`client10`:** comportamento multimodal no download (picos próximos a `80 Mbps` — associados aos servidores remotos — e `420 Mbps`, média `231,79 Mbps` vs. mediana `221,14 Mbps`) e assimetria negativa pronunciada no upload (média `37,35 Mbps` < mediana `40,76 Mbps`, teto em `46,52 Mbps`).
2. **Histogramas de RTT e Cauda `P99` ([`eda_hist_rtt_client13_vs_client10.png`](../reports/figures/eda_hist_rtt_client13_vs_client10.png)):**
   - **`client13`:** núcleo unimodal compacto entre `7 ms` e `20 ms` (evidenciado nos painéis *Zoom P01–P99*) tanto no download (média `11,75 ms`, mediana `11,93 ms`, `p99 = 20,23 ms`) quanto no upload (média `12,99 ms`, mediana `14,28 ms`, `p99 = 23,67 ms`), com poucos outliers até ~`117 ms`.
   - **`client10`:** separação bimodal nítida entre o bloco local/misto (`~10–25 ms`, mediana `15,27 ms` em download e `16,56 ms` em upload) e o bloco remoto `server04–06` (`~215–255 ms`), puxando a média para `87,20 ms` (download) e `67,73 ms` (upload) e o `p99` para `246,04 ms` e `247,18 ms`.
3. **Histogramas de Perda de Pacotes ([`eda_hist_packet_loss_client13_vs_client10.png`](../reports/figures/eda_hist_packet_loss_client13_vs_client10.png)):**
   - **`client13`:** apenas `0,2%` de zeros exatos, concentrando-se em torno de `3%–7%` (média `5,34%`, mediana `5,55%`).
   - **`client10`:** forte inflação de zeros (`33,0%` de medições com perda exata `0%`, mediana `0,007%` — exibida como `0,01` com 2 casas decimais na legenda), mas com cauda longa esporádica até ~`19,3%` (média `1,48%`, massa secundária em `5%–8%`).
4. **Boxplots Comparativos e Panorama Geral ([`eda_box_metrics_client13_vs_client10.png`](../reports/figures/eda_box_metrics_client13_vs_client10.png) e [`eda_box_overview_clientes_servidores.png`](../reports/figures/eda_box_overview_clientes_servidores.png)):**
   - Os boxplots das 5 métricas evidenciam a distância de escala e dispersão entre `client13` (IIQ estreito em vazão e RTT, perda elevada consistente) e `client10` (IIQ amplo em download e RTT de download, upload comprimido abaixo de `50 Mbps` e dezenas de outliers superiores em perda).
   - O panorama geral dos 13 clientes e 7 servidores confirma visualmente os **3 clusters de servidores** (`server01–03` locais rápidos, `server04–06` remotos de alta latência/baixa vazão e `server07` misto dominante) e mostra como `client13` escapa da penalidade de latência observada nos demais clientes.
5. **Scatter Plot Throughput vs. RTT de Download ([`eda_scatter_throughput_vs_rtt_client13_vs_client10.png`](../reports/figures/eda_scatter_throughput_vs_rtt_client13_vs_client10.png)):**
   - Ambos os clientes exibem correlação monotônica negativa moderada a forte segundo Spearman ([`eda_spearman_selected.csv`](../reports/tables/eda_spearman_selected.csv)): $\rho_s = -0{,}528$ (`client13`, $n = 644$, $p = 1{,}88 \times 10^{-47}$) e $\rho_s = -0{,}595$ (`client10`, $n = 664$, $p = 8{,}15 \times 10^{-65}$).
   - Em `client10`, fica explícito o efeito do **produto banda-atraso (BDP)** por cluster de servidor: todas as medições em `Remotos (server04–06)` (além de parte do `server07` roteado para a mesma faixa de `215–250 ms`) ficam confinadas abaixo de `~90 Mbps`, enquanto os testes com `RTT < 25 ms` alcançam até `~425 Mbps`. Já em `client13`, quase todos os servidores permanecem abaixo de `25 ms` e sustentam `~580–601 Mbps`.

### Tabela de Modelos Paramétricos Candidatos (`D08`)

| Variável | Modelo Candidato | Suporte / Parametrização | Justificativa da EDA | Limitações Antecipadas (para Seções 3.2–3.3) |
| :--- | :--- | :--- | :--- | :--- |
| `download_throughput_bps` | **$\text{Gamma}(k, \beta)$** | $y > 0$, shape $k > 0$, rate $\beta > 0$ | Variável estritamente positiva e contínua; acomoda assimetria e caudas de taxa de transmissão (Seções 4.3 e 6.1). | Unimodal: não captura diretamente a bimodalidade de `client10` (`~80` vs. `~420 Mbps`) nem concentração abrupta de `client13` no teto de `600 Mbps`. |
| `upload_throughput_bps` | **$\text{Gamma}(k, \beta)$** | $y > 0$, shape $k > 0$, rate $\beta > 0$ | Mesmo suporte estritamente positivo; mantém simetria de modelagem com download e com o LRT Gama–Gama. | Assimetria à esquerda (teto de banda em `~300 Mbps` para `client13` e `~46 Mbps` para `client10`) tende a aparecer nos QQ-plots. |
| `rtt_download_sec` | **$\mathcal{N}(\mu, \sigma^2)$** | $r \in \mathbb{R}$, média $\mu$, variância $\sigma^2$ | Alinhado às Seções 4.1 e 6.2; representa bem o núcleo simétrico de `client13` (`11,75 ± 5,66 ms`). | Suporte inclui negativos (irrelevante quando $\mu \gg \sigma$, mas problemático quando $\sigma > \mu$ como em `client10`), e falha na bimodalidade `15 ms` vs. `225 ms`. |
| `rtt_upload_sec` | **$\mathcal{N}(\mu, \sigma^2)$** | $r \in \mathbb{R}$, média $\mu$, variância $\sigma^2$ | Mesmo modelo de latência (Seções 4.1 e 6.2); ajusta o núcleo unimodal de `client13` (`12,99 ± 4,99 ms`). | Caudas pesadas e segundo modo em `~225 ms` (`client10`) causarão desvios nas caudas do QQ-plot Normal. |
| `packet_loss_percent` | **$\text{Binomial}(n_t, p)$** | $p = \text{loss\%}/100 \in [0,1]$, $X_t \sim \text{Bin}(n_t, p)$ | Proporção limitada a $[0, 1]$, compatível com a prior conjugada Beta na Seção 4.2 (com $n_t$ fixo a confirmar em `D05`). | Assume probabilidade $p$ constante (i.i.d.) e $n_t$ fixo; subestima sobredispersão e excesso de zeros em `client10` (`33,0%` zeros vs. picos de `19%`). |
