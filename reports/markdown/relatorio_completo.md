# Análise Estatística, MLE, Inferência Bayesiana e Testes de Razão de Verossimilhança em Medições M-Lab NDT

**Projeto Prático — Partes 1 e 2**

- **Disciplinas:** COE241 — Estatística e Modelos Probabilísticos / COS868 — Probabilidade e Estatística para Aprendizado de Máquina
- **Período:** Segundo Semestre de 2026
- **Professora:** Rosa Maria Meri Leão
- **Autores:** João Batista Alves Brasil Junior, Jeson Wen Chen
- **Link para o código:** https://github.com/juniorcomp/probest_projeto
- **Versão principal em LaTeX:** [`reports/latex/main.tex`](../latex/main.tex)

---

## Sumário

- **Parte 1 — Análise Exploratória, MLE e Inferência Bayesiana**
  - [1. Introdução](#1-introdução)
  - [2. Descrição do Dataset](#2-descrição-do-dataset)
  - [3. Análise Exploratória de Dados (EDA)](#3-análise-exploratória-de-dados-eda)
  - [4. Modelagem e Inferência](#4-modelagem-e-inferência)
  - [5. Discussão e Conclusão (Parte 1)](#5-discussão-e-conclusão-parte-1)
  - [6. Uso de Ferramentas de IA e Link para o Código (Parte 1)](#6-uso-de-ferramentas-de-ia-e-link-para-o-código-parte-1)
- **Parte 2 — Teste de Hipótese (Razão de Verossimilhança — LRT)**
  - [1. Teste de Hipótese (Razão de Verossimilhança — LRT)](#1-teste-de-hipótese-razão-de-verossimilhança--lrt)
  - [2. Discussão e Conclusão (Parte 2)](#2-discussão-e-conclusão-parte-2)
  - [3. Uso de Ferramentas de IA e Link para o Código (Parte 2)](#3-uso-de-ferramentas-de-ia-e-link-para-o-código-parte-2)

---

# Parte 1 — Análise Exploratória, MLE e Inferência Bayesiana

## 1. Introdução

O desempenho de conexões na Internet é regido por fenômenos estocásticos altamente heterogêneos — congestionamento de filas, roteamento interdomínio, interação do produto banda-atraso (BDP) no controle TCP e surtos intermitentes de descarte de pacotes — nos quais médias globais frequentemente ocultam degradações severas percebidas pelo usuário final. O objetivo deste projeto é aplicar métodos rigorosos de Estatística Descritiva, Estimação por Máxima Verossimilhança (MLE), Inferência Bayesiana com *priors* conjugadas e Testes de Razão de Verossimilhança (LRT) a medições reais da plataforma *Measurement Lab Network Diagnostic Tool* (M-Lab NDT).

Na **Parte 1**, o trabalho executa quatro frentes principais:
1. **Auditoria e pré-processamento:** tratamento determinístico de valores sentinela negativos, conversão de escala percentual para fração unitária e ordenação cronológica em UTC;
2. **Análise Exploratória de Dados (EDA):** sumarização das cinco variáveis de interesse para os 13 clientes e 7 servidores com quantis de cauda ($P_{10}, P_{90}, P_{95}, P_{99}$), seleção de um par contrastante de entidades (`client13` e `client10`), análise gráfica e proposição de famílias paramétricas candidatas;
3. **Máxima Verossimilhança (MLE):** cálculo de $\hat{\theta}_{\text{MLE}}$ para os cinco modelos candidatos e diagnóstico de aderência por sobreposição de densidade/massa e QQ-plots;
4. **Inferência Bayesiana:** atualização conjugada (*Normal–Normal*, *Beta–Binomial* e *Gama–Gama*) sob particionamento temporal 70% treino / 30% teste livre de *data leakage*, avaliação da *posterior predictive* frente aos dados futuros reais e análise de sensibilidade entre *priors* fracamente informativa e informativa.

Na **Parte 2**, os mesmos modelos paramétricos são utilizados para formular e resolver analiticamente dois Testes de Razão de Verossimilhança (LRT), comparando o par selecionado em *throughput* (Gama–Gama) e latência RTT (Normal–Normal).

Como **hipóteses iniciais** orientadoras da investigação, postula-se que: (i) os servidores se particionam em regimes geográficos/topológicos distintos de latência, induzindo multimodalidade em clientes sujeitos a roteamento heterogêneo; (ii) a taxa de vazão e o RTT exibem correlação negativa pelo efeito BDP; (iii) modelos unimodais i.i.d. clássicos aderem bem a enlaces estáveis, mas apresentam limitações diagnósticas diante de tetos físicos de banda, quantização discreta de RTT, bimodalidade, inflação de zeros e *drift* temporal; e (iv) sob amostras de tamanho moderado ($n \approx 450\text{--}664$), *priors* fracamente informativas produzem estimativas praticamente indistinguíveis do MLE, enquanto *priors* informativas só deslocam fortemente a *posterior* onde a variância dos dados é alta ou a soma amostral é reduzida.

---

## 2. Descrição do Dataset

O conjunto de dados analisado (`data/raw/ndt_tests_corrigido.csv`) contém **7.087 medições** NDT sem valores vazios ou erros de leitura, coletadas ao longo de aproximadamente 30 dias entre `2025-08-01 00:02:31 UTC` e `2025-08-30 23:54:52 UTC`. Os registros cobrem **13 clientes** (`client01` a `client13`) e **7 servidores** (`server01` a `server07`), estruturados em oito colunas:

- `timestamp`: data e hora da coleta em UTC;
- `download_throughput_bps` e `upload_throughput_bps`: taxas de transferência de download e upload em bits por segundo (`bps`), convertidas para `Mbps` ($\times 10^{-6}$) nas tabelas e figuras de exibição mantendo os cálculos internos em SI;
- `rtt_download_sec` e `rtt_upload_sec`: tempo de ida e volta (*Round-Trip Time*) em segundos (`s`), exibidos em milissegundos (`ms`, $\times 10^3$);
- `packet_loss_percent`: perda de pacotes registrada na escala percentual $[0, 100]$, convertida obrigatoriamente para fração unitária $p_t = \text{packet\_loss\_percent} / 100 \in [0, 1]$ antes da modelagem Beta–Binomial;
- `client` e `server`: identificadores categóricos do cliente de origem e do servidor de destino.

### Pré-processamento e Reprodutibilidade

A auditoria automática em [`src/data.py`](../../src/data.py) identificou três cuidados indispensáveis antes de qualquer modelagem estatística:

1. **Tratamento de sentinelas negativas (`< 0`):** exatamente **7 linhas** (`0,0988%` do total) contêm códigos de erro negativos indicando falha unilateral do teste — 5 linhas com falha no sentido de download (`download_throughput_bps = -1.0`, `rtt_download_sec = -0.001` e `packet_loss_percent = -1.0`, porém com upload válido) e 2 linhas com falha no sentido de upload (`upload_throughput_bps = -1.0` e `rtt_upload_sec = -1.0`, com download válido). Seguindo a decisão metodológica `D01`, substituiu-se qualquer métrica com valor `< 0` por `NaN` por variável, preservando a direção válida da medição. Após essa limpeza, restam **7.082** observações válidas de download/perda e **7.085** de upload (com suporte estritamente positivo em todas as vazões e RTTs).
2. **Ordenação cronológica em UTC:** o arquivo CSV bruto não vem ordenado por `timestamp`. Todos os dados limpos são ordenados deterministicamente por `(timestamp, client, server)` em `data/processed/ndt_tests_clean.csv` antes do particionamento temporal 70% treino / 30% teste da Seção 4.2.
3. **Preservação de escala:** todas as transformações de unidade (`bps` → `Mbps`, `s` → `ms` e `%` → `[0, 1]`) são aplicadas de forma consistente tanto aos dados quanto aos hiperparâmetros e estimadores (na Gamma, $k$ é invariante à escala $c = 10^{-6}$, enquanto $\beta_{\text{Mbps}} = \beta_{\text{bps}}/c$; na Normal, $\mu \mapsto c\mu$ e $\sigma^2 \mapsto c^2\sigma^2$).

---

## 3. Análise Exploratória de Dados (EDA)

### 3.1 Estatísticas Descritivas Globais e Justificativa dos Quantis

Tabela exportada por [`src/eda.py`](../../src/eda.py) (`eda_overall_display.csv`, `ddof=1`):

| Variável | Unid. | $n$ | Média | Mediana | Var. | DP | $P_{10}$ | $P_{90}$ | $P_{95}$ | $P_{99}$ | Mín – Máx |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Throughput DL | Mbps | 7.082 | 506,66 | 596,13 | 112.265,9 | 335,06 | 86,14 | 908,16 | 912,53 | 925,68 | 0,95–933,27 |
| Throughput UL | Mbps | 7.085 | 378,27 | 297,94 | 90.833,0 | 301,39 | 45,41 | 845,26 | 897,79 | 911,47 | 0,33–921,45 |
| RTT DL | ms | 7.082 | 48,48 | 11,58 | 4.606,3 | 67,87 | 4,00 | 122,14 | 220,26 | 233,30 | 2,00–398,05 |
| RTT UL | ms | 7.085 | 37,49 | 10,86 | 3.734,3 | 61,11 | 3,44 | 119,84 | 219,83 | 236,53 | 2,00–360,23 |
| Perda | % | 7.082 | 1,90 | 0,19 | 11,90 | 3,45 | 0,00 | 6,30 | 9,25 | 18,13 | 0,00–22,39 |

Adotou-se o conjunto de quantis $\{0{,}10;\; 0{,}25;\; 0{,}50;\; 0{,}75;\; 0{,}90;\; 0{,}95;\; 0{,}99\}$ por sua relevância direta na engenharia de desempenho de redes:

- **Caudas superiores ($P_{90}, P_{95}, P_{99}$):** métricas de latência e perda têm assimetria severa à direita, fazendo com que média e mediana mascarem eventos críticos de congestionamento e *bufferbloat*. No conjunto global, a mediana de `rtt_download_sec` é de apenas `11,58 ms`, mas $P_{90} = 122{,}14\text{ ms}$ ($\approx 10{,}5\times$ maior) e $P_{99} = 233{,}30\text{ ms}$ ($\approx 20\times$ maior). Analogamente, `packet_loss_percent` apresenta mediana de `0,19%`, enquanto $P_{95} = 9{,}25\%$ e $P_{99} = 18{,}13\%$ expõem surtos severos de descarte capazes de derrubar a janela de congestionamento TCP.
- **Cauda inferior ($P_{10}$) e quartis ($P_{25}, P_{50}, P_{75}$):** para *throughput*, a degradação de qualidade manifesta-se na cauda esquerda ($P_{10} = 86{,}14\text{ Mbps}$ no download e `45,41 Mbps` no upload, frente às medianas de `596,13 Mbps` e `297,94 Mbps`), enquanto o intervalo interquartil ($P_{75} - P_{25}$) quantifica a dispersão robusta sem contaminação por *outliers* extremos.

### 3.2 Comparação entre os 7 Servidores e os 13 Clientes

O volume de testes é desbalanceado entre servidores: `server07` concentra **52,9%** das medições ($n = 3.744$ download / $3.746$ upload), enquanto `server01`–`server06` somam entre `536` e `579` testes cada. Observam-se **três clusters operacionais bem definidos**:

1. **Servidores locais / baixa latência (`server01`, `server02`, `server03`):** apresentam RTT de download extremamente baixo e concentrado (`11,29` a `11,47 ms` em média, mediana `11,00 ms`, DP entre `2,28` e `2,54 ms`, $P_{99} \le 18{,}65\text{ ms}$), RTT de upload igualmente baixo (`12,64`–`13,06 ms`), as maiores vazões médias (`637,07`–`642,23 Mbps` DL; `437,09`–`448,24 Mbps` UL) e perda moderada (`1,99%`–`2,26%`).
2. **Servidores remotos / alta latência (`server04`, `server05`, `server06`):** registram RTT médio cerca de $11\times$ superior ao bloco local (`123,08` a `129,43 ms` DL; `124,03` a `130,85 ms` UL; $P_{90} \approx 223\text{--}232\text{ ms}$ e máximos até `398,05 ms`). Pelo limite do produto banda-atraso (BDP), o *throughput* médio de download cai para `196,92`–`205,37 Mbps` ($\approx 3{,}1\times$ menor que `server01`–`03`) e a perda exibe excesso de zeros (mediana `0,00%`, mas $P_{99}$ entre `18,99%` e `20,35%`).
3. **Servidor misto dominante (`server07`):** combina alta vazão (`585,53 Mbps` DL; `449,14 Mbps` UL) e `rtt_upload_sec` estável (`7,64 ± 5,12 ms`, $P_{99} = 19{,}74\text{ ms}$) com `rtt_download_sec` fortemente multimodal (mediana `9,00 ms`, média `29,63 ms`, $P_{90} = 117{,}00\text{ ms}$, $P_{99} = 229{,}67\text{ ms}$).

#### Throughput (Mbps) por Servidor

| Servidor | Sentido | n | Média (Mbps) | Mediana | Var. | DP | P10 | P90 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `server01` | Download | 536 | 642,23 | 761,76 | 72.231,6 | 268,76 | 106,42 | 903,47 |
| `server01` | Upload | 536 | 437,09 | 421,47 | 96.764,4 | 311,07 | 45,41 | 895,54 |
| `server02` | Download | 574 | 637,07 | 762,49 | 76.996,0 | 277,48 | 105,65 | 901,89 |
| `server02` | Upload | 575 | 441,35 | 432,09 | 110.138,9 | 331,87 | 44,78 | 896,89 |
| `server03` | Download | 544 | 638,43 | 768,34 | 77.658,6 | 278,67 | 105,69 | 903,86 |
| `server03` | Upload | 544 | 448,24 | 451,79 | 106.400,2 | 326,19 | 45,21 | 899,32 |
| `server04` | Download | 578 | 196,92 | 168,51 | 31.442,3 | 177,32 | 75,40 | 596,29 |
| `server04` | Upload | 579 | 157,25 | 181,92 | 8.205,7 | 90,59 | 35,49 | 297,80 |
| `server05` | Download | 545 | 201,20 | 168,82 | 33.504,8 | 183,04 | 77,92 | 596,67 |
| `server05` | Upload | 545 | 158,27 | 181,16 | 8.750,8 | 93,55 | 37,05 | 299,99 |
| `server06` | Download | 561 | 205,37 | 169,56 | 36.368,6 | 190,71 | 73,34 | 596,84 |
| `server06` | Upload | 560 | 157,71 | 181,39 | 9.794,7 | 98,97 | 35,89 | 298,91 |
| `server07` | Download | 3.744 | 585,53 | 709,31 | 107.858,1 | 328,42 | 96,45 | 911,10 |
| `server07` | Upload | 3.746 | 449,14 | 513,25 | 92.975,2 | 304,92 | 56,61 | 837,71 |

#### RTT (ms) e Perda de Pacotes (%) por Servidor

| Servidor | Variável | Unid. | Média | Mediana | Var. | DP | P90 | P99 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `server01` | RTT DL | ms | 11,29 | 11,00 | 5,21 | 2,28 | 14,42 | 17,56 |
| `server01` | RTT UL | ms | 12,64 | 11,14 | 16,16 | 4,02 | 18,97 | 23,73 |
| `server01` | Perda | % | 2,26 | 1,02 | 7,85 | 2,80 | 6,43 | 11,24 |
| `server02` | RTT DL | ms | 11,42 | 11,00 | 6,46 | 2,54 | 15,00 | 18,65 |
| `server02` | RTT UL | ms | 13,06 | 11,25 | 18,46 | 4,30 | 20,17 | 24,68 |
| `server02` | Perda | % | 1,99 | 0,80 | 8,13 | 2,85 | 6,28 | 11,67 |
| `server03` | RTT DL | ms | 11,47 | 11,00 | 6,10 | 2,47 | 15,00 | 18,04 |
| `server03` | RTT UL | ms | 12,94 | 11,20 | 18,60 | 4,31 | 20,08 | 25,74 |
| `server03` | Perda | % | 2,13 | 0,84 | 8,56 | 2,93 | 6,46 | 11,53 |
| `server04` | RTT DL | ms | 127,81 | 118,39 | 4.438,8 | 66,62 | 223,88 | 243,33 |
| `server04` | RTT UL | ms | 129,12 | 118,86 | 4.596,2 | 67,80 | 231,35 | 243,25 |
| `server04` | Perda | % | 1,94 | 0,00 | 15,79 | 3,97 | 6,36 | 18,99 |
| `server05` | RTT DL | ms | 123,08 | 118,95 | 4.574,0 | 67,63 | 223,49 | 241,11 |
| `server05` | RTT UL | ms | 124,03 | 118,82 | 4.738,3 | 68,84 | 228,08 | 248,32 |
| `server05` | Perda | % | 2,75 | 0,00 | 26,87 | 5,18 | 10,86 | 20,35 |
| `server06` | RTT DL | ms | 129,43 | 118,84 | 5.038,3 | 70,98 | 227,66 | 242,66 |
| `server06` | RTT UL | ms | 130,85 | 119,01 | 5.239,7 | 72,39 | 232,38 | 248,00 |
| `server06` | Perda | % | 1,95 | 0,00 | 17,96 | 4,24 | 6,42 | 19,35 |
| `server07` | RTT DL | ms | 29,63 | 9,00 | 2.881,4 | 53,68 | 117,00 | 229,67 |
| `server07` | RTT UL | ms | 7,64 | 5,45 | 26,21 | 5,12 | 15,24 | 19,74 |
| `server07` | Perda | % | 1,67 | 0,09 | 9,70 | 3,11 | 5,84 | 13,48 |

O cruzamento `client × server` (`eda_client_server_summary.csv`) confirma que todos os 13 clientes medem contra todos os 7 servidores em proporções similares (`~249–343` testes em `server07` e `22–65` em cada um de `server01`–`06`, totalizando de `461` linhas no `client04` a `664` no `client10`). Assim, as diferenças entre clientes refletem características próprias de acesso e roteamento:

- **Alta vazão bimodal + baixa perda (`client01`, `02`, `03`, `04`, `06`, `07`, `09`):** atingem `707–891 Mbps` nos servidores locais/misto, mas caem para `141–176 Mbps` em `server04`–`06` (RTT `~116–138 ms`), com destaque para `client01` (`650,33 Mbps` DL / `714,05 Mbps` UL) e `client09` (perda média de apenas `0,48%`).
- **Alta perda / enlaces degradados (`client05`, `client08`):** `client05` tem a maior perda média (`6,31%`, mediana `8,28%`), enquanto `client08` sofre o maior pico de perda (`22,39%`) e uma quebra não estacionária de $\approx 6\times$ no download ao longo do mês (média de `89,7 Mbps` nos primeiros 70% vs. `569,0 Mbps` nos 30% finais).
- **Forte assimetria e rota longa extrema (`client10`, `client12`):** em `server04`–`06`, o RTT de ambos salta para `225,9–228,9 ms` (o dobro dos demais clientes). O `client10` apresenta o menor upload do dataset (`37,35 ± 9,27 Mbps`) e o maior RTT médio de download (`87,20 ± 103,42 ms`, $P_{99} = 246{,}04\text{ ms}$), enquanto `client12` possui a menor perda global (`0,064%`).
- **Baixa latência homogênea entre servidores (`client11`, `client13`):** mantêm RTT entre `10` e `15 ms` mesmo em `server04`–`06`. O `client13` é o perfil mais estável e unimodal do conjunto (DL `593,93 ± 22,02 Mbps`, UL `294,76 ± 16,58 Mbps`, RTT DL `11,75 ± 5,66 ms`), porém com perda crônica elevada (`5,34 ± 1,21%`).

#### Throughput (Mbps) por Cliente

| Cliente | Sentido | n | Média (Mbps) | Mediana | Var. | DP | P10 | P90 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `client01` | Download | 476 | 650,33 | 892,83 | 119.496,9 | 345,68 | 171,24 | 914,70 |
| `client01` | Upload | 476 | 714,05 | 878,88 | 82.982,3 | 288,07 | 184,19 | 911,21 |
| `client02` | Download | 500 | 639,31 | 824,32 | 105.923,1 | 325,46 | 170,41 | 911,27 |
| `client02` | Upload | 500 | 561,95 | 629,70 | 45.068,5 | 212,29 | 184,65 | 757,27 |
| `client03` | Download | 533 | 614,43 | 812,47 | 108.789,5 | 329,83 | 168,11 | 909,73 |
| `client03` | Upload | 534 | 521,21 | 592,77 | 44.067,5 | 209,92 | 183,35 | 732,12 |
| `client04` | Download | 458 | 584,38 | 800,90 | 118.558,6 | 344,32 | 162,05 | 908,75 |
| `client04` | Upload | 460 | 550,18 | 622,54 | 60.941,5 | 246,86 | 179,49 | 859,76 |
| `client05` | Download | 482 | 309,53 | 106,96 | 112.061,0 | 334,76 | 99,19 | 892,52 |
| `client05` | Upload | 482 | 347,75 | 108,59 | 123.472,3 | 351,39 | 96,00 | 898,65 |
| `client06` | Download | 534 | 611,26 | 830,24 | 116.049,0 | 340,66 | 170,45 | 908,12 |
| `client06` | Upload | 533 | 607,67 | 738,87 | 65.370,4 | 255,68 | 184,27 | 809,78 |
| `client07` | Download | 539 | 630,91 | 834,43 | 109.903,6 | 331,52 | 163,37 | 907,55 |
| `client07` | Upload | 540 | 491,24 | 550,83 | 37.130,5 | 192,69 | 177,63 | 694,70 |
| `client08` | Download | 625 | 233,89 | 96,40 | 85.464,4 | 292,34 | 75,89 | 858,29 |
| `client08` | Upload | 625 | 225,90 | 97,32 | 62.380,4 | 249,76 | 84,70 | 710,38 |
| `client09` | Download | 498 | 645,24 | 894,13 | 123.273,6 | 351,10 | 167,63 | 918,93 |
| `client09` | Upload | 498 | 452,65 | 190,21 | 151.097,8 | 388,71 | 28,54 | 907,33 |
| `client10` | Download | 664 | 231,79 | 221,14 | 27.568,5 | 166,04 | 32,15 | 416,49 |
| `client10` | Upload | 664 | 37,35 | 40,76 | 85,90 | 9,27 | 23,16 | 45,59 |
| `client11` | Download | 489 | 504,63 | 690,64 | 83.229,3 | 288,49 | 139,36 | 795,39 |
| `client11` | Upload | 489 | 267,39 | 382,95 | 27.269,4 | 165,13 | 64,05 | 418,34 |
| `client12` | Download | 640 | 464,77 | 636,00 | 81.154,2 | 284,88 | 81,85 | 718,45 |
| `client12` | Upload | 640 | 92,17 | 96,04 | 925,56 | 30,42 | 53,90 | 125,81 |
| `client13` | Download | 644 | 593,93 | 596,14 | 485,09 | 22,02 | 591,23 | 598,63 |
| `client13` | Upload | 644 | 294,76 | 298,96 | 275,06 | 16,58 | 281,26 | 301,40 |

#### RTT (ms) e Perda de Pacotes (%) por Cliente

| Cliente | Variável | Unid. | Média | Mediana | Var. | DP | P90 | P99 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `client01` | RTT DL | ms | 44,90 | 11,00 | 2.886,6 | 53,73 | 120,45 | 125,61 |
| `client01` | RTT UL | ms | 31,30 | 6,36 | 2.170,0 | 46,58 | 119,98 | 122,39 |
| `client01` | Perda | % | 0,52 | 0,005 | 2,79 | 1,67 | 0,77 | 8,45 |
| `client02` | RTT DL | ms | 39,06 | 10,00 | 2.747,9 | 52,42 | 118,63 | 125,14 |
| `client02` | RTT UL | ms | 29,35 | 4,24 | 2.318,8 | 48,15 | 117,38 | 125,35 |
| `client02` | Perda | % | 0,78 | 0,07 | 3,53 | 1,88 | 1,81 | 10,94 |
| `client03` | RTT DL | ms | 44,53 | 10,00 | 3.163,2 | 56,24 | 119,97 | 219,49 |
| `client03` | RTT UL | ms | 32,99 | 4,36 | 2.553,6 | 50,53 | 118,95 | 187,62 |
| `client03` | Perda | % | 0,68 | 0,07 | 2,07 | 1,44 | 1,63 | 7,18 |
| `client04` | RTT DL | ms | 51,19 | 12,00 | 3.053,8 | 55,26 | 122,00 | 126,63 |
| `client04` | RTT UL | ms | 37,44 | 8,35 | 2.565,7 | 50,65 | 121,32 | 126,38 |
| `client04` | Perda | % | 0,52 | 0,05 | 1,73 | 1,31 | 1,14 | 6,34 |
| `client05` | RTT DL | ms | 45,17 | 10,00 | 3.010,2 | 54,86 | 119,00 | 219,12 |
| `client05` | RTT UL | ms | 29,71 | 4,11 | 2.236,0 | 47,29 | 118,59 | 121,00 |
| `client05` | Perda | % | 6,31 | 8,28 | 28,05 | 5,30 | 12,64 | 15,01 |
| `client06` | RTT DL | ms | 46,76 | 9,94 | 3.196,4 | 56,54 | 119,00 | 219,14 |
| `client06` | RTT UL | ms | 33,72 | 3,86 | 2.668,6 | 51,66 | 118,53 | 218,56 |
| `client06` | Perda | % | 0,83 | 0,72 | 1,03 | 1,02 | 1,83 | 4,65 |
| `client07` | RTT DL | ms | 46,38 | 13,00 | 3.322,1 | 57,64 | 122,67 | 223,01 |
| `client07` | RTT UL | ms | 34,64 | 8,96 | 2.665,6 | 51,63 | 122,36 | 223,12 |
| `client07` | Perda | % | 0,53 | 0,09 | 2,43 | 1,56 | 1,00 | 7,44 |
| `client08` | RTT DL | ms | 54,42 | 10,00 | 4.538,5 | 67,37 | 120,00 | 221,00 |
| `client08` | RTT UL | ms | 40,78 | 5,88 | 3.861,0 | 62,14 | 120,00 | 220,91 |
| `client08` | Perda | % | 5,06 | 3,33 | 36,96 | 6,08 | 18,47 | 20,86 |
| `client09` | RTT DL | ms | 44,97 | 10,00 | 3.011,6 | 54,88 | 119,57 | 218,59 |
| `client09` | RTT UL | ms | 33,94 | 4,34 | 2.561,0 | 50,61 | 119,11 | 123,82 |
| `client09` | Perda | % | 0,48 | 0,07 | 1,92 | 1,38 | 0,72 | 7,60 |
| `client10` | RTT DL | ms | 87,20 | 15,27 | 10.696,3 | 103,42 | 230,65 | 246,04 |
| `client10` | RTT UL | ms | 67,73 | 16,56 | 8.788,0 | 93,74 | 233,53 | 247,18 |
| `client10` | Perda | % | 1,48 | 0,007 | 8,28 | 2,88 | 6,29 | 10,89 |
| `client11` | RTT DL | ms | 12,88 | 12,96 | 38,98 | 6,24 | 16,00 | 21,11 |
| `client11` | RTT UL | ms | 15,22 | 15,49 | 83,48 | 9,14 | 17,77 | 34,51 |
| `client11` | Perda | % | 1,20 | 0,54 | 3,79 | 1,95 | 3,26 | 9,08 |
| `client12` | RTT DL | ms | 86,49 | 14,58 | 10.781,5 | 103,83 | 229,86 | 243,09 |
| `client12` | RTT UL | ms | 73,46 | 17,33 | 9.466,9 | 97,30 | 233,84 | 248,91 |
| `client12` | Perda | % | 0,06 | 0,006 | 0,19 | 0,43 | 0,12 | 0,28 |
| `client13` | RTT DL | ms | 11,75 | 11,93 | 31,99 | 5,66 | 15,00 | 20,23 |
| `client13` | RTT UL | ms | 12,99 | 14,28 | 24,95 | 4,99 | 15,34 | 23,67 |
| `client13` | Perda | % | 5,34 | 5,55 | 1,47 | 1,21 | 6,70 | 7,43 |

### 3.3 Seleção de Entidades (`client13` e `client10`) e Análise Gráfica

Selecionou-se o par **`client13`** ($n=644$) e **`client10`** ($n=664$) para as análises gráficas, MLE, Inferência Bayesiana e LRT. A escolha fundamenta-se em quatro razões: (i) são duas das maiores séries com **zero sentinelas negativas** cobrindo o mês completo; (ii) oferecem máximo contraste estatístico entre um perfil **unimodal e compacto** (`client13`) e um perfil **multimodal de cauda pesada e fortemente assimétrico** (`client10`); (iii) apresentam regimes contrastantes no particionamento temporal 70/30 (`client13` é praticamente estacionário com $\Delta_{\text{média}} \le 5{,}1\%$, enquanto `client10` combina upload/RTT estáveis com *drift* moderado em download e perda, enriquecendo a avaliação preditiva sem a ruptura abrupta de `client08`); e (iv) garantem continuidade direta entre a Parte 1 e os LRTs da Parte 2.

| Cliente | Variável | Unid. | $n$ | Média | Mediana | Var. | DP | $P_{10}$ | $P_{90}$ | $P_{99}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `client13` | Throughput DL | Mbps | 644 | 593,93 | 596,14 | 485,09 | 22,02 | 591,23 | 598,63 | 600,70 |
| `client13` | Throughput UL | Mbps | 644 | 294,76 | 298,96 | 275,06 | 16,58 | 281,26 | 301,40 | 302,63 |
| `client13` | RTT DL | ms | 644 | 11,75 | 11,93 | 31,99 | 5,66 | 8,00 | 15,00 | 20,23 |
| `client13` | RTT UL | ms | 644 | 12,99 | 14,28 | 24,95 | 4,99 | 8,63 | 15,34 | 23,67 |
| `client13` | Perda | % | 644 | 5,34 | 5,55 | 1,47 | 1,21 | 3,77 | 6,70 | 7,43 |
| `client10` | Throughput DL | Mbps | 664 | 231,79 | 221,14 | 27.568,5 | 166,04 | 32,15 | 416,49 | 423,38 |
| `client10` | Throughput UL | Mbps | 664 | 37,35 | 40,76 | 85,90 | 9,27 | 23,16 | 45,59 | 46,33 |
| `client10` | RTT DL | ms | 664 | 87,20 | 15,27 | 10.696,3 | 103,42 | 6,98 | 230,65 | 246,04 |
| `client10` | RTT UL | ms | 664 | 67,73 | 16,56 | 8.788,0 | 93,74 | 10,10 | 233,53 | 247,18 |
| `client10` | Perda | % | 664 | 1,48 | 0,007 | 8,28 | 2,88 | 0,00 | 6,29 | 10,89 |

#### Estabilidade Temporal no Split Cronológico 70/30

| Cliente | Variável | Unid. | $n_{\text{tr}} / n_{\text{te}}$ | Média Tr. / Te. ($\Delta\%$) | Mediana Tr. / Te. ($\Delta\%$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `client13` | Throughput DL | Mbps | 450 / 194 | 594,11 / 593,53 (-0,1%) | 595,97 / 596,64 (+0,1%) |
| `client13` | Throughput UL | Mbps | 450 / 194 | 294,80 / 294,68 (0,0%) | 298,91 / 299,13 (+0,1%) |
| `client13` | RTT DL | ms | 450 / 194 | 11,71 / 11,83 (+1,1%) | 11,92 / 11,98 (+0,5%) |
| `client13` | RTT UL | ms | 450 / 194 | 12,79 / 13,44 (+5,1%) | 14,44 / 12,64 (-12,4%) |
| `client13` | Perda | % | 450 / 194 | 5,32 / 5,37 (+1,0%) | 5,49 / 5,63 (+2,5%) |
| `client10` | Throughput DL | Mbps | 464 / 200 | 246,85 / 196,84 (-20,3%) | 326,71 / 85,03 (-74,0%) |
| `client10` | Throughput UL | Mbps | 464 / 200 | 37,37 / 37,30 (-0,2%) | 40,91 / 39,71 (-2,9%) |
| `client10` | RTT DL | ms | 464 / 200 | 87,52 / 86,46 (-1,2%) | 15,16 / 15,70 (+3,6%) |
| `client10` | RTT UL | ms | 464 / 200 | 68,48 / 65,99 (-3,6%) | 16,30 / 16,90 (+3,6%) |
| `client10` | Perda | % | 464 / 200 | 1,32 / 1,84 (+39,4%) | 0,007 / 0,010 (+34,6%) |

As figuras exploratórias confirmam os padrões descritivos:

- **Panorama geral e boxplots:** confirmam os três clusters de servidores e a distância estrutural entre `client13` (IIQ estreito em vazão e RTT, porém perda persistentemente em torno de `5,3%`) e `client10` (IIQ amplo em download e RTT de download, upload limitado abaixo de `46,52 Mbps` e dezenas de *outliers* superiores de perda até `19,29%`).
- **Histogramas de *throughput*:** em `client13`, a vazão concentra-se junto ao teto físico do enlace (`600 Mbps` DL / `300 Mbps` UL) com raros *outliers* à esquerda (`132,99` e `56,83 Mbps`, detalhados no *inset* *Zoom P01–P99*); em `client10`, o download é bimodal (`~80 Mbps` vs. `~420 Mbps`) e o upload tem assimetria negativa (`37,35 < 40,76 Mbps`).
- **Histogramas de RTT e cauda $P_{99}$:** `client13` forma um núcleo unimodal entre `7` e `20 ms` com escassos picos até `117 ms`; `client10` divide-se entre rotas locais/mistas (`~10–25 ms`) e rotas remotas `server04–06` (`~215–255 ms`), levando $P_{99}$ a `246,04 ms` (DL) e `247,18 ms` (UL).
- **Histogramas de perda:** `client13` concentra-se entre `3%` e `7%` (apenas `0,2%` de zeros), enquanto `client10` exibe forte inflação de zeros (`33,0%` de zeros exatos, mediana `0,007%`) intercalada com surtos até `19,29%`.
- **Dispersão *Throughput* vs. RTT de Download:** ambos exibem correlação monotônica negativa segundo Spearman ($\rho_s = -0{,}528$, $p = 1{,}88 \times 10^{-47}$ para `client13`; $\rho_s = -0{,}595$, $p = 8{,}15 \times 10^{-65}$ para `client10`). Em `client10`, todo teste com $\text{RTT} > 200\text{ ms}$ (bloco `Remotos` e fração roteada do `server07`) cai abaixo de `~90 Mbps`.

![Panorama comparativo dos 13 clientes e 7 servidores](../figures/eda_box_overview_clientes_servidores.png)

![Histogramas de throughput](../figures/eda_hist_throughput_client13_vs_client10.png)

![Histogramas de RTT](../figures/eda_hist_rtt_client13_vs_client10.png)

![Histogramas de perda de pacotes](../figures/eda_hist_packet_loss_client13_vs_client10.png)

![Boxplots comparativos das cinco métricas](../figures/eda_box_metrics_client13_vs_client10.png)

![Dispersão throughput vs RTT de download](../figures/eda_scatter_throughput_vs_rtt_client13_vs_client10.png)

### 3.4 Definição dos Modelos Paramétricos Candidatos

1. **`download_throughput_bps` e `upload_throughput_bps` $\sim \mathrm{Gamma}(k, \beta)$ ($y > 0$, *shape* $k > 0$, *rate* $\beta > 0$):** captura suporte estritamente positivo e assimetria de taxas de transmissão, sendo compatível com o modelo Gama–Gama conjugado e o LRT de taxa. Limitação esperada: por ser unimodal, não representa a bimodalidade do download de `client10` nem o platô abrupto do teto de banda de `client13`.
2. **`rtt_download_sec` e `rtt_upload_sec` $\sim \mathcal{N}(\mu, \sigma^2)$:** recomendada para latência pelo Teorema do Limite Central e base dos modelos Normal–Normal e LRT de médias. Ajusta adequadamente o núcleo compacto de `client13` (`11,75 ± 5,66 ms`), mas terá desvios severos em `client10` devido à bimodalidade (`15 ms` vs. `227 ms`) e à atribuição de massa não nula a valores negativos quando $\sigma > \mu$.
3. **`packet_loss_percent` → $X_t \sim \mathrm{Binomial}(n_t, p)$ ($p \in [0, 1]$, $n_t = 1.000$):** após divisão por `100`, a perda torna-se uma proporção compatível com a família Beta–Binomial mediante contagem discretizada $x_t = \operatorname{round}(p_t \cdot n_t)$ com $n_t = 1.000$ fixo. Limitação esperada: supõe probabilidade constante $p$ (i.i.d.) e subestimará a variância diante de sobredispersão e excesso de zeros em `client10`.

---

## 4. Modelagem e Inferência

### 4.1 Estimação por Máxima Verossimilhança (MLE) e Diagnósticos

Ajustaram-se os cinco modelos candidatos sobre **100% das observações válidas** de `client13` ($n=644$) e `client10` ($n=664$) (`D09`), com as parametrizações:
- **Gamma (*shape–rate*):** $f(y \mid k, \beta) = \frac{\beta^k}{\Gamma(k)} y^{k-1} e^{-\beta y}$ ($y > 0$), ajustada via `scipy.stats.gamma.fit(y, floc=0)` com $\hat{\beta}_{\text{MLE}} = 1 / \widehat{\text{scale}}$.
- **Normal:** estimadores fechados $\hat{\mu}_{\text{MLE}} = \bar{r}$ e $\hat{\sigma}^2_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^n (r_i - \bar{r})^2$ (`ddof=0`).
- **Binomial ($n_t = 1.000$):** $x_t = \operatorname{round}((\text{loss\%}/100)\cdot 1.000)$ e $\hat{p}_{\text{MLE}} = x_{\text{tot}} / n_{\text{tot}}$ (`client13`: $x_{\text{tot}} = 34.367$ em $n_{\text{tot}} = 644.000$; `client10`: $x_{\text{tot}} = 9.815$ em $n_{\text{tot}} = 664.000$).

| Cliente | Variável | Modelo | Unid. | $n$ | $\hat{\theta}_1$ | $\hat{\theta}_2$ | Média Aj./Obs. | Var. Aj./Obs. | $\ell(\hat{\theta})$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `client13` | Throughput DL | $\text{Gamma}(k, \beta)$ | Mbps | 644 | $k = 348{,}78$ | $\beta = 0{,}5872$ | 593,93 / 593,93 | 1.011,40 / 485,09 | -3.141,13 |
| `client13` | Throughput UL | $\text{Gamma}(k, \beta)$ | Mbps | 644 | $k = 173{,}13$ | $\beta = 0{,}5874$ | 294,76 / 294,76 | 501,84 / 275,06 | -2.914,84 |
| `client13` | RTT DL | $\mathcal{N}(\mu, \sigma^2)$ | ms | 644 | $\mu = 11{,}75$ | $\sigma^2 = 31{,}94$ | 11,75 / 11,75 | 31,94 / 31,99 | -2.029,18 |
| `client13` | RTT UL | $\mathcal{N}(\mu, \sigma^2)$ | ms | 644 | $\mu = 12{,}99$ | $\sigma^2 = 24{,}91$ | 12,99 / 12,99 | 24,91 / 24,95 | -1.949,11 |
| `client13` | Perda | $\text{Bin}(n_t, p)$ | cont. | 644 | $p = 0{,}053365$ | $n_t = 1.000$ | 53,36 / 53,36 | 50,52 / 146,82 | -2.878,24 |
| `client10` | Throughput DL | $\text{Gamma}(k, \beta)$ | Mbps | 664 | $k = 1{,}30$ | $\beta = 0{,}0056$ | 231,79 / 231,79 | 41.291,59 / 27.568,48 | -4.266,82 |
| `client10` | Throughput UL | $\text{Gamma}(k, \beta)$ | Mbps | 664 | $k = 9{,}94$ | $\beta = 0{,}2660$ | 37,35 / 37,35 | 140,39 / 85,90 | -2.560,88 |
| `client10` | RTT DL | $\mathcal{N}(\mu, \sigma^2)$ | ms | 664 | $\mu = 87{,}20$ | $\sigma^2 = 10.680{,}20$ | 87,20 / 87,20 | 10.680,20 / 10.696,31 | -4.021,86 |
| `client10` | RTT UL | $\mathcal{N}(\mu, \sigma^2)$ | ms | 664 | $\mu = 67{,}73$ | $\sigma^2 = 8.774{,}74$ | 67,73 / 67,73 | 8.774,74 / 8.787,97 | -3.956,61 |
| `client10` | Perda | $\text{Bin}(n_t, p)$ | cont. | 664 | $p = 0{,}014782$ | $n_t = 1.000$ | 14,78 / 14,78 | 14,56 / 828,99 | -14.694,82 |

Diagnóstico visual (PDF/PMF + QQ-plots):
- **Throughput DL/UL (`Gamma`):** em `client13`, poucos *outliers* baixos (`132,99` e `56,83 Mbps`) reduzem $\hat{k}$ via termo $\log y_i$ e dobram a variância ajustada (`1.011,40` vs. `485,09 Mbps²`), enquanto o platô nos QQ-plots reflete o teto de `600 / 300 Mbps`. Em `client10`, a bimodalidade do download gera $\hat{k} = 1{,}30$ e curva em "S" no QQ-plot.
- **RTT DL/UL (`Normal`):** em `client13`, o núcleo unimodal é bem ajustado ($P(R<0) = 1{,}88\%$ DL e $0{,}46\%$ UL), mas o *Zoom P01–P99* revela **quantização em milissegundos inteiros** (`87,1%` das medições globais). Em `client10`, a mistura `15 ms` vs. `227 ms` infla $\hat{\sigma}_{\text{MLE}}$ para `103,35 ms` (DL) e `93,67 ms` (UL), atribuindo **19,94%** (DL) e **23,48%** (UL) de massa a RTTs negativos impossíveis.
- **Perda (`Binomial`):** sobredispersão explícita de **2,91×** em `client13` (`146,82` vs. `50,52`) e **56,92×** em `client10` (`828,99` vs. `14,56`), combinando inflação de zeros (`33,0%` zeros brutos; `61,4%` com $x_t = 0$, contra $P_{\text{Bin}}(X=0) \approx 3{,}41 \times 10^{-7}$) e surtos até `x_t = 193`.

![Diagnóstico MLE Throughput DL](../figures/mle_diag_download_throughput_client13_vs_client10.png)

![Diagnóstico MLE Throughput UL](../figures/mle_diag_upload_throughput_client13_vs_client10.png)

![Diagnóstico MLE RTT DL](../figures/mle_diag_rtt_download_client13_vs_client10.png)

![Diagnóstico MLE RTT UL](../figures/mle_diag_rtt_upload_client13_vs_client10.png)

![Diagnóstico MLE Perda de Pacotes](../figures/mle_diag_packet_loss_client13_vs_client10.png)

### 4.2 Inferência Bayesiana Conjugada e Preditiva Posterior (Split 70/30)

Sem *data leakage* (`D04`, `D09`), os parâmetros fixos da *likelihood* ($\hat{\sigma}^2_{\text{MLE,treino}}$ e $\hat{k}_{\text{MLE,treino}}$) foram estimados **exclusivamente nos 70% iniciais (treino)** (`client13`: $n_{\text{treino}}=450$, $n_{\text{teste}}=194$; `client10`: $n_{\text{treino}}=464$, $n_{\text{teste}}=200$).

- **Priors principais (`weak`, `D05`):** RTT $\mu \sim \mathcal{N}(50{,}0;\; 100^2\text{ ms}^2)$; Perda $p \sim \mathrm{Beta}(1, 1)$ ($n_t = n_\star = 1.000$); Throughput $\beta \sim \mathrm{Gamma}(1, 1\text{ Mbps})$.
- **Priors de sensibilidade (`informative`):** RTT $\mu \sim \mathcal{N}(20{,}0;\; 5^2\text{ ms}^2)$; Perda $p \sim \mathrm{Beta}(500,\; 99.500)$; Throughput $\beta \sim \mathrm{Gamma}(200,\; 20.000\text{ Mbps})$.

#### Equações Conjugadas e Preditivas (Eqs. 1–25)

1. **Normal–Normal (RTT):**
   $$\mu \mid \mathbf{r} \sim \mathcal{N}(\mu_n, \tau_n^2), \qquad \tau_n^2 = \left(\frac{1}{\tau_0^2} + \frac{n}{\sigma^2}\right)^{-1}, \qquad \mu_n = \tau_n^2\left(\frac{\mu_0}{\tau_0^2} + \frac{n\bar{r}}{\sigma^2}\right)$$
   $$R_{\text{novo}} \mid \mathbf{r} \sim \mathcal{N}(\mu_n, \sigma^2 + \tau_n^2), \qquad \mathbb{E}[R_{\text{novo}} \mid \mathbf{r}] = \mu_n, \qquad \operatorname{Var}(R_{\text{novo}} \mid \mathbf{r}) = \sigma^2 + \tau_n^2.$$
2. **Beta–Binomial (Perda):** $p \mid D \sim \mathrm{Beta}(a_n, b_n)$ com $a_n = a_0 + x_{\text{tot}}$ e $b_n = b_0 + (n_{\text{tot}} - x_{\text{tot}})$:
   $$P(X_{\text{novo}} = m \mid D) = \binom{n_\star}{m}\frac{\mathrm{B}(a_n + m,\; b_n + n_\star - m)}{\mathrm{B}(a_n, b_n)}, \quad m = 0, \dots, n_\star$$
   $$\mathbb{E}[X_{\text{novo}} \mid D] = n_\star \frac{a_n}{a_n + b_n}, \qquad \operatorname{Var}[X_{\text{novo}} \mid D] = n_\star \frac{a_n b_n (a_n + b_n + n_\star)}{(a_n + b_n)^2(a_n + b_n + 1)}, \qquad \mathbb{E}[X_{\text{novo}}/n_\star \mid D] = \frac{a_n}{a_n + b_n}.$$
3. **Gama–Gama (Throughput):** $\beta \mid \mathbf{y} \sim \mathrm{Gamma}(a_n, b_n)$ com $a_n = a_0 + nk$, $b_n = b_0 + \sum_{i=1}^n y_i$, $\mathbb{E}[\beta \mid \mathbf{y}] = a_n/b_n$ e preditiva **Beta-prime escalada** ($\mathrm{BetaPrime}(k, a_n)$ com escala $b_n$):
   $$p(y_{\text{novo}} \mid \mathbf{y}) = \frac{\Gamma(k + a_n)}{\Gamma(k)\Gamma(a_n)}\frac{1}{b_n}\left(\frac{y_{\text{novo}}}{b_n}\right)^{k-1}\left(1 + \frac{y_{\text{novo}}}{b_n}\right)^{-(k + a_n)}, \qquad y_{\text{novo}} > 0$$
   $$\mathbb{E}[Y_{\text{novo}} \mid \mathbf{y}] = \frac{k\,b_n}{a_n - 1} \;\; (a_n > 1), \qquad \operatorname{Var}[Y_{\text{novo}} \mid \mathbf{y}] = \frac{k(k + a_n - 1)b_n^2}{(a_n - 1)^2(a_n - 2)} \;\; (a_n > 2).$$

#### Resultados da *Posterior* (`weak`) e Preditiva vs. Teste (30% finais)

| Cliente | Variável | Modelo | Parâmetros Fixos e da *Posterior* | $\mathbb{E}[\theta\mid D]$ / MLE | Preditiva ($\pm$ DP) | Teste 30% ($\pm$ DP) | Var. Pred. / Teste |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `client13` | Throughput DL | Gama–Gama | $k=306{,}72$; $a_n=138.026{,}7$; $b_n=267.349{,}7$ | 0,5163 / 0,5163 | 594,11 $\pm$ 33,96 | 593,53 $\pm$ 21,61 | 1.153,33 / 466,78 |
| `client13` | Throughput UL | Gama–Gama | $k=260{,}03$; $a_n=117.013{,}1$; $b_n=132.660{,}9$ | 0,8820 / 0,8820 | 294,80 $\pm$ 18,30 | 294,68 $\pm$ 20,39 | 334,97 / 415,61 |
| `client13` | RTT DL | Normal–Normal | $\sigma^2=32{,}47$; $\mu_n=11{,}71$; $\tau_n^2=0{,}072$ | 11,71 / 11,71 | 11,71 $\pm$ 5,70 | 11,83 $\pm$ 5,56 | 32,54 / 30,86 |
| `client13` | RTT UL | Normal–Normal | $\sigma^2=8{,}72$; $\mu_n=12{,}79$; $\tau_n^2=0{,}019$ | 12,79 / 12,79 | 12,79 $\pm$ 2,96 | 13,44 $\pm$ 7,90 | 8,74 / 62,48 |
| `client13` | Perda | Beta–Binomial | $n_t=1.000$; $a_n=23.938$; $b_n=426.064$ | 0,05320 / 0,05319 | 53,20 $\pm$ 7,10 | 53,76 $\pm$ 12,43 | 50,48 / 154,44 |
| `client10` | Throughput DL | Gama–Gama | $k=1{,}42$; $a_n=659{,}6$; $b_n=114.541{,}6$ | 0,00576 / 0,00575 | 246,86 $\pm$ 207,58 | 196,84 $\pm$ 164,85 | 43.089,85 / 27.177,02 |
| `client10` | Throughput UL | Gama–Gama | $k=9{,}28$; $a_n=4.304{,}6$; $b_n=17.339{,}4$ | 0,2483 / 0,2482 | 37,37 $\pm$ 12,29 | 37,30 $\pm$ 8,96 | 150,92 / 80,30 |
| `client10` | RTT DL | Normal–Normal | $\sigma^2=10.852{,}43$; $\mu_n=87{,}43$; $\tau_n^2=23{,}334$ | 87,43 / 87,52 | 87,43 $\pm$ 104,29 | 86,46 $\pm$ 101,64 | 10.875,76 / 10.331,52 |
| `client10` | RTT UL | Normal–Normal | $\sigma^2=8.953{,}05$; $\mu_n=68{,}44$; $\tau_n^2=19{,}258$ | 68,44 / 68,48 | 68,44 $\pm$ 94,72 | 65,99 $\pm$ 91,64 | 8.972,31 / 8.398,71 |
| `client10` | Perda | Beta–Binomial | $n_t=1.000$; $a_n=6.131$; $b_n=457.871$ | 0,01321 / 0,01321 | 13,21 $\pm$ 3,61 | 18,43 $\pm$ 32,02 | 13,07 / 1.025,38 |

*(Em escala de fração $X_{\text{novo}}/n_\star$: `client13` tem variância preditiva `5,05e-05` vs. teste `1,54e-04`; `client10` tem `1,31e-05` vs. `1,03e-03`.)*

#### Sensibilidade da *Prior* (`weak` vs. `informative`)

| Cliente | Variável | Parâm. | MLE Treino | *Prior* Fraca ($\Delta\%$) | *Prior* Info. ($\Delta\%$) | Pred. Fraca | Pred. Info. | Média Teste |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `client13` | Throughput DL | $\beta$ | 0,5163 | 0,5163 (+0,000%) | 0,4810 (-6,83%) | 594,11 | 637,63 | 593,53 |
| `client13` | Throughput UL | $\beta$ | 0,8820 | 0,8820 (+0,000%) | 0,7678 (-12,95%) | 294,80 | 338,67 | 294,68 |
| `client13` | RTT DL | $\mu$ | 11,71 | 11,71 (+0,002%) | 11,73 (+0,20%) | 11,71 | 11,73 | 11,83 |
| `client13` | RTT UL | $\mu$ | 12,79 | 12,79 (+0,001%) | 12,80 (+0,04%) | 12,79 | 12,80 | 13,44 |
| `client13` | Perda | $p$ | 0,05319 | 0,05320 (+0,004%) | 0,04443 (-16,47%) | 53,20 | 44,43 | 53,76 |
| `client10` | Throughput DL | $\beta$ | 0,00575 | 0,00576 (+0,151%) | 0,00638 (+10,99%) | 246,86 | 222,68 | 196,84 |
| `client10` | Throughput UL | $\beta$ | 0,2482 | 0,2483 (+0,017%) | 0,1206 (-51,41%) | 37,37 | 76,91 | 37,30 |
| `client10` | RTT DL | $\mu$ | 87,52 | 87,43 (-0,100%) | 54,88 (-37,29%) | 87,43 | 54,88 | 86,46 |
| `client10` | RTT UL | $\mu$ | 68,48 | 68,44 (-0,052%) | 47,36 (-30,84%) | 68,44 | 47,36 | 65,99 |
| `client10` | Perda | $p$ | 0,01321 | 0,01321 (+0,016%) | 0,01176 (-11,02%) | 13,21 | 11,76 | 18,43 |

![Posteriors RTT e Perda](../figures/bayes_posterior_rtt_loss_client13_vs_client10.png)

![Posteriors Throughput](../figures/bayes_posterior_throughput_client13_vs_client10.png)

![Posterior Predictive Throughput](../figures/bayes_pred_throughput_client13_vs_client10.png)

![Posterior Predictive RTT](../figures/bayes_pred_rtt_client13_vs_client10.png)

![Posterior Predictive Perda de Pacotes](../figures/bayes_pred_packet_loss_client13_vs_client10.png)

---

## 5. Discussão e Conclusão (Parte 1)

### 5.1 Interpretação dos Resultados de Rede

- **`client13`** representa um enlace altamente estável e bem provisionado (`593,93 Mbps` DL, `294,76 Mbps` UL) que mantém baixa latência homogênea mesmo nos servidores `server04–06` (`11,75 ms` DL, `12,99 ms` UL), mas sofre perda crônica elevada (`5,34%`), possivelmente associada a *policing*/AQM no enlace.
- **`client10`** sofre simultaneamente limitação severa de subida (`37,35 Mbps`) e forte heterogeneidade de rota: contra servidores locais mantém `~15 ms` e `~420 Mbps`, enquanto contra `server04–06` (e parte do `server07`) o RTT salta para `215–255 ms`, comprimindo a vazão para `< 90 Mbps` pelo efeito BDP ($\rho_s = -0{,}595$).

### 5.2 Comparação MLE vs. Bayes e Efeito da *Prior*

1. **Dominância da *likelihood* sob *prior* fraca:** com $n = 450\text{--}464$ (e $n_{\text{tot}} \ge 450.000$ no Beta–Binomial), todas as médias da *posterior* no regime `weak` diferem de $\hat{\theta}_{\text{MLE,treino}}$ em menos de **0,16%** (`0,0024%` em `client13` RTT DL; `-0,10%` em `client10` RTT DL).
2. **Deslocamento seletivo sob *prior* informativa:** uma *prior* forte só desloca a *posterior* onde a precisão efetiva dos dados é comparável à da *prior*:
   - Em `client10` RTT, a variância bimodal ($\sigma^2 = 10.852{,}4$ e $8.953{,}1\text{ ms}^2$) torna $n/\sigma^2 \approx 0{,}043\text{--}0{,}052$ comparável a $1/\tau_0^2 = 0{,}04$, puxando $\mu_n$ em **-37,29%** (DL) e **-30,84%** (UL) rumo a `20 ms`; já em `client13` RTT o desvio fica abaixo de `0,21%`.
   - Em perda de pacotes, $a_0 + b_0 = 100.000$ (~22% da amostra) reduz $\mathbb{E}[p \mid D]$ em **-16,47%** (`client13`) e **-11,02%** (`client10`).
   - Em Gama–Gama, $b_0 = 20.000\text{ Mbps}$ reduz $\mathbb{E}[\beta \mid \mathbf{y}]$ em **-51,41%** no upload de `client10` ($\sum y_i = 17.338\text{ Mbps}$), dobrando a previsão média de `37,37` para `76,91 Mbps`.

### 5.3 Previsão Bayesiana vs. Dados de Teste e Limitações

- **Cenário estacionário (`client13`):** médias preditivas reproduzem com precisão o conjunto de teste (`594,11` vs. `593,53 Mbps` DL; `294,80` vs. `294,68 Mbps` UL; `11,71` vs. `11,83 ms` RTT DL; `53,20` vs. `53,76` perdas).
- **Cenário não estacionário / multimodal (`client10`):** o *drift* em download faz a preditiva superestimar o teste em `+25,4%` (`246,86` vs. `196,84 Mbps`); em perda, o *drift* somado à inflação de zeros resulta em DP observado **8,9×** maior (`32,02` vs. `3,61` pacotes).
- **Limitações dos modelos:** (1) suposição i.i.d. e estacionariedade violadas pelo *drift* de `client10` e pela dependência entre variáveis; (2) unimodalidade de Gamma e Normal diante de misturas de rota e saturação de banda; (3) massa negativa da Normal ($\approx 20\%\text{--}23\%$ em `client10`); (4) $\sigma^2$ e $k$ tratados como conhecidos; e (5) um único $p$ global com $n_t = 1.000$ incapaz de capturar sobredispersão entre testes.

---

## 6. Uso de Ferramentas de IA e Link para o Código (Parte 1)

Assistentes de IA auxiliaram na estruturação modular do repositório, auditoria inicial do CSV bruto (detecção das 7 sentinelas negativas `< 0`, escala `[0, 100]` e desordenação temporal), implementação das funções tipadas em `src/` (`data.py`, `eda.py`, `mle.py`, `bayes.py`, `plots.py`, `report_tables.py`, `pipeline.py`) e construção da suíte `pytest` com dados sintéticos (`SEED = 42`). Todas as fórmulas, saídas numéricas, testes estatísticos e as 16 figuras da Parte 1 foram conferidos diretamente contra `guide/projeto_completo.pdf` e inspecionados visualmente por humanos, mantendo rastreabilidade contínua em [`docs/ai-usage-log.md`](../../docs/ai-usage-log.md).

- **Link para o código:** https://github.com/juniorcomp/probest_projeto

---

# Parte 2 — Teste de Hipótese (Razão de Verossimilhança — LRT)

## 1. Teste de Hipótese (Razão de Verossimilhança — LRT)

### 1.1 Seleção das Entidades e Origem dos Parâmetros Fixos (`D02`, `D10`)

Mantendo continuidade direta com a Parte 1, comparam-se **`client13`** (grupo $A$, $n_A = 644$) e **`client10`** (grupo $B$, $n_B = 664$, total $n = 1.308$). Na EDA, `client13` apresenta alta vazão concentrada (`593,93 Mbps` DL; `294,76 Mbps` UL) e baixa latência homogênea (`11,75 ms` DL; `12,99 ms` UL), contrastando fortemente com `client10` (`231,79 Mbps` DL; `37,35 Mbps` UL; `87,20 ms` DL; `67,73 ms` UL).

Conforme **`D10`**, utilizam-se os sentidos de **download** como testes principais e **upload** como análise complementar, a $\alpha = 0{,}05$ ($\chi^2_{1, 0{,}95} = 3{,}8415$), estimando os parâmetros comuns ($k$ na Gamma e $\sigma^2$ com `ddof=0` na Normal) por MLE sobre a **amostra combinada $A \cup B$** (`pooled_mle`) sob $H_0$.

### 1.2 LRT Gama–Gama para *Throughput* (Seção 6.1)

Modelo: $Y_{gi} \mid \beta_g \sim \mathrm{Gamma}(k, \beta_g)$ com $k > 0$ conhecido e densidade $f(y \mid \beta_g) = \frac{\beta_g^k}{\Gamma(k)} y^{k-1} e^{-\beta_g y}$ ($y > 0$), testando $H_0: \beta_A = \beta_B = \beta$ vs. $H_1: \beta_A \neq \beta_B$.

1. **Verossimilhança sob $H_0$:** com $n\bar{Y} = n_A\bar{Y}_A + n_B\bar{Y}_B$, $\ell_0(\beta) = nk\log\beta - n\log\Gamma(k) + (k-1)\sum_{g,i}\log y_{gi} - \beta n\bar{Y}$. Igualando $\partial\ell_0/\partial\beta = nk/\beta - n\bar{Y} = 0$ obtém-se $\hat{\beta} = k/\bar{Y}$:
   $$L_0(\hat{\beta}) = \left(\frac{k}{\bar{Y}}\right)^{nk}\frac{1}{\Gamma(k)^n}\left(\prod_{g,i} y_{gi}^{k-1}\right)e^{-nk}.$$
2. **Verossimilhança sob $H_1$:** maximizando separadamente por grupo, $\hat{\beta}_A = k/\bar{Y}_A$ e $\hat{\beta}_B = k/\bar{Y}_B$:
   $$L_1(\hat{\beta}_A, \hat{\beta}_B) = \left(\frac{k}{\bar{Y}_A}\right)^{n_A k}\left(\frac{k}{\bar{Y}_B}\right)^{n_B k}\frac{1}{\Gamma(k)^n}\left(\prod_{g,i} y_{gi}^{k-1}\right)e^{-(n_A + n_B)k}.$$
3. **Prova de $-2\log\Lambda$:** cancelando $\Gamma(k)^n$, $\prod y_{gi}^{k-1}$, $k^{nk}$ e $e^{-nk}$ em $\Lambda = L_0(\hat{\beta})/L_1(\hat{\beta}_A, \hat{\beta}_B)$:
   $$\Lambda = \left(\frac{\bar{Y}_A}{\bar{Y}}\right)^{n_A k}\left(\frac{\bar{Y}_B}{\bar{Y}}\right)^{n_B k} \implies -2\log\Lambda = 2k\left[n_A\log\left(\frac{\bar{Y}}{\bar{Y}_A}\right) + n_B\log\left(\frac{\bar{Y}}{\bar{Y}_B}\right)\right]. \quad \blacksquare$$

### 1.3 LRT Normal–Normal para RTT (Seção 6.2)

Modelo: $Y_{gi} \mid \mu_g \sim \mathcal{N}(\mu_g, \sigma^2)$ com $\sigma^2 > 0$ conhecida, testando $H_0: \mu_A = \mu_B = \mu$ vs. $H_1: \mu_A \neq \mu_B$.

1. **Verossimilhança sob $H_0$:** $\hat{\mu} = \bar{Y} = \frac{n_A\bar{Y}_A + n_B\bar{Y}_B}{n_A + n_B}$ e:
   $$L_0(\hat{\mu}) = (2\pi\sigma^2)^{-n/2}\exp\left(-\frac{1}{2\sigma^2}\sum_{g \in \{A,B\}}\sum_{i=1}^{n_g}(y_{gi} - \bar{Y})^2\right).$$
2. **Verossimilhança sob $H_1$:** $\hat{\mu}_A = \bar{Y}_A$, $\hat{\mu}_B = \bar{Y}_B$ e:
   $$L_1(\hat{\mu}_A, \hat{\mu}_B) = (2\pi\sigma^2)^{-n/2}\exp\left(-\frac{1}{2\sigma^2}\left[\sum_{i=1}^{n_A}(y_{Ai}-\bar{Y}_A)^2 + \sum_{i=1}^{n_B}(y_{Bi}-\bar{Y}_B)^2\right]\right).$$
3. **Prova de $W = -2\log\Lambda$:** pela decomposição ortogonal $\sum_{i=1}^{n_g}(y_{gi}-\bar{Y})^2 = \sum_{i=1}^{n_g}(y_{gi}-\bar{Y}_g)^2 + n_g(\bar{Y}_g-\bar{Y})^2$, as somas intra-grupo cancelam-se em $-2(\log L_0 - \log L_1)$, restando:
   $$W = \frac{1}{\sigma^2}\left[n_A(\bar{Y}_A - \bar{Y})^2 + n_B(\bar{Y}_B - \bar{Y})^2\right] = \frac{(\bar{Y}_A - \bar{Y}_B)^2}{\sigma^2(n_A + n_B)^2}\left(n_A n_B^2 + n_B n_A^2\right) = \frac{1}{\sigma^2}\frac{n_A n_B}{n_A + n_B}(\bar{Y}_A - \bar{Y}_B)^2. \quad \blacksquare$$

### 1.4 Resultados Numéricos e Decisão Estatística ($\alpha = 0{,}05$, $\chi^2_{1, 0{,}95} = 3{,}8415$)

| Papel | Variável | Modelo | Unid. | Parâm. $A \cup B$ | $\bar{Y}_A / \bar{Y}_B / \bar{Y}$ | $\log L_0$ | $\log L_1$ | $W_{\text{obs}}$ | $p$-valor | Decisão |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Principal | Throughput DL | $\text{Gamma}(k, \beta)$ | Mbps | $k = 1{,}6771$ | 593,93 / 231,79 / 410,09 | -9.087,00 | -8.851,67 | **470,65** | $2{,}31 \times 10^{-104}$ | **Rejeita $H_0$** |
| Principal | RTT DL | $\mathcal{N}(\mu, \sigma^2)$ | ms | $\sigma^2 = 6.860{,}50$ | 11,75 / 87,20 / 50,05 | -7.633,10 | -7.497,45 | **271,31** | $5{,}89 \times 10^{-61}$ | **Rejeita $H_0$** |
| Complementar | Throughput UL | $\text{Gamma}(k, \beta)$ | Mbps | $k = 1{,}1579$ | 294,76 / 37,35 / 164,09 | -7.970,84 | -7.269,67 | **1.402,34** | $6{,}53 \times 10^{-307}$ | **Rejeita $H_0$** |
| Complementar | RTT UL | $\mathcal{N}(\mu, \sigma^2)$ | ms | $\sigma^2 = 5.215{,}78$ | 12,99 / 67,73 / 40,78 | -7.453,85 | -7.359,92 | **187,85** | $9{,}37 \times 10^{-43}$ | **Rejeita $H_0$** |

Em todos os quatro testes, $W_{\text{obs}} > 3{,}8415$ com $p$-valores $\le 9{,}37 \times 10^{-43}$ — **rejeita-se $H_0$ em todos os cenários**.

![Comparação LRT sob H0 vs H1](../figures/lrt_group_comparison_client13_vs_client10.png)

![Região crítica chi2_1 e estatísticas W_obs](../figures/lrt_chi2_summary_client13_vs_client10.png)

---

## 2. Discussão e Conclusão (Parte 2)

- **Interpretação prática de redes:** `client13` e `client10` pertencem a regimes de desempenho radicalmente distintos tanto em vazão ($2{,}56\times$ maior no download e $7{,}9\times$ maior no upload para `client13`, gerando $W_{\text{obs}} = 1.402{,}34$, cerca de $365\times$ o limiar crítico) quanto em latência média ($11{,}75$ vs. $87{,}20\text{ ms}$ no download).
- **Efeito conservador da estimação combinada ($A \cup B$):** a mistura dos dois grupos inflaciona $\sigma^2_{\text{pool}}$ (`6.860,50` vs. `31,94 ms²` em `client13`) e reduz $k_{\text{pool}}$ (`1,6771` vs. `348,78`), atenuando $W_{\text{obs}}$ (em RTT DL, a variância intra-grupo elevaria $W$ de `271,31` para `342,31`); ainda assim, $H_0$ é rejeitada de forma categórica.
- **Limitações dos modelos aplicados no LRT:** (1) suposição de igualdade de forma/variância ($k_A = k_B$ e $\sigma_A^2 = \sigma_B^2$) violada pela severa heterocedasticidade entre os clientes; (2) violação de unimodalidade e suporte positivo na Normal de `client10`; (3) dependência em relação ao servidor de destino e *drift* temporal em download; e (4) tratamento de $k$ e $\sigma^2$ estimados como constantes exatamente conhecidas na calibração assintótica $\chi^2_1$.

---

## 3. Uso de Ferramentas de IA e Link para o Código (Parte 2)

Assistentes de IA auxiliaram na conferência das derivações de $L_0$, $L_1$ e $-2\log\Lambda$, na implementação de [`src/lrt.py`](../../src/lrt.py) com logaritmo natural (`np.log`), na criação de [`tests/test_lrt.py`](../../tests/test_lrt.py) (incluindo verificação exata $-2(\ell_0 - \ell_1) = W_{\text{obs}}$, invariância de escala e simulações sob $H_0$/$H_1$ com `SEED = 42`) e na geração dos gráficos em [`src/plots.py`](../../src/plots.py). Todas as provas algébricas, resultados numéricos e figuras foram auditados manualmente e registrados em [`docs/ai-usage-log.md`](../../docs/ai-usage-log.md).

- **Link para o código:** https://github.com/juniorcomp/probest_projeto
