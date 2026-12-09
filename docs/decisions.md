# Registro de Decisões Metodológicas (ADRs)

Decisões em aberto e escolhas fechadas ao longo do projeto. Nenhuma modelagem deve assumir valores arbitrários sem registro aqui.

| ID | Tópico | Status | Decisão / Opções | Justificativa / Observações |
| :--- | :--- | :--- | :--- | :--- |
| **D01** | Tratamento de sentinelas negativas (`< 0`) | **Em aberto (Limpeza simples)** | Substituir valores `< 0` por `NaN` por variável (preservando upload/download válidos nas 7 linhas com falha parcial) vs remover as 7 linhas inteiras. | Corrupção de múltiplos pontos **resolvida** com o arquivo original [`data/raw/ndt_tests_corrigido.csv`](../data/raw/ndt_tests_corrigido.csv). Recomendado: converter `< 0` (`-1.0` e `-0.001` em `rtt_download_sec`) para `NaN` por coluna na EDA univariada e filtrar pares válidos nos scatter plots/modelagem, documentando as 7 linhas afetadas. |
| **D02** | Seleção de entidades (Parte 1 e Parte 2) | **Pendente** | Escolher 2 clientes ou 1 cliente + 1 servidor na Parte 1, e 2 clientes ou 2 servidores na Parte 2. | Depende das tabelas e gráficos da EDA após resolver `D01`. |
| **D03** | Quantis selecionados na EDA | **Pendente** | Sugestão inicial: `0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99`. | Justificar foco na cauda superior (`p90`, `p99`) para latência/perda e cauda inferior para throughput em redes. |
| **D04** | Estratégia do split 70/30 (Bayes) | **Pendente** | Split cronológico (`70%` primeiros timestamps -> treino, `30%` finais -> teste) vs split aleatório estratificado. | Para previsão em séries de medição de rede, split cronológico tende a refletir melhor previsão temporal; validar estacionariedade na EDA. |
| **D05** | Hiperparâmetros das priors e $n_t$ | **Pendente** | Definir $(\mu_0, \tau_0^2)$, $(a_0, b_0)$ para Beta e Gamma (fracamente informativas vs não informativas) e confirmar $n_t = 1000$ no Beta–Binomial. | Justificar matematicamente na Seção 3.3 e avaliar sensibilidade frente ao MLE. |
| **D06** | Formato dual do relatório e nome do PDF | **Definido** | Manter fonte principal em LaTeX (`reports/latex/`) para compilar o PDF final + versão espelho em Markdown (`reports/markdown/`). | PDF final para envio deve seguir exatamente `nome_partipantes_grupo.pdf` (ex.: `MariaSilva_GabrielaMartins.pdf`). |
