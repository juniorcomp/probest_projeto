# Registro de Uso de Ferramentas de IA

Este log alimenta diretamente a seção obrigatória **"Uso de Ferramentas de IA e Link para o código"** da Parte 1 (Seção 5.6) e da Parte 2 (Seção 6.3) em [`guide/projeto_completo.pdf`](../guide/projeto_completo.pdf).

| Data | Etapa | Como a IA auxiliou | Verificação humana realizada |
| :--- | :--- | :--- | :--- |
| 2026-12-09 | Setup & Documentação | Estruturação inicial de pastas, `.gitignore`, inicialização do Git, configuração de skills locais (`.agents/skills/`), síntese do enunciado e fórmulas em `docs/` e inspeção automatizada do CSV bruto que revelou múltiplos pontos e sentinelas `-1`. | Revisão da árvore de diretórios, conferência das equações (1)–(25) contra `guide/projeto_completo.pdf` e verificação direta dos exemplos anômalos do CSV. |
| 2026-12-09 | Validação do Dataset Bruto | Remoção da cópia corrompida, perfilamento completo de `data/raw/ndt_tests_corrigido.csv` (7.087 linhas, `0` erros de parsing), identificação da sentinela `-0.001` em `rtt_download_sec`, escala `[0, 100]` de perda e timestamps fora de ordem; atualização de `docs/` e `AGENTS.md`. | Conferência direta dos sumários de contagem (`valid_pos`, `zero`, `neg`, `unparseable=0`), inspeção das 7 linhas com valores negativos e checagem de `git status`. |
| 2026-12-09 | Limpeza & EDA Descritiva | Implementação de `src/data.py` e `src/eda.py`, criação da suíte de testes unitários (`tests/test_data.py`, `tests/test_eda.py`) com dados sintéticos e reais, geração de `data/processed/ndt_tests_clean.csv` e exportação das tabelas resumo (`reports/tables/eda_*.csv`). | Execução de `pytest -v` (7/7 testes aprovados, incluindo invariantes de escala e `ddof=1`) e conferência das contagens de sentinelas e linhas exportadas (65 por cliente, 35 por servidor). |
