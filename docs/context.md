# Contexto da Disciplina e Regras de Entrega

## Identificação

- **Disciplinas:** COE241 — Estatística e Modelos Probabilísticos / COS868 — Probabilidade e Estatística para Aprendizado de Máquina
- **Período:** 2º Semestre de 2026
- **Professora:** Rosa Maria Meri Leão
- **Grupo:** Máximo de 2 alunos
  - **Integrante 1:** `<Nome Completo 1>`
  - **Integrante 2:** `<Nome Completo 2>` *(ou remover se individual)*
- **Link do repositório de código:** https://github.com/juniorcomp/probest_projeto

## Prazos e Formato de Entrega

- **Prazo final:** **20 de dezembro de 2026 até as 23:59**
- **Arquivo de entrega na plataforma:** **somente arquivo PDF** (`.pdf`).
- **Padrão obrigatório de nomeação do PDF:** `nome_partipantes_grupo.pdf` *(ex.: `MariaSilva_GabrielaMartins.pdf`)*.
- **Obrigatório no relatório:** indicar o link para o código utilizado na obtenção de todos os resultados (e descrever o uso de ferramentas de IA).
- **Fluxo de redação neste repositório:**
  - `reports/latex/`: fonte principal em LaTeX que compila o PDF final de entrega.
  - `reports/markdown/`: versão espelho em Markdown mantendo sincronia com os resultados numéricos, tabelas e figuras.

## Arquivos Base Fornecidos

- [`guide/projeto_completo.pdf`](../guide/projeto_completo.pdf) — enunciado completo (Partes 1 e 2, equações (1)–(25) e estrutura dos relatórios).
- `ndt_tests_tratado.csv` (nome citado no enunciado) — arquivo de dados limpo fornecido e armazenado sem alterações em [`data/raw/ndt_tests_corrigido.csv`](../data/raw/ndt_tests_corrigido.csv).

---

## Perfil Verificado do Dataset (`data/raw/ndt_tests_corrigido.csv`)

Arquivo validado (843.775 bytes, **7.087 linhas**, **8 colunas**, `0` valores vazios e `0` valores não-parseáveis):

- **Colunas (8):** `timestamp`, `download_throughput_bps`, `rtt_download_sec`, `upload_throughput_bps`, `rtt_upload_sec`, `packet_loss_percent`, `client`, `server`
- **Entidades:** 13 clientes (`client01`–`client13`) e 7 servidores (`server01`–`server07`)
- **Janela temporal real:** `2025-08-01 00:02:31.000 +0000` até `2025-08-30 23:54:52.000 +0000` *(o arquivo bruto **não vem ordenado por `timestamp`** — ordenar antes de qualquer split temporal)*.

### Faixas Verificadas (valores positivos válidos)

| Variável | Válidos (`> 0`) | Zeros (`== 0`) | Negativos (`< 0`) | Mín. positivo | Mediana (positivos) | Máximo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `download_throughput_bps` | 7.082 | 0 | 5 | ~0,95 Mbps | ~596,1 Mbps | ~933,3 Mbps |
| `upload_throughput_bps` | 7.085 | 0 | 2 | ~0,33 Mbps | ~297,9 Mbps | ~921,5 Mbps |
| `rtt_download_sec` | 7.082 | 0 | 5 | 0,002 s (2 ms) | 0,0116 s (11,6 ms) | 0,398 s |
| `rtt_upload_sec` | 7.085 | 0 | 2 | 0,002 s (2 ms) | 0,0109 s (10,9 ms) | 0,360 s |
| `packet_loss_percent` | 5.611 | 1.471 | 5 | 0,00012% | 0,641% | 22,389% |

### Cuidados Obrigatórios de Pré-processamento

1. **Sentinelas negativas (`< 0`) em exatamente 7 linhas (0,10% do dataset):**
   - 2 linhas com falha no upload (`upload_throughput_bps = -1.0`, `rtt_upload_sec = -1.0`; download válido).
   - 5 linhas com falha no download (`download_throughput_bps = -1.0`, `rtt_download_sec = -0.001`, `packet_loss_percent = -1.0`; upload válido).
   - Filtrar qualquer métrica com `< 0` (não apenas `== -1`, pois `rtt_download_sec` usa `-0.001`).
2. **Escala de `packet_loss_percent`:** os valores estão em **percentual `[0, 100]`** (máx. `22,39%`, 1.471 zeros exatos). É obrigatório dividir por `100` para obter a fração $p \in [0, 1]$ antes do modelo Beta–Binomial.
3. **Decisões pendentes:** registrar o critério final de tratamento das sentinelas (`D01`) e demais escolhas metodológicas em [`docs/decisions.md`](./decisions.md).
