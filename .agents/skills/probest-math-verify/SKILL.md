---
name: probest-math-verify
description: >-
  Use this skill whenever writing, reviewing, or testing statistical modeling,
  MLE, Bayesian inference, posterior predictive, or Likelihood Ratio Test (LRT)
  code in src/ and tests/ for the COE241/COS868 project.
---

# Verificação Matemática e Estatística (COE241/COS868)

Checklist obrigatório para garantir que nenhuma convenção de parametrização, escala ou domínio quebre os cálculos em `src/` e `tests/`.

## 1. Armadilhas Críticas de Parametrização

- **Gamma no `scipy.stats.gamma`:**
  - O PDF do enunciado usa shape $k > 0$ e **rate** $\beta > 0$: $f(y \mid k, \beta) = \frac{\beta^k}{\Gamma(k)} y^{k-1} e^{-\beta y}$.
  - No `scipy.stats.gamma`, os argumentos são `a=k`, `loc=0` (fixar `floc=0` no `.fit()`) e **`scale = 1 / beta`**. Nunca passe `beta` diretamente como `scale`.
- **Variância MLE vs Amostral na Normal:**
  - Estatística descritiva (EDA): variância amostral não-viesada com `ddof=1`.
  - MLE da Normal ($\hat{\sigma}^2_{\text{MLE}}$): usar `ddof=0` ($\frac{1}{n}\sum (r_i - \bar{r})^2$).
- **Logaritmo no LRT:**
  - Sempre usar logaritmo natural (`np.log`), nunca `np.log10` ou `np.log2`.
  - Decisão do teste LRT a nível $\alpha$: rejeitar $H_0$ se $W_{\text{obs}} > \chi^2_{1, 1-\alpha}$ (`scipy.stats.chi2.ppf(1 - alpha, df=1)`).

## 2. Pré-processamento e Domínios Válidos

- **Sentinelas:** filtrar valores negativos inválidos (`-1` / `-1.0`) antes de qualquer cálculo e registrar quantas linhas foram removidas por variável.
- **Perda de pacotes (`packet_loss_percent`):** confirmar explicitamente a escala (percentual `[0, 100]` vs fração `[0, 1]`) antes de converter para $p_t \in [0, 1]$ e computar $x_t = \text{round}(p_t \cdot n_t)$ no modelo Beta–Binomial.
- **Suporte da Gamma:** garantir $y > 0$ estrito.
- **Condições de existência da Beta-prime escalada (preditiva Gama–Gama):**
  - Validar `assert a_n > 1` antes de calcular $\mathbb{E}[Y_{\text{novo}} \mid \mathbf{y}] = \frac{k b_n}{a_n - 1}$.
  - Validar `assert a_n > 2` antes de calcular $\operatorname{Var}[Y_{\text{novo}} \mid \mathbf{y}] = \frac{k(k + a_n - 1) b_n^2}{(a_n - 1)^2 (a_n - 2)}$.

## 3. Protocolo de Verificação em `tests/`

Para cada nova função estatística em `src/`:
1. Criar teste unitário com **dados sintéticos** de parâmetros conhecidos (ex.: amostras grandes geradas com $(k, \beta)$ ou $(\mu, \sigma^2)$ conhecidos) e verificar recuperação dos parâmetros MLE.
2. Testar propriedades analíticas da posterior conjugada (ex.: conforme $n$ cresce, $\mu_n \to \bar{r}$ e $\tau_n^2 \to 0$; sob $H_0$ no LRT, $W_{\text{obs}} \ge 0$ e $W_{\text{obs}} = 0$ quando $\bar{Y}_A = \bar{Y}_B$).
3. Rodar `pytest` após cada alteração e confirmar 100% de aprovação antes de gerar tabelas ou gráficos para o relatório.
