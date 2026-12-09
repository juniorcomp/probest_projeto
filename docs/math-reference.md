# Referência Matemática (Fonte Única de Verdade)

Equações e parametrizações extraídas de [`guide/projeto_completo.pdf`](../guide/projeto_completo.pdf) (Seções 4 e 6).

---

## 1. Modelo Normal–Normal (RTT)

Assume-se $R = (r_1, \dots, r_n)$ IID com variância conhecida $\sigma^2 = \hat{\sigma}^2_{\text{MLE}}$ (obtida na Seção 3.2):

- **Likelihood (Eq. 1):** $r_i \mid \mu \sim \mathcal{N}(\mu, \sigma^2)$
- **Prior (Eq. 2):** $\mu \sim \mathcal{N}(\mu_0, \tau_0^2)$
- **Posterior (Eq. 3–5):** $\mu \mid \mathbf{r} \sim \mathcal{N}(\mu_n, \tau_n^2)$, onde $\bar{r} = \frac{1}{n}\sum_{i=1}^n r_i$:
  $$\tau_n^2 = \left(\frac{1}{\tau_0^2} + \frac{n}{\sigma^2}\right)^{-1}, \qquad \mu_n = \tau_n^2 \left(\frac{\mu_0}{\tau_0^2} + \frac{n\bar{r}}{\sigma^2}\right)$$
- **Posterior Predictive (Eq. 6):**
  $$R_{\text{novo}} \mid \mathbf{r} \sim \mathcal{N}(\mu_n, \sigma^2 + \tau_n^2)$$
  - $\mathbb{E}[R_{\text{novo}} \mid \mathbf{r}] = \mu_n$
  - $\operatorname{Var}(R_{\text{novo}} \mid \mathbf{r}) = \sigma^2 + \tau_n^2$

---

## 2. Modelo Beta–Binomial (Fração de Perda)

Como [`data/raw/ndt_tests_corrigido.csv`](../data/raw/ndt_tests_corrigido.csv) fornece `packet_loss_percent` em **percentual `[0, 100]`** (máx. `22,39%`), é obrigatório dividir por `100` (`p_t = packet_loss_percent / 100.0`) para obter a fração $p_t \in [0, 1]$. Em seguida, fixa-se um número de pacotes por observação $n_t$ (sugestão do guia: $n_t = 1000$) para converter a fração em contagem $x_t = \operatorname{round}(p_t \cdot n_t)$ (e apresentar $n_t$ ou $n_{\text{tot}}$ no relatório).

- **Likelihood (Eq. 7):** $X_t \mid p \sim \text{Binomial}(n_t, p)$
- **Prior (Eq. 8):** $p \sim \text{Beta}(a_0, b_0)$
- **Posterior (Eq. 9–11):** com $x_{\text{tot}} = \sum_{t=1}^n x_t$ e $n_{\text{tot}} = \sum_{t=1}^n n_t$:
  $$p \mid D \sim \text{Beta}(a_n, b_n), \qquad a_n = a_0 + x_{\text{tot}}, \qquad b_n = b_0 + (n_{\text{tot}} - x_{\text{tot}})$$
- **Posterior Predictive (Eq. 12–15):** para novo período com $n_\star$ pacotes:
  $$P(X_{\text{novo}} = k \mid D) = \binom{n_\star}{k} \frac{\mathrm{B}(a_n + k, b_n + n_\star - k)}{\mathrm{B}(a_n, b_n)}, \quad k = 0, 1, \dots, n_\star$$
  - Média da contagem: $\mathbb{E}[X_{\text{novo}} \mid D] = n_\star \frac{a_n}{a_n + b_n}$
  - Variância da contagem: $\operatorname{Var}[X_{\text{novo}} \mid D] = n_\star \frac{a_n b_n (a_n + b_n + n_\star)}{(a_n + b_n)^2 (a_n + b_n + 1)}$
  - Proporção preditiva (estimador Bayesiano para $p$): $\mathbb{E}[X_{\text{novo}}/n_\star \mid D] = \frac{a_n}{a_n + b_n}$

---

## 3. Modelo Gama–Gama (Throughput)

Assume-se $Y = (y_1, \dots, y_n)$ com parâmetro de **shape** $k > 0$ conhecido ($k = \hat{k}_{\text{MLE}}$ da Seção 3.2) e **rate** $\beta > 0$ desconhecido.

- **Likelihood (Eq. 16–17):** $y_i \mid \beta \sim \text{Gamma}(k, \beta)$
  $$f(y \mid k, \beta) = \frac{\beta^k}{\Gamma(k)} y^{k-1} e^{-\beta y}, \qquad y > 0$$
- **Prior (Eq. 18):** $\beta \sim \text{Gamma}(a_0, b_0)$ (shape $a_0$, rate $b_0$)
- **Posterior (Eq. 19–22):**
  $$\beta \mid \mathbf{y} \sim \text{Gamma}(a_n, b_n), \qquad a_n = a_0 + nk, \qquad b_n = b_0 + \sum_{i=1}^n y_i$$
  $$\mathbb{E}[\beta \mid \mathbf{y}] = \frac{a_n}{b_n}, \qquad \operatorname{Var}[\beta \mid \mathbf{y}] = \frac{a_n}{b_n^2}$$
- **Posterior Predictive — Beta-prime Escalada (Eq. 23–25):**
  $$p(y_{\text{novo}} \mid \mathbf{y}) = \frac{\Gamma(k + a_n)}{\Gamma(k)\Gamma(a_n)} \frac{1}{b_n} \left(\frac{y_{\text{novo}}}{b_n}\right)^{k-1} \left(1 + \frac{y_{\text{novo}}}{b_n}\right)^{-(k+a_n)}, \qquad y_{\text{novo}} > 0$$
  - Média preditiva (existe se $a_n > 1$): $\mathbb{E}[Y_{\text{novo}} \mid \mathbf{y}] = \frac{k b_n}{a_n - 1}$
  - Variância preditiva (existe se $a_n > 2$): $\operatorname{Var}[Y_{\text{novo}} \mid \mathbf{y}] = \frac{k(k + a_n - 1)b_n^2}{(a_n - 1)^2 (a_n - 2)}$

---

## 4. Testes de Razão de Verossimilhança (LRT)

Sejam dois grupos $g \in \{A, B\}$ com tamanhos amostrais $n_A, n_B$ e $n = n_A + n_B$.

### 4.1 LRT Gama–Gama (Throughput)
Modelo: $Y_{gi} \mid \beta_g \sim \text{Gamma}(k, \beta_g)$ com $k$ conhecido ($k = \hat{k}_{\text{MLE}}$).
Hipóteses: $H_0: \beta_A = \beta_B = \beta$ vs $H_1: \beta_A \neq \beta_B$.
$$W_{\text{obs}} = -2\log \Lambda = 2k \left[ n_A \log\left(\frac{\bar{Y}}{\bar{Y}_A}\right) + n_B \log\left(\frac{\bar{Y}}{\bar{Y}_B}\right) \right]$$
onde $\bar{Y} = \frac{n_A \bar{Y}_A + n_B \bar{Y}_B}{n_A + n_B}$. Rejeita-se $H_0$ se $W_{\text{obs}} > \chi^2_{1, 1-\alpha}$.

### 4.2 LRT Normal–Normal (RTT)
Modelo: $Y_{gi} \mid \mu_g \sim \mathcal{N}(\mu_g, \sigma^2)$ com $\sigma^2 > 0$ conhecida (estimada por MLE).
Hipóteses: $H_0: \mu_A = \mu_B = \mu$ vs $H_1: \mu_A \neq \mu_B$.
$$W_{\text{obs}} = -2\log \Lambda = \frac{1}{\sigma^2} \frac{n_A n_B}{n_A + n_B} (\bar{Y}_A - \bar{Y}_B)^2$$
Rejeita-se $H_0$ se $W_{\text{obs}} > \chi^2_{1, 1-\alpha}$.

---

## 5. Mapeamento para Python (`numpy` / `scipy.stats`)

| Conceito no Guia | Parametrização em Python | Cuidado Obrigatório |
| :--- | :--- | :--- |
| $\text{Gamma}(k, \beta)$ (shape, rate) | `scipy.stats.gamma(a=k, loc=0, scale=1/beta)` | `scipy` usa **scale** $= 1/\beta$, nunca `rate`; usar `floc=0` em `gamma.fit(...)`. |
| $\hat{\sigma}^2_{\text{MLE}}$ (Normal) | `np.var(r, ddof=0)` | Usar `ddof=0` no MLE; reservar `ddof=1` para variância amostral na EDA. |
| $\log$ nas fórmulas do LRT | `np.log(...)` | Logaritmo natural ($\ln$), nunca `np.log10`. |
| Quantil crítico $\chi^2_{1, 1-\alpha}$ | `scipy.stats.chi2.ppf(1 - alpha, df=1)` | Para $\alpha = 0{,}05$, $\chi^2_{1, 0{,}95} \approx 3{,}8415$. |
| Beta-prime escalada | `scipy.stats.betaprime(a=k, b=a_n, scale=b_n)` | Verificar suporte $y > 0$ e condições $a_n > 1$ (média) e $a_n > 2$ (variância). |
| Perda percentual (`packet_loss_percent`) | `p = df["packet_loss_percent"] / 100.0` | Dataset está em `[0, 100]` (máx. `22,39%`); converter para `[0, 1]` antes de `x_t = round(p * n_t)`. |
