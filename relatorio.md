# Predição de Inadimplência em Crédito Pessoal: Formalismo Teórico, Ensembles, Decomposição Viés–Variância e Risco de Bayes

**Autores:** Lucas Gomes Bussinger da Silva (RA: 247314) · Victor Itiro Ogitsu (RA: 244075)  
**Repositório GitHub:** https://github.com/pancollenn/MC846-credit-risk

### Resumo

Estimamos o risco de inadimplência grave em dois anos na base *Give Me Some Credit* ($N = 150.000$, $d = 10$, prevalência positiva de $6,68\%$). Comparamos modelos individuais — Regressão Logística regularizada $L_2$ (Ridge) e $L_1$ (Lasso), Árvore de Decisão CART e Rede Neural MLP — contra *ensembles* de árvores — Random Forest (*Bagging*), XGBoost e LightGBM (*Gradient Boosting*). Em virtude do forte desbalanceamento da base ($93,32\%$ de tomadores adimplentes), a acurácia bruta já nasce artificialmente elevada ($0,9332$ até para um classificador constante), exigindo enfoque central em **Precisão, Revogação (Sensibilidade), F1-Score, PR-AUC e ROC-AUC** — nas quais o baseline linear ingênuo obtém apenas $\text{F1} = 0,2295$ e $\text{ROC-AUC} = 0,8163$. A escolha do modelo campeão utiliza estritamente a ROC-AUC na validação. No teste independente ($N_{\text{teste}} = 22.500$), avaliamos discriminação (ROC-AUC e PR-AUC com *bootstrap* pareado de 1.000 reamostragens), decomposição empírica Viés²–Variância ($B=25$), calibração direta e pós-ajuste (Brier Score, ECE, Platt Scaling e Regressão Isotônica), o custo operacional sob matriz de perdas assimétrica ($C_{\text{FP}} = 1, C_{\text{FN}} = 10, \tau^* = 1/11$) e interpretabilidade pós-ajuste, confirmando ganho expressivo ($+0,0492$ em ROC-AUC e $+0,0534$ em PR-AUC para o campeão **XGBoost** sobre a logística).

<!-- pagebreak -->

## 1. Contextualização e sanidade dos dados

### Pergunta de pesquisa e formulação matemática

A partir do perfil financeiro e do histórico de pagamentos disponíveis no momento da concessão, qual a probabilidade condicional de um tomador apresentar inadimplência grave nos próximos dois anos? Na tarefa supervisionada, $\mathbf{X} \in \mathbb{R}^{N \times d}$ representa os atributos antes da imputação, com $N = 150.000$ observações e $d = 10$ preditores. O alvo $y \in \{0, 1\}^N$ assume valor $1$ quando ocorre atraso de 90 dias ou mais (`SeriousDlqin2yrs`) na janela de dois anos da base *Give Me Some Credit* [1].

Cada estimador produz uma estimativa $\hat{p}(\mathbf{x}) \approx \mathbb{P}(Y = 1 \mid \mathbf{X} = \mathbf{x})$. Avaliamos a capacidade global de ordenar tomadores por risco e, sob uma razão explícita de custos, a utilidade econômica da decisão binária. Para a instituição financeira, o falso negativo ($a = 0 \mid y = 1$) concede crédito a um futuro inadimplente, gerando perda severa de capital; o falso positivo ($a = 1 \mid y = 0$) recusa crédito a um bom pagador, implicando apenas perda de margem financeira. O objetivo operacional é minimizar a perda esperada por tomador sob a seguinte matriz de perdas assimétricas:

| Decisão / Desfecho | Adimplente ($y = 0$) | Inadimplente ($y = 1$) |
|---|---:|---:|
| Conceder ($a = 0$) | $0$ | $10$ |
| Recusar ($a = 1$) | $1$ | $0$ |

Os valores representam unidades relativas de custo ilustrativas ($C_{\text{FN}} = 10 \times C_{\text{FP}}$). A análise assume custo homogêneo entre contratos e preserva o recorte populacional histórico da base.

### Métricas e linha de base

A **ROC-AUC** mede a probabilidade de ranquear um caso inadimplente acima de um adimplente, sendo invariante a cortes. A precisão média (**PR-AUC** / AP) resume a curva precisão–sensibilidade e é particularmente informativa em classes raras, cujo piso aleatório coincide com a prevalência ($0,0668$). O **Brier Score** ($\frac{1}{N}\sum(y_i - \hat{p}_i)^2$) e o **Expected Calibration Error (ECE)** quantificam a acurácia probabilística e o desvio ponderado em relação às frequências empíricas. Para o Gate de Sanidade reportamos também acurácia e F1 no corte padrão $0,50$; para decisão operacional contrastamos $\tau = 0,50$ com o limiar ótimo de Bayes $\tau^* = 1/11$.

### Variáveis e qualidade da amostra

| Atributo | Interpretação e tipo estatístico |
|---|---|
| `RevolvingUtilizationOfUnsecuredLines` | Utilização de crédito rotativo (saldo / limite), razão contínua |
| `age` | Idade do tomador em anos inteiros, discreto |
| `NumberOfTime30-59DaysPastDueNotWorse` | Contagem histórica de atrasos de 30 a 59 dias |
| `DebtRatio` | Razão declarada entre dívida mensal e renda bruta, contínua |
| `MonthlyIncome` | Renda mensal autodeclarada (US$), contínua |
| `NumberOfOpenCreditLinesAndLoans` | Contagem de linhas de crédito e empréstimos em aberto |
| `NumberOfTimes90DaysLate` | Contagem histórica de atrasos graves ($\ge 90$ dias) |
| `NumberRealEstateLoansOrLines` | Contagem de empréstimos hipotecários / imobiliários |
| `NumberOfTime60-89DaysPastDueNotWorse` | Contagem histórica de atrasos de 60 a 89 dias |
| `NumberOfDependents` | Número de dependentes no núcleo familiar |

A base contém $10.026$ positivos ($6,68\%$) e $139.974$ negativos ($93,32\%$), razão de desbalanceamento $\approx 1:14$. `MonthlyIncome` possui $29.731$ ausentes ($19,82\%$) e `NumberOfDependents` possui $3.924$ ($2,62\%$). Um teste $t$ de Welch sobre a taxa de inadimplência com renda informada ($6,95\%$) versus ausente ($5,61\%$) rejeita fortemente ausência completamente aleatória ($t = 8,76$, $p = 1,93 \times 10^{-18}$). Além disso, quando `MonthlyIncome` é nulo, a mediana de `DebtRatio` salta de $0,296$ para $1.159,0$, revelando que o sistema registra o valor nominal da dívida nesse campo. Por isso, todos os pipelines utilizam imputação por mediana acoplada a indicadores binários de ausência (`add_indicator=True`).

Observamos ainda um registro inválido com `age = 0` e $269$ linhas sincronizadas contendo os códigos sentinela `96` (5 casos) e `98` (264 casos) nas três colunas de atraso — grupo com taxa empírica de inadimplência de $54,65\%$ (contra $6,60\%$ nos demais). Convertemos `age = 0` e os códigos `96`/`98` em `NaN` para preservá-los via indicadores de ausência sem distorcer a escala linear. As caudas pesadas de `RevolvingUtilizationOfUnsecuredLines` (máximo $50.708$) e `DebtRatio` (máximo $329.664$) recebem corte suave (*capping*) no percentil $99,9$ aprendido exclusivamente no treino.

![Distribuição do alvo](reports/01_distribuicao_alvo.png) ![Diagnóstico de missings](reports/01_missings.png)

![Sentinelas 96 e 98](reports/01_sentinelas.png) ![Correlação de Pearson e Spearman](reports/01_correlacao_alvo.png)

### Gate de não trivialidade e impacto do desbalanceamento

Um ponto metodológico central nesta base é o **forte desbalanceamento entre classes**: $93,32\%$ dos registros pertencem à classe negativa (adimplentes) e apenas $6,68\%$ à classe positiva (inadimplentes). Por isso, até um classificador constante trivial ($\hat{y} \equiv 0$, que ignora todas as covariáveis) já atinge **$93,32\%$ de acurácia**, porém com $\text{Revogação} = 0\%$, $F_1 = 0$ e $\text{ROC-AUC} = 0,50$. A Regressão Logística baseline ingênua (mediana, padronização e hiperparâmetros padrão) obteve no conjunto de teste ($N=22.500$):

| Métrica do baseline linear | Valor observado | Critério literal ($\le 0,92$) | Interpretação estatística |
|---|---:|---|---|
| Acurácia ($\tau = 0,50$) | $0,9361$ | Excede | Inflada pela classe majoritária ($93,32\%$; ganho real de apenas $+0,29$ p.p. sobre chutar tudo zero) |
| Precisão / Revogação ($\tau = 0,50$) | $0,599 / 0,142$ | — | Perde $85,8\%$ dos inadimplentes reais no corte padrão |
| F1-Score ($\tau = 0,50$) | $0,2295$ | Dentro | Evidencia severa limitação do modelo linear na classe rara |
| ROC-AUC | $0,8163$ | Dentro | Margem substancial de ganho ($+0,056$) para modelos não-lineares |

O volume amostral ($N = 150.000 \ge 1.000$), a dimensionalidade ($d = 10 \ge 8$) e a rejeição de bases de brinquedo são atendidos com folga. Como a acurácia bruta nasce distorcida pelo desbalanceamento de $93,32\%$, **este relatório concentra a avaliação estatística e operacional nas métricas sensíveis à classe minoritária e invariantes ao desbalanceamento: Precisão, Revogação (Sensibilidade), F1-Score, PR-AUC (*Average Precision*) e ROC-AUC**. Sob essas métricas, o baseline linear situa-se muito abaixo do teto de $0,92$, confirmando genuíno desafio estatístico.

<!-- pagebreak -->

## 2. Formalismo teórico e premissas dos modelos

### Regressão logística regularizada ($L_2$ Ridge e $L_1$ Lasso)

A regressão logística assume verossimilhança condicional de Bernoulli com ligação canônica *logit*:
$$Y \mid \mathbf{X} = \mathbf{x} \sim \text{Bernoulli}(\mu(\mathbf{x})), \quad \ln\left(\frac{\mu(\mathbf{x})}{1 - \mu(\mathbf{x})}\right) = \beta_0 + \boldsymbol{\beta}^T \mathbf{x}$$
Sob a perspectiva de estimação **Máximo a Posteriori (MAP)**:
- **Regularização $L_2$ (Ridge):** Equivale a uma priori Gaussiana isotrópica $\boldsymbol{\beta} \sim \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$, penalizando $\frac{\lambda}{2}\|\boldsymbol{\beta}\|_2^2$ com $\lambda = 1/\tau^2$. Encolhe pesos suavemente e estabiliza a inversão da Hessiana $-\mathbf{X}^T \mathbf{W} \mathbf{X}$ diante da multicolinearidade entre as três faixas de atraso.
- **Regularização $L_1$ (Lasso):** Equivale a uma priori de Laplace $p(\beta_j) = \frac{1}{2b}e^{-|\beta_j|/b}$, penalizando $\lambda\|\boldsymbol{\beta}\|_1$. Seus vértices nos eixos coordenados induzem esparsidade exata ao zerar atributos redundantes ou de relação não-linear fraca no espaço original.

Por impor aditividade linear no *logit*, o modelo falha em capturar quebras bruscas de risco (como a transição de uso do rotativo acima de $100\%$ ou a diferença entre $0$ e $\ge 1$ atraso grave) e interações multiplicativas entre dívida e renda.

### Árvore de decisão CART

O algoritmo CART aproxima a função de regressão por particionamento recursivo ortogonal do espaço $\mathbb{R}^d$ em $M$ regiões disjuntas $R_1, \dots, R_M$, atribuindo a cada folha a frequência empírica $\hat{p}_m$. A cada nó, escolhe-se o corte $(j, s)$ que maximiza a redução ponderada da impureza de Gini $I_G(p) = 2p(1-p)$. Embora capture interações e degraus não-lineares sem exigir escalonamento monotônico, a busca gulosa hierárquica torna árvores profundas altamente sensíveis a pequenas variações amostrais (alta variância).

### Rede neural MLP

A rede *Multilayer Perceptron* (MLP) utiliza função de perda de entropia cruzada binária com penalidade $L_2$ ($\alpha$) e ativações ReLU nas camadas ocultas, produzindo um *logit* contínuo linear por partes $\sigma(g_\theta(\mathbf{x}))$. O ajuste com otimizador Adam sobre atributos padronizados permite aprender interações suaves de alta ordem. Contudo, a otimização não convexa exige convergência adequada da função objetivo (evitando parada precoce baseada apenas em acurácia sobre base desbalanceada).

### Random Forest e Gradient Boosting (XGBoost / LightGBM)

- **Random Forest (*Bagging*):** Ajusta $M$ árvores profundas em reamostragens *bootstrap* com sorteio aleatório de $m \le \sqrt{d}$ atributos por divisão [2]. Para estimadores com variância $\sigma^2$ e correlação pareada média $\rho$, a variância agregada obedece a:
  $$\text{Var}\left(\frac{1}{M}\sum_{m=1}^M \hat{f}_m(\mathbf{x})\right) = \rho\sigma^2 + \frac{1 - \rho}{M}\sigma^2$$
  A subamostragem de preditores reduz $\rho$ ao impedir que um único atributo dominante controle a raiz de todas as árvores, reduzindo drasticamente a variância sem inflar o viés.
- **Gradient Boosting (XGBoost e LightGBM):** Constrói um modelo aditivo sequencial $F_M(\mathbf{x}) = F_0(\mathbf{x}) + \sum_{m=1}^M \eta h_m(\mathbf{x})$ por descida de gradiente funcional sobre a perda logística, utilizando informação de primeira e segunda ordem (gradientes $g_i$ e hessianas $h_i$) para ajustar árvores rasas sobre pseudo-resíduos negativos [3, 4, 5]. A taxa de aprendizado (*shrinkage*) $\eta$ e a subamostragem controlam a variância enquanto o somatório sequencial reduz sistematicamente o viés de aproximação.

### Registro prévio de hipótese e critério de falseamento

- **Hipótese de erro:** Como os dados exibem degraus não-lineares agudos (atrasos $\ge 90$ dias multiplicando o risco e descontinuidades em `DebtRatio` sem renda), prevemos que modelos lineares sofrerão predominantemente de **viés de aproximação**, enquanto árvores profundas individuais sofrerão de **alta variância**.
- **Previsão observável:** Métodos de *Boosting* (LightGBM/XGBoost) deverão superar significativamente os modelos lineares (definimos $\Delta\text{ROC-AUC} > 0,005$ em intervalo *bootstrap* pareado como ganho relevante) e apresentar o menor viés quadrático e melhor PR-AUC frente ao Random Forest.
- **Critério de falseamento:** Caso a Regressão Logística ($L_2$ ou $L_1$) atinja ROC-AUC igual ou superior aos *ensembles* no teste, ou o intervalo *bootstrap* de $\Delta\text{ROC-AUC}$ inclua valores $\le 0,005$, refuta-se a hipótese de dominância não-linear.

<!-- pagebreak -->

## 3. Protocolo experimental e validação estatística

### Partições e garantia contra vazamento (*Data Leakage*)

Os $150.000$ registros foram divididos em **Treino ($70\% = 105.000$)**, **Validação ($15\% = 22.500$)** e **Teste Independente ($15\% = 22.500$)** por meio de duas divisões estratificadas pela classe alvo (`seed = 42`), preservando exatamente $6,68\%$ de positivos em todas as partições. A ausência de carimbos temporais ou IDs de cliente na base impede validação cronológica ou agrupada por indivíduo.

As regras fixas determinísticas (`age == 0 -> NaN` e `96/98 -> NaN`) operam por registro. Todo parâmetro estatístico — limites do percentil $99,9$ (`QuantileCapper`), medianas e indicadores de ausência (`SimpleImputer`), além de média e desvio padrão (`StandardScaler`) — está encapsulado em `Pipeline` do `scikit-learn`. Durante a busca em validação cruzada, cada dobra aprende essas transformações exclusivamente nos seus $4/5$ de treino. O conjunto de teste permaneceu totalmente isolado durante toda a seleção de modelos e hiperparâmetros.

### Estratégia de busca de hiperparâmetros

Empregamos `RandomizedSearchCV` com **5-Fold Stratified Cross-Validation** sobre o conjunto de treino ($N=105.000$), maximizando a ROC-AUC média com semente `42`:

| Modelo | Espaço de busca explorado | Candidatos |
|---|---|---:|
| Logística ($L_2$) | $C \in \{0,001; 0,01; 0,1; 1; 10\}$, solver L-BFGS | $5$ |
| Logística ($L_1$) | $C \in \{0,001; 0,01; 0,1; 1; 10\}$, solver liblinear | $5$ |
| Árvore CART | Gini/Entropia; prof. $\in \{4, 6, 8, 10, \text{livre}\}$; min\_split $\in \{20, 50\}$; min\_leaf $\in \{10, 20, 50\}$; $\alpha_{\text{poda}} \in \{0; 0,0005; 0,001\}$ | $8$ |
| Rede Neural MLP | Camadas $\in \{(16), (32), (32, 16)\}$; $\alpha \in \{0,001; 0,01\}$; Adam (`lr=0,002`, `max_iter=250`) | $6$ |
| Random Forest | Árvores $\in \{150, 200, 300\}$; prof. $\in \{8, 10, 12, 14\}$; min\_leaf $\in \{10, 20\}$; `max_features` $\in \{\sqrt{d}, 0,4\}$ | $5$ |
| XGBoost | Árvores $\in \{150, 250\}$; $\eta \in \{0,03; 0,05; 0,10\}$; prof. $\in \{3, 4, 5\}$; subsample $\in \{0,8; 1,0\}$; colsample $\in \{0,8; 1,0\}$ | $6$ |
| LightGBM | Árvores $\in \{150, 250\}$; $\eta \in \{0,03; 0,05; 0,10\}$; prof. $\in \{4, 5, 6\}$; folhas $\in \{15, 31\}$; subsample $\in \{0,8; 1,0\}$ | $8$ |

O campeão é definido estritamente pela maior ROC-AUC no conjunto de **validação**.

<!-- pagebreak -->

## 4. Modelagem, ensembles e decomposição de erro

### Modelos ajustados e curva de complexidade CART

| Modelo | Hiperparâmetros ótimos selecionados (5-Fold CV) | ROC-AUC (CV) |
|---|---|---:|
| Logística ($L_2$) | $C = 0,001$ (convergência em 13 iterações) | $0,8128$ |
| Logística ($L_1$) | $C = 0,001$ (convergência em 9 iterações; esparsidade induzida) | $0,8153$ |
| Árvore CART | Gini, `max_depth=8`, `min_samples_split=50`, `min_samples_leaf=20`, `ccp_alpha=0,0` | $0,8437$ |
| Rede Neural MLP | Camadas `(32,)`, $\alpha = 0,001$ (convergência em 97 épocas sem *warnings*) | $0,8561$ |
| Random Forest | 200 árvores, `max_depth=14`, `min_samples_leaf=20`, `max_features='sqrt'` | $0,8624$ |
| XGBoost | 250 árvores, `max_depth=4`, $\eta = 0,05$, `subsample=0,8`, `colsample_bytree=0,8` | $0,8635$ |
| LightGBM | 250 árvores, `max_depth=4`, `num_leaves=15`, $\eta = 0,05$, `subsample=0,8` | $0,8629$ |

Na curva de validação da CART (Figura 5), uma árvore rasa (`depth=2`) sofre de **subajuste** (*underfitting*), alcançando apenas $0,7793$ de ROC-AUC na validação. O ótimo empírico ocorre exatamente em `max_depth=8` ($0,8562$ na validação; $0,8591$ no treino). A partir de `depth=10`, o modelo entra em regime severo de **sobreajuste** (*overfitting*): em `depth=22`, o treino atinge $0,9383$ enquanto a validação despenca para $0,7785$.

![Curva de validação CART](reports/02_cart_depth_curve.png)

### Decomposição empírica Viés²–Variância via Bootstrap ($B = 25$)

Para comprovar mecanisticamente a teoria de redução de erro dos *ensembles*, executamos $B = 25$ reamostragens *bootstrap* sobre o conjunto de treino ($N=105.000$), avaliando as probabilidades preditas $\hat{f}_b(\mathbf{x})$ na validação ($N_{\text{val}} = 22.500$) e decompondo o erro quadrático esperado em $\text{Bias}^2 = \frac{1}{N}\sum (y_i - \bar{f}(\mathbf{x}_i))^2$ e $\text{Variância} = \frac{1}{N}\sum \widehat{\text{Var}}_b(\hat{f}_b(\mathbf{x}_i))$:

| Modelo investigado | Viés² ($\text{Bias}^2$) | Variância amostral | Erro Total (MSE) | % Viés² | % Variância |
|---|---:|---:|---:|---:|---:|
| CART Profunda (`max_depth=16`) | $0,04947$ | $0,00960$ | $0,05906$ | $83,75\%$ | $16,25\%$ |
| CART Afinada (`max_depth=8`) | $0,04884$ | $0,00260$ | $0,05143$ | $94,95\%$ | $5,05\%$ |
| Regressão Logística ($L_2$) | $0,05200$ | **$0,000017$** | $0,05202$ | $99,97\%$ | $0,03\%$ |
| Random Forest (*Bagging*) | $0,04874$ | $0,000224$ | $0,04897$ | $99,54\%$ | $0,46\%$ |
| XGBoost (*Boosting*) | **$0,04849$** | $0,000309$ | **$0,04880$** | $99,37\%$ | $0,63\%$ |
| LightGBM (*Boosting*) | $0,04850$ | $0,000310$ | $0,04881$ | $99,36\%$ | $0,64\%$ |

![Decomposição empírica Viés-Variância](reports/02_bias_variance_decomposition.png)

Os resultados confirmam ponto a ponto as premissas teóricas:
1. **Rigidez linear:** A Regressão Logística exibe variância praticamente nula ($0,000017$), mas paga o preço com o maior Viés² ($0,05200$).
2. **Estabilização via *Bagging*:** A CART profunda sofre forte instabilidade ($0,00960$ de variância). O Random Forest derruba a variância para $0,000224$ — uma **redução de $97,7\%$ frente à CART profunda e de $91,4\%$ frente à CART afinada** — confirmando a redução do termo $(1-\rho)/M$ e do fator de correlação $\rho$ pela amostragem de $\sqrt{d}$ atributos.
3. **Redução de viés via *Boosting*:** XGBoost e LightGBM atingem os menores valores de Viés² ($0,04849$ e $0,04850$) e menor MSE total ($0,04880$), mostrando que a descida funcional de gradiente captura interações sutis inacessíveis às árvores independentes do Random Forest.

### Sensibilidade dos ensembles

![Sensibilidade a n_estimators](reports/05_sensitivity_n_estimators.png) ![Sensibilidade a max_depth](reports/05_sensitivity_max_depth.png)

![Sensibilidade do LightGBM à taxa de aprendizado](reports/05_sensitivity_learning_rate.png)

No Random Forest, a ROC-AUC na validação cresce rapidamente nas primeiras 100 árvores e estabiliza em platô próximo a $0,871$ sem degradar por sobreajuste, conforme previsto pela lei dos grandes números para estimadores descorrelacionados. No *Boosting*, taxas de aprendizado elevadas ($\eta = 0,20$) e profundidades maiores ($> 6$) elevam a AUC de treino e degradam a validação, ao passo que $\eta \in [0,03 ; 0,05]$ com árvores rasas (`max_depth=4`) maximizam a generalização.

<!-- pagebreak -->

## 5. Resultados, calibração, decisão e trade-offs

### Avaliação comparativa no conjunto de teste independente

| Modelo | Treino AUC | Validação AUC | Teste AUC | IC 95% Teste AUC | Teste PR-AUC | Brier Score | ECE | Gap (Treino–Val) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Logística ($L_2$) | $0,8131$ | $0,8222$ | $0,8224$ | $[0,810 ; 0,835]$ | $0,3602$ | $0,0524$ | $0,0169$ | $-0,0091$ |
| Logística ($L_1$) | $0,8150$ | $0,8254$ | $0,8273$ | $[0,815 ; 0,840]$ | $0,3617$ | $0,0527$ | $0,0301$ | $-0,0104$ |
| Árvore CART | $0,8598$ | $0,8548$ | $0,8573$ | $[0,847 ; 0,867]$ | $0,3655$ | $0,0502$ | $0,0045$ | $0,0050$ |
| Rede Neural MLP | $0,8630$ | $0,8702$ | $0,8685$ | $[0,859 ; 0,878]$ | $0,3919$ | $0,0494$ | $0,0053$ | $-0,0072$ |
| Random Forest | $0,9027$ | $0,8713$ | **$0,8722$** | $[0,863 ; 0,882]$ | $0,4076$ | $0,0487$ | $0,0054$ | $0,0313$ |
| **XGBoost (Campeão Val.)** | $0,8755$ | **$0,8714$** | $0,8716$ | $[0,862 ; 0,881]$ | **$0,4136$** | **$0,0485$** | $0,0042$ | **$0,0041$** |
| LightGBM | $0,8753$ | $0,8711$ | $0,8717$ | $[0,862 ; 0,881]$ | $0,4133$ | **$0,0485$** | **$0,0037$** | $0,0042$ |

O campeão selecionado pela ROC-AUC na validação foi o **XGBoost** ($0,8714$), em empate estatístico com LightGBM ($0,8711$) e Random Forest ($0,8713$). Os intervalos *bootstrap* pareados de 1.000 reamostragens estratificadas confirmam o critério pré-registrado:

| Comparação pareada (Bootstrap, $B = 1.000$) | Métrica | Diferença estimada | IC 95% |
|---|---|---:|---|
| XGBoost $-$ Regressão Logística ($L_2$) | ROC-AUC | **$+0,0492$** | $[+0,0410 ; +0,0568]$ |
| XGBoost $-$ Regressão Logística ($L_2$) | PR-AUC | **$+0,0534$** | $[+0,0396 ; +0,0658]$ |
| LightGBM $-$ Regressão Logística ($L_2$) | ROC-AUC | $+0,0492$ | $[+0,0407 ; +0,0568]$ |
| LightGBM $-$ Regressão Logística ($L_2$) | PR-AUC | $+0,0531$ | $[+0,0391 ; +0,0652]$ |
| XGBoost $-$ Random Forest | ROC-AUC | $-0,0006$ | $[-0,0026 ; +0,0013]$ |
| XGBoost $-$ Random Forest | PR-AUC | $+0,0060$ | $[-0,0030 ; +0,0144]$ |
| LightGBM $-$ XGBoost | ROC-AUC | $+0,00002$ | $[-0,0008 ; +0,0008]$ |

Como o intervalo para `XGBoost − Logística (L2)` situa-se inteiramente acima de `+0,041` (quase 10× acima da margem de `0,005`), **confirma-se a hipótese inicial** de forte não-linearidade. Entre *Boosting* e Random Forest, há empate estatístico em ROC-AUC (intervalo inclui zero), com vantagem numérica de $+0,0060$ em PR-AUC e menor *gap* de generalização (`0,0041` vs. `0,0313`) a favor do *Boosting*.

![Curvas ROC no teste](reports/02_roc_curves.png) ![Curvas Precision-Recall no teste](reports/02_pr_curves.png)

![Desempenho em treino, validação e teste](reports/02_bias_variance_gap.png)

### Calibração direta e experimento pós-ajuste (Platt Scaling e Regressão Isotônica)

No diagrama de confiabilidade (Figura 9), **LightGBM** ($\text{ECE} = 0,0037$, Brier $= 0,0485$) e **XGBoost** ($\text{ECE} = 0,0042$, Brier $= 0,0485$) aderem com precisão à diagonal ideal nas faixas de maior densidade amostral, ao passo que a Regressão Logística ($L_2$) subestima sistematicamente o risco na faixa de $10\%\text{–}40\%$ ($\text{ECE} = 0,0169$). Testamos calibração pós-ajuste treinada estritamente na validação (`CalibratedClassifierCV` com `FrozenEstimator`) e avaliada no teste:

| Modelo | Método de calibração | ROC-AUC | Brier Score | ECE | Custo Bayes ($\tau^*$) |
|---|---|---:|---:|---:|---:|
| Random Forest | Original (sem pós-ajuste) | $0,8722$ | **$0,0487$** | $0,0054$ | $0,3212$ |
| Random Forest | Platt Scaling (Sigmoid) | $0,8722$ | $0,0499$ | $0,0097$ | $0,3490$ |
| Random Forest | Regressão Isotônica | $0,8715$ | $0,0487$ | **$0,0033$** | **$0,3210$** |
| XGBoost | Original (sem pós-ajuste) | **$0,8716$** | **$0,0485$** | $0,0042$ | **$0,3232$** |
| XGBoost | Platt Scaling (Sigmoid) | $0,8716$ | $0,0500$ | $0,0087$ | $0,3624$ |
| XGBoost | Regressão Isotônica | $0,8713$ | $0,0486$ | **$0,0028$** | $0,3248$ |
| LightGBM | Original (sem pós-ajuste) | $0,8717$ | **$0,0485$** | $0,0037$ | $0,3194$ |
| LightGBM | Platt Scaling (Sigmoid) | $0,8717$ | $0,0485$ | $0,0035$ | **$0,3172$** |
| LightGBM | Regressão Isotônica | $0,8714$ | $0,0486$ | **$0,0028$** | $0,3197$ |

A Regressão Isotônica reduz o ECE dos três *ensembles* para $\approx 0,0028\text{–}0,0033$, mas a perda logística otimizada diretamente pelos *ensembles* já produz Brier Score ótimo e probabilidades prontas para decisão sem necessidade de recalibração paramétrica (o *Platt Scaling* chega a distorcer a forma das probabilidades do XGBoost e do Random Forest, degradando o custo operacional).

![Diagrama de confiabilidade](reports/05_reliability_diagram.png)

### Teoria da Decisão de Bayes sob custos assimétricos

Sob a matriz de perdas ($C_{\text{FP}} = 1$, $C_{\text{FN}} = 10$), recusar crédito ($a = 1$) gera risco condicional $1 \cdot (1 - p)$ e conceder ($a = 0$) gera risco $10 \cdot p$. A minimização do risco esperado de Bayes prescreve recusar sempre que:
$$1 - p \le 10p \iff p \ge \tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{1}{11} \approx 0,0909$$

| Estimador | Limiar | FP | FN | Sensibilidade | Precisão | Custo / caso | Redução vs. $\tau=0,50$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logística ($L_2$) | $0,50$ | $143$ | $1.290$ | $14,2\%$ | $59,9\%$ | $0,5797$ | — |
| Logística ($L_2$) | $1/11$ | $1.660$ | $692$ | $54,0\%$ | $32,8\%$ | $0,3813$ | $-34,2\%$ |
| Logística ($L_1$) | $1/11$ | $1.975$ | $633$ | $57,9\%$ | $30,6\%$ | $0,3691$ | $-38,4\%$ |
| Árvore CART | $1/11$ | $2.158$ | $566$ | $62,4\%$ | $30,3\%$ | $0,3475$ | $-36,9\%$ |
| Rede Neural MLP | $1/11$ | $2.743$ | $465$ | $69,1\%$ | $27,5\%$ | $0,3286$ | $-44,5\%$ |
| Random Forest | $1/11$ | $3.166$ | $406$ | $73,0\%$ | $25,8\%$ | $0,3212$ | $-43,3\%$ |
| XGBoost | $0,50$ | $193$ | $1.196$ | $20,5\%$ | $61,5\%$ | $0,5401$ | — |
| **XGBoost** | **$1/11$** | $2.953$ | $432$ | $71,3\%$ | $26,6\%$ | $0,3232$ | **$-40,2\%$** |
| LightGBM | $0,50$ | $196$ | $1.195$ | $20,5\%$ | $61,2\%$ | $0,5398$ | — |
| **LightGBM** | **$1/11$** | $3.007$ | $418$ | $72,2\%$ | $26,5\%$ | **$0,3194$** | **$-40,8\%$** |

A varredura empírica de limiares no teste (Figura 10) confirma a teoria: os mínimos empíricos absolutos de custo ocorrem em $\tau = 0,090$ (LightGBM: $0,3200$), $\tau = 0,085$ (XGBoost: $0,3218$) e $\tau = 0,095$ (Random Forest: $0,3219$) — convergindo exatamente sobre o limiar teórico $\tau^* = 1/11 = 0,0909$ e reduzindo os custos operacionais em mais de $40\%$ frente ao limiar ingênuo de $0,50$.

![Curva de Risco de Bayes](reports/02_bayes_cost_curve.png)

### Interpretabilidade pós-ajuste e contraste linear vs. ensembles

| Modelo / Métrica | 1º Atributo | 2º Atributo | 3º Atributo |
|---|---|---|---|
| **XGBoost · Permutação (MDA)** | Uso do rotativo ($40,9\%$) | Atrasos 90+ dias ($18,8\%$) | Atrasos 30–59 dias ($17,1\%$) |
| **LightGBM · Permutação (MDA)** | Uso do rotativo ($40,4\%$) | Atrasos 90+ dias ($18,1\%$) | Atrasos 30–59 dias ($16,7\%$) |
| **Random Forest · Permutação (MDA)** | Uso do rotativo ($35,1\%$) | Atrasos 90+ dias ($20,8\%$) | Atrasos 30–59 dias ($17,8\%$) |
| **Random Forest · MDI (Impureza)** | Atrasos 90+ dias ($29,3\%$) | Uso do rotativo ($20,8\%$) | Atrasos 60–89 dias ($14,3\%$) |
| **Logística $L_2$ · $|\beta|$ padronizado** | Atrasos 90+ dias ($\beta=+0,384$) | Atrasos 30–59 dias ($\beta=+0,367$) | Idade ($\beta=-0,322$) |

![Contraste Coeficientes Lineares vs MDA](reports/05_linear_coefs_vs_mda.png) ![Dependência Parcial Top 2](reports/05_pdp_top2_features.png)

O contraste entre a Regressão Logística e os *ensembles* revela a explicação estrutural para o ganho de $+0,05$ em ROC-AUC:
1. **Colapso linear no uso do rotativo:** Na Logística $L_2$, `RevolvingUtilizationOfUnsecuredLines` recebe coeficiente padronizado quase nulo ($\beta = +0,0062$, apenas $0,38\%$ da soma de $|\beta|$), e na Logística $L_1$ é **zerado** junto com outros 8 atributos (esparsidade MAP de Laplace). Contudo, no MDA fora de amostra do XGBoost e do LightGBM, o uso do rotativo é disparado o **preditor #1**, respondendo por **$\approx 41\%$ do poder preditivo**. Isso ocorre porque a relação é altamente não-linear com patamar de saturação (Figura 11b): entre $0,0$ e $1,0$ o risco cresce suavemente até $11,5\%$, mas ao ultrapassar $100\%$ do limite ($1,00 \to 1,11$) salta bruscamente para $17,3\%$, enquanto valores extremos na cauda tornam o ajuste linear global ineficaz.
2. **Degrau nos atrasos graves:** O PDP de `NumberOfTimes90DaysLate` confirma o degrau discreto observado na análise exploratória: $0$ atrasos corresponde a $5,26\%$ de risco marginal médio, $1$ atraso salta para $17,39\%$ e $2$ atrasos atingem $27,99\%$, estabilizando acima de $34\%$ para $\ge 4$ ocorrências.
3. **Discrepância MDI vs. MDA:** No Random Forest, o MDI superestimou variáveis contínuas como `DebtRatio` (5º no MDI contra 6º no MDA) e `Atrasos 60–89`, enquanto o MDA fora de amostra restaurou a hierarquia causal real.

### Custo computacional e trade-offs operacionais

| Modelo | Busca 5-Fold (s) | Ajuste Final (s) | Inferência 1 linha (ms) | Interpretabilidade |
|---|---:|---:|---:|---|
| Logística ($L_2$) | $3,75$ | $0,14$ | $2,68$ | Direta via razão de chances $e^{\beta_j}$ |
| Logística ($L_1$) | $4,95$ | $0,18$ | $2,73$ | Direta e esparsa (9 variáveis zeradas) |
| Árvore CART | $18,02$ | $0,44$ | $2,57$ | Direta via regras de decisão |
| Rede Neural MLP | $229,62$ | $8,98$ | $2,80$ | Caixa-preta; exige PDP/permutação |
| Random Forest | $119,43$ | $5,60$ | $26,22$ | Agregada; latência ~8× maior |
| **XGBoost** | $19,11$ | $0,87$ | $3,68$ | Pós-ajuste (MDA, ganho, PDP) |
| **LightGBM** | $21,55$ | $0,64$ | $3,29$ | Pós-ajuste (MDA, ganho, PDP) |

Em produção de crédito, **XGBoost** e **LightGBM** oferecem o melhor compromisso operacional: combinam máxima discriminação (ROC-AUC $\approx 0,872$, PR-AUC $\approx 0,414$), calibração natural excelente ($\text{ECE} \le 0,0042$), baixa latência de inferência ($3,3\text{–}3,7$ ms incluindo pré-processamento) e explicabilidade pós-ajuste robusta via MDA e PDPs.

<!-- pagebreak -->

## 6. Conclusão e diagnóstico crítico

O **XGBoost** consagrou-se como campeão pela métrica pré-definida de validação ($\text{ROC-AUC} = 0,8714$), seguido em empate estatístico pelo **LightGBM** ($\text{Val AUC} = 0,8711$; $\text{Teste AUC} = 0,8717$) e **Random Forest** ($\text{Teste AUC} = 0,8722$). Nos intervalos *bootstrap* pareados no teste, ambos os métodos de *Boosting* superaram a Regressão Logística ($L_2$) em $+0,0492$ de ROC-AUC ($\text{IC } 95\%: [0,0410 ; 0,0568]$) e $+0,053$ em PR-AUC, confirmando integralmente a hipótese inicial e rejeitando a suficiência de fronteiras lineares aditivas. A decomposição empírica Viés²–Variância comprovou que o Random Forest elimina $97,7\%$ da variância de uma árvore CART profunda, enquanto o *Gradient Boosting* atinge o menor viés quadrático ($0,04849$) e o menor MSE probabilístico ($0,04880$). Sob custos assimétricos ($1:10$), o limiar ótimo de Bayes ($\tau^* = 1/11$) reduziu o custo operacional em mais de $40\%$ em relação ao corte padrão de $0,50$.

**Limitações e trabalhos futuros:** A base é histórica e não possui datas de concessão nem identificadores únicos de tomadores, o que impede validação *out-of-time* e agrupamento por cliente (há $646$ vetores brutos duplicados). Além disso, a matriz de perdas $1:10$ é constante entre contratos. Investigações futuras devem incorporar validação temporal em coortes recentes, estimação de custo esperado por valor de exposição (*Loss Given Default*) e auditoria de equidade algorítmica (*fairness*) por faixa etária.

<!-- pagebreak -->

## Referências e reprodução

1. Kaggle. [Give Me Some Credit — Competition Data](https://www.kaggle.com/competitions/GiveMeSomeCredit/data).
2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
3. Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. *The Annals of Statistics*, 29(5), 1189–1232.
4. Chen, T.; Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *ACM SIGKDD*, 785–794.
5. Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS*, 30.
6. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.

**Reprodução determinística:** Execute `uv sync --locked` seguido de `uv run --locked python src/main.py` na raiz do repositório (Python 3.12.16, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `lightgbm 4.7.0`, `seed = 42`). Todos os gráficos e tabelas são regenerados em `reports/`.
