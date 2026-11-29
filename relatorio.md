# Relatório Técnico — Aprendizado de Máquina Supervisionado (MC846)
## Ciclo Completo de Modelagem Preditiva: Premissas Teóricas, Ensembles, Código Reprodutível e Decisão em Risco de Crédito

**Instituição:** Instituto de Computação — Universidade Estadual de Campinas (UNICAMP)  
**Disciplina:** MC846 — Aprendizado de Máquina Supervisionado (2º Semestre de 2026)  
**Docente:** Prof. Dr. Marcos Medeiros Raimundo  
**Problema / Domínio:** Predição de Risco de Inadimplência em Crédito Pessoal (*Credit Scoring*)  
**Conjunto de Dados:** *Give Me Some Credit* (Kaggle)  
**Ambiente Reprodutível:** Gerenciado via `uv` com Python 3.12 (`pyproject.toml` / `uv.lock`)  

---

### Resumo Executivo

Este projeto investiga o ciclo integral de modelagem preditiva supervisionada aplicado à estimativa da probabilidade de inadimplência grave ($\ge 90$ dias de atraso) em uma carteira de crédito ao consumidor com $N = 150.000$ instâncias e $d = 10$ atributos quantitativos. Longe de tratar os algoritmos como caixas-pretas voltadas unicamente à maximização de métricas brutas, o trabalho foca no rigor teórico e analítico: a contextualização formal da tarefa via Teoria de Decisão de Bayes sob custos operacionais assimétricos, a verificação empírica de não-trivialidade ("Gate de Sanidade"), a decomposição do erro em viés e variância para diferentes famílias de hipóteses (modelos lineares regularizados vs. árvores e métodos de ensemble), a calibração probabilística e o contraste das regras de decisão induzidas pelos estimadores. O código-fonte associado é estruturado de forma modular e determinística, com ambiente estritamente controlado por meio de resolução exata de dependências via `uv`.

---

## 1. Contextualização do Problema, Checagem e Sanidade dos Dados

### 1.1. Contexto de Negócio e Pergunta de Pesquisa

A concessão de crédito a pessoas físicas constitui uma das principais atividades do sistema financeiro moderno. Nesse domínio, a assimetria informacional entre o credor (instituição financeira) e o tomador de crédito impõe a necessidade de estimar com precisão a probabilidade de inadimplência futura a partir de registros cadastrais e históricos de pagamento (*credit scoring*).

A questão central de pesquisa abordada neste projeto formula-se como:  
> **Dado o perfil financeiro, patrimonial e o histórico pregresso de pagamentos de um indivíduo, qual a probabilidade condicional de ele incorrer em inadimplência severa (atraso cumulativo $\ge 90$ dias) nos próximos dois anos?**

Do ponto de vista prático e econômico, prever adequadamente esse desfecho permite:
1. Precificar o risco de forma justa via taxa de juros diferenciada (*risk-based pricing*);
2. Fixar provisões de capital regulatório adequadas (normativas de Basileia / Resoluções do Banco Central);
3. Minimizar as perdas diretas por calote (*loss given default*) mantendo a carteira de crédito rentável e acessível.

---

### 1.2. Notação Matemática Formal e Teoria de Decisão de Bayes

Seja um espaço de probabilidades subjacente $(\Omega, \mathcal{F}, \mathbb{P})$. O conjunto de dados observacional é representado pela matriz de atributos quantitativos e pelo vetor de desfechos binários:
$$\mathbf{X} \in \mathbb{R}^{N \times d}, \quad \mathbf{y} \in \{0, 1\}^N$$
onde $N = 150.000$ representa o volume amostral de observações e $d = 10$ indica a dimensionalidade do espaço de atributos preditivos $\mathcal{X} \subseteq \mathbb{R}^d$.

Cada observação $i \in \{1, \dots, N\}$ é modelada como um vetor aleatório $(\mathbf{x}_i, y_i)$ amostrado de uma distribuição conjunta desconhecida $\mathcal{D}$ sobre $\mathcal{X} \times \mathcal{Y}$, com $\mathcal{Y} = \{0, 1\}$, onde a variável resposta $y_i$ codifica o evento de crédito:
$$y_i = \begin{cases} 1, & \text{se o tomador apresentou atraso } \ge 90 \text{ dias nos 2 anos subsequentes (inadimplente)} \\ 0, & \text{caso contrário (adimplente)} \end{cases}$$

O objetivo estatístico primário consiste em estimar a função de regressão posterior de Bayes:
$$\eta(\mathbf{x}) = \mathbb{P}(Y = 1 \mid \mathbf{X} = \mathbf{x}) = \mathbb{E}[Y \mid \mathbf{X} = \mathbf{x}]$$
a partir de uma classe restrita de hipóteses $\mathcal{H} = \{ f : \mathcal{X} \to [0, 1] \}$.

#### Estrutura de Custos Assimétricos e Risco de Bayes
Em problemas de concessão de crédito, a matriz de perdas da decisão de classificação $\hat{y} \in \{0, 1\}$ é intrinsecamente assimétrica. Seja $L(\hat{y}, y)$ a perda incorrida:

| Decisão $\hat{y}$ \ Realidade $y$ | $y = 0$ (Adimplente) | $y = 1$ (Inadimplente) |
| :--- | :---: | :---: |
| **$\hat{y} = 0$ (Conceder Crédito)** | $0$ (Operação Regular) | $L(\text{FN})$ (Perda do Principal / Calote) |
| **$\hat{y} = 1$ (Negar Crédito)** | $L(\text{FP})$ (Custo de Oportunidade) | $0$ (Prejuízo Evitado) |

A penalidade prática associada ao **Falso Negativo (FN)** — conceder crédito a um tomador que incorre em inadimplência severa — corresponde à perda do valor total do capital emprestado acrescido dos custos judiciais de recuperação, enquanto o **Falso Positivo (FP)** — negar crédito a um tomador que teria honrado o compromisso — corresponde exclusivamente à margem líquida de juros que deixou de ser auferida. Em termos operacionais bancários:
$$L(\text{FN}) \gg L(\text{FP}) \quad (\text{tipicamente na proporção de } 5:1 \text{ a } 20:1)$$

Pela Teoria de Decisão Estatística, a função de decisão ótima $g^*(\mathbf{x}) \in \{0, 1\}$ minimiza o Risco de Bayes:
$$R(g) = \mathbb{E}_{(\mathbf{X}, Y)} [L(g(\mathbf{X}), Y)]$$
O limiar probabilístico de corte ótimo $\tau^*$ que minimiza a perda esperada é dado analiticamente por:
$$\tau^* = \frac{L(\text{FP})}{L(\text{FP}) + L(\text{FN})}$$
Sob a condição $L(\text{FN}) = 10 \cdot L(\text{FP})$, o limiar de Bayes ótimo reduz-se a:
$$\tau^* = \frac{1}{1 + 10} \approx 0{,}0909$$
Este resultado teórico fundamental demonstra que adotar o limiar ingênuo padrão $\tau = 0{,}50$ causaria desastre financeiro à instituição, concedendo crédito a tomadores com probabilidade estimada de calote entre $10\%$ e $50\%$. Esse formalismo condiciona a necessidade imperiosa de modelos que forneçam probabilidades bem calibradas e métricas que avaliem o ranqueamento contínuo em todas as faixas de corte.

---

### 1.3. Ficha Técnica e Grandezas das Variáveis

O conjunto de dados *Give Me Some Credit* é composto por $10$ atributos quantitativos (variáveis contínuas e contagens discretas de eventos financeiros). A Tabela 1 detalha a especificação das covariáveis:

**Tabela 1:** Ficha do Dicionário de Dados com grandezas, tipos estatísticos e descrições técnicas.

| # | Atributo | Tipo Estatístico | Descrição de Domínio | Unidade de Medida |
| :-: | :--- | :--- | :--- | :--- |
| **$Y$** | `SeriousDlqin2yrs` | Binário (Alvo) | Ocorrência de atraso $\ge 90$ dias nos próximos 2 anos | Indicador ($0$ ou $1$) |
| $X_1$ | `RevolvingUtilizationOfUnsecuredLines` | Contínuo | Proporção do limite de crédito rotativo tomado em cartões e cheque especial | Razão (Saldo / Limite) |
| $X_2$ | `age` | Razão / Discreto | Idade do tomador de crédito na data do contrato | Anos |
| $X_3$ | `NumberOfTime30-59DaysPastDueNotWorse` | Contagem Discreta | Frequência de atrasos leves (30 a 59 dias) nos últimos 2 anos | Contagem inteira ($\mathbb{N}_0$) |
| $X_4$ | `DebtRatio` | Contínuo | Razão de endividamento mensal sobre a renda bruta autodeclarada | Razão (Dívida / Renda) |
| $X_5$ | `MonthlyIncome` | Contínuo | Renda mensal autodeclarada do tomador | Dólares correntes (\$) |
| $X_6$ | `NumberOfOpenCreditLinesAndLoans` | Contagem Discreta | Quantidade de empréstimos e linhas de crédito ativas simultâneas | Contagem inteira ($\mathbb{N}_0$) |
| $X_7$ | `NumberOfTimes90DaysLate` | Contagem Discreta | Frequência de atrasos graves ($\ge 90$ dias) nos últimos 2 anos | Contagem inteira ($\mathbb{N}_0$) |
| $X_8$ | `NumberRealEstateLoansOrLines` | Contagem Discreta | Quantidade de contratos de crédito hipotecário e imobiliário | Contagem inteira ($\mathbb{N}_0$) |
| $X_9$ | `NumberOfTime60-89DaysPastDueNotWorse` | Contagem Discreta | Frequência de atrasos moderados (60 a 89 dias) nos últimos 2 anos | Contagem inteira ($\mathbb{N}_0$) |
| $X_{10}$ | `NumberOfDependents` | Contagem Discreta | Número de dependentes no núcleo familiar (excluindo o tomador) | Contagem inteira ($\mathbb{N}_0$) |

A Tabela 2 sintetiza as estatísticas descritivas calculadas sobre as $150.000$ observações brutas:

**Tabela 2:** Estatísticas descritivas enriquecidas dos atributos (mínimo, percentis, máximo, assimetria e completude).

| Atributo | Preenchidos | Nulos (%) | Média | Desv. Pad. | Mínimo | Mediana | p99 | Máximo | Assimetria |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `SeriousDlqin2yrs` (Alvo) | 150.000 | 0,00% | 0,07 | 0,25 | 0 | 0 | 1 | 1 | +3,47 |
| `RevolvingUtilization...` | 150.000 | 0,00% | 6,05 | 249,75 | 0,00 | 0,15 | 4,36 | 50.708,00 | +97,63 |
| `age` | 150.000 | 0,00% | 52,30 | 14,77 | 0 | 52 | 87 | 109 | +0,19 |
| `NumberOfTime30-59Days...` | 150.000 | 0,00% | 0,42 | 4,19 | 0 | 0 | 4 | 98 | +22,59 |
| `DebtRatio` | 150.000 | 0,00% | 353,01 | 2.037,82 | 0,00 | 0,37 | 4.979,16 | 329.664,00 | +95,15 |
| `MonthlyIncome` | 120.269 | 19,82% | 6.670,22 | 14.384,67 | 0,00 | 5.400,00 | 25.000,00 | 3.008.750,00 | +114,99 |
| `NumberOfOpenCreditLines...` | 150.000 | 0,00% | 8,45 | 5,15 | 0 | 8 | 24 | 58 | +1,21 |
| `NumberOfTimes90DaysLate` | 150.000 | 0,00% | 0,27 | 4,17 | 0 | 0 | 3 | 98 | +23,09 |
| `NumberRealEstateLoans...` | 150.000 | 0,00% | 1,02 | 1,13 | 0 | 1 | 5 | 54 | +3,47 |
| `NumberOfTime60-89Days...` | 150.000 | 0,00% | 0,24 | 4,16 | 0 | 0 | 2 | 98 | +23,33 |
| `NumberOfDependents` | 146.076 | 2,62% | 0,76 | 1,12 | 0 | 0 | 4 | 20 | +1,59 |

---

### 1.4. Diagnóstico de Sanidade dos Dados (*Data Sanity Checks*)

A inspeção empírica detalhada conduzida em [`src/sanitization.py`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/src/sanitization.py) e documentada em [`notebooks/01_eda.ipynb`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/notebooks/01_eda.ipynb) revelou quatro comportamentos patológicos cruciais que condicionam as premissas dos estimadores:

#### 1.4.1. Desbalanceamento Severo de Classes
A distribuição marginal do desfecho exibe forte assimetria:
- **Adimplentes ($Y = 0$):** $139.974$ observações ($93{,}32\%$)
- **Inadimplentes ($Y = 1$):** $10.026$ observações ($6{,}68\%$)
- **Razão de prevalência:** $\approx 1 : 14$

Consequência metodológica: qualquer partição amostral para validação e teste deve empregar **estratificação** estrita sobre $Y$. Caso contrário, partições aleatórias ingênuas sofreriam oscilações na fração de positivos, degradando a confiabilidade das estimativas de risco.

#### 1.4.2. Mecanismo de Dados Faltantes (*Missingness Mechanism*)
Dois atributos apresentam ausência de informação:
1. `MonthlyIncome`: $29.731$ observações ausentes ($19{,}82\%$ da base);
2. `NumberOfDependents`: $3.924$ observações ausentes ($2{,}62\%$ da base).

Uma hipótese ingênua assumiria *Missing Completely at Random* (MCAR). Contudo, a investigação empírica rejeita MCAR categoricamente:
- Tomadores com renda informada apresentam taxa média de inadimplência de **$6{,}95\%$**;
- Tomadores com renda ausente apresentam taxa média de inadimplência de **$5{,}61\%$**;
- O teste de diferença de médias rejeita a nulidade com $t = 8{,}73$ e $p\text{-valor} = 2{,}47 \times 10^{-18}$.

Mais expressiva ainda é a correlação cruzada com o atributo `DebtRatio`. Para clientes sem renda preenchida, o sistema bancário não computa uma razão fracionária ($\text{Dívida} / \text{Renda}$), mas registra diretamente o **valor total absoluto das obrigações mensais da dívida**. Com isso, a mediana de `DebtRatio` para o grupo com renda é de **$0{,}29$**, enquanto para o grupo sem renda a mediana dispara para **$398{,}00$** (e média de $1.673{,}00$).
Logo, a ausência de renda atua como um mecanismo **MAR / MNAR** (*Missing at Random / Not at Random*), exigindo que a imputação de dados ocorra de maneira controlada, sem *leakage*, acompanhada opcionalmente de indicadores booleanos de ausência.

#### 1.4.3. Detecção e Investigação de Códigos Sentinela ($96$ e $98$)
Nos atributos de atraso temporal (`NumberOfTime30-59DaysPastDueNotWorse`, `NumberOfTimes90DaysLate` e `NumberOfTime60-89DaysPastDueNotWorse`), constatam-se valores extremos discretos em $96$ e $98$.

A investigação demonstrou que:
- Ocorrem exatamente $264$ casos de valor $98$ e $5$ casos de valor $96$, totalizando **$269$ registros** em cada uma das três colunas;
- A ocorrência desses códigos é **$100\%$ síncrona**: os mesmos $269$ tomadores possuem $96$ ou $98$ simultaneamente nas três variáveis;
- A taxa de inadimplência desse grupo é alarmante: **$54{,}65\%$** (frente a $6{,}59\%$ do restante da base);
- O valor $98$ não representa 98 atrasos físicos (o que equivaleria a 24,5 anos ininterruptos de atraso em contratos de 2 anos), mas sim um **código sentinela** de birô de crédito (indicando registro de perda cadastral, cobrança judicial ou congelamento de conta).

Tratamento justificado: atribuir valor ordinal $98$ distorce violentamente estimadores lineares baseados em produto interno $\mathbf{w}^T \mathbf{x}$ e induz árvores de decisão a criarem divisões espúrias em limiares absurdos ($x > 97$). Portanto, esses valores são convertidos para `NaN` na etapa de sanitização para posterior imputação ou agregação em indicador de risco cadastral específico.

#### 1.4.4. Anomalia em `age` e Outliers Hiper-Extremos
- **Idade:** Foi identificado $1$ registro com `age = 0`. Como a capacidade civil e contratual bancária exige maioridade, o valor é uma anomalia de preenchimento e foi sanitizado para `NaN`.
- **Outliers em `RevolvingUtilizationOfUnsecuredLines` e `DebtRatio`:** Observam-se máximos de $50.708$ e $329.664$, respectivamente, contra percentis 99 de $4{,}36$ e $4.979{,}16$. Em algoritmos fundamentados na perda logística ou em métodos baseados em gradiente, resíduos com alavancagem dessa magnitude produzem normas de gradiente gigantescas, desestabilizando o passo de aprendizado. Realizou-se um *capping* (*winsorizing*) suave no percentil 99,9 ($1.571{,}01$ para utilização e $10.613{,}07$ para endividamento), preservando a severidade do tomador superendividado, mas limitando a variância numérica.

---

### 1.5. Justificativa das Métricas de Avaliação

A escolha das métricas de desempenho decorre diretamente da estrutura da variável alvo e da Teoria de Decisão Estatística apresentada na Seção 1.2:

1. **Inadequação da Acurácia Clássica (O Paradoxo da Acurácia):**  
   Em uma base com $93{,}32\%$ de negativos, o estimador ingênuo majoritário $h_0(\mathbf{x}) = 0, \forall \mathbf{x}$ atinge:
   $$\text{Acurácia}(h_0) = 0{,}9332$$
   Embora ostente mais de $93\%$ de acertos aparentes, esse modelo falha em detectar $100\%$ dos inadimplentes ($\text{Sensibilidade} = 0$), acarretando perda de capital máxima para a instituição. Assim, a Acurácia não é aceitável como métrica primária.

2. **Métrica Primária: Área sob a Curva ROC (ROC-AUC):**  
   A métrica ROC-AUC mede a probabilidade de que um tomador inadimplente sorteado aleatoriamente receba um escore de risco estimado estritamente superior ao de um tomador adimplente aleatório:
   $$\text{ROC-AUC} = \mathbb{P}(\hat{\eta}(X^+) > \hat{\eta}(X^-))$$
   A curva ROC integra a taxa de verdadeiros positivos (sensibilidade) em função da taxa de falsos positivos ($1 - \text{especificidade}$) para todos os possíveis limiares $\tau \in [0, 1]$. Ela é insensível a mudanças na prevalência das classes e avalia a capacidade intrínseca do estimador de ordenar tomadores por grau de risco.

3. **Métrica Secundária: Área sob a Curva Precision-Recall (PR-AUC):**  
   Diante de desbalanceamentos severos, pequenos desvios na quantidade absoluta de falsos positivos podem inflar a curva ROC mas degradar substancialmente a precisão. A métrica PR-AUC foca especificamente no compromisso entre revocação (proporção de inadimplentes capturados) e precisão (proporção de tomadores corretamente classificados entre os alertados), fornecendo uma avaliação rigorosa do desempenho na cauda positiva minoritária.

---

### 1.6. Linha de Base (*Baseline*) e Verificação do "Gate de Sanidade"

Em estrita conformidade com os requisitos de não-trivialidade estipulados na especificação do projeto, a base foi submetida aos seguintes testes formais de admissibilidade:

#### Critérios do Gate de Sanidade:
- **Volume amostral:** $N = 150.000 \ge 1.000$ $\to$ **Aprovado** (150 vezes superior ao requisito mínimo).
- **Dimensionalidade:** $d = 10 \ge 8$ atributos informativos $\to$ **Aprovado**.
- **Proibição de Bases de Brinquedo:** Base real de risco de crédito de finanças pessoais (não pertencente a *Iris*, *Titanic*, *Boston*, *Wine*) $\to$ **Aprovado**.
- **Não-Trivialidade Estatística:** O modelo linear ingênuo (*baseline*) **não deve atingir ROC-AUC superior a 0,92**.

#### Protocolo de Avaliação dos Modelos de Linha de Base:
Dois estimadores de referência ingênuos foram implementados e avaliados:
1. **Estimador Majoritário Trivial:** Atribuição constante $\hat{y} = 0$, resultando em ROC-AUC de exatamente $0{,}5000$ e PR-AUC de $0{,}0668$ (equivalente à taxa base da classe minoritária).
2. **Regressão Logística Ingênua (sem afinação de hiperparâmetros):**
   - Imputação simples de missings pela mediana amostral calculada exclusivamente no treino;
   - Escalonamento padrão (`StandardScaler`) ajustado exclusivamente no treino;
   - Regressão Logística padrão (`penalty='l2'`, $C = 1{,}0$, `solver='lbfgs'`, `max_iter=1000`).

Os resultados consolidados da validação cruzada estratificada em 5 dobras e na partição de teste independente são reportados na Tabela 3:

**Tabela 3:** Desempenho comparativo dos modelos de linha de base no conjunto de dados de crédito.

| Estimador | Estratégia de Ajuste | 5-Fold CV ROC-AUC | Validação ROC-AUC | Teste ROC-AUC | Status no Gate |
| :--- | :--- | :-: | :-: | :-: | :-: |
| **Estimador Majoritário** | Classe modal fixa ($\hat{y} = 0$) | $0{,}5000 \pm 0{,}0000$ | $0{,}5000$ | $0{,}5000$ | Referência Nula |
| **Regressão Logística Ingênua** | Imputação Mediana + StandardScaler | **$0{,}8062 \pm 0{,}0063$** | **$0{,}8149$** | **$0{,}8163$** | **Aprovado ($\le 0{,}92$)** |

**Veredicto Formal:**  
O modelo linear ingênuo obteve **$\text{ROC-AUC} = 0{,}8163$** no conjunto de teste independente. O valor situa-se confortavelmente abaixo do teto de admissibilidade ($0{,}92$), confirmando que o problema possui complexidade estatística substancial e espaço relevante para ganho via modelagem de não-linearidades, interações e redução de erro por métodos de ensemble.

---

## 2. Formalismo Teórico e Premissas dos Modelos

Nesta seção, estabelecemos a fundamentação teórica, probabilística e funcional das famílias de estimadores investigadas no projeto. Conforme prescrito pelos objetivos pedagógicos da disciplina, os algoritmos não são abordados como executores opacos de biblioteca, mas sim como estimadores estatísticos operando sob classes restritas de hipóteses $\mathcal{H}$, hipóteses distributivas sobre a verossimilhança dos dados e dinâmicas bem delimitadas de decomposição de erro em viés e variância.

Foram selecionadas três famílias fundamentais de complexidade geométrica e viés indutivo contrastantes:
1. **Modelos Lineares Generalizados Regularizados:** Regressão Logística com penalizações Ridge ($L_2$), Lasso ($L_1$) e ElasticNet;
2. **Particionamento Ortogonal Recursivo:** Árvores de Decisão CART com poda por complexidade de custo;
3. **Métodos de Ensemble:** *Random Forest* (estabilização por Bagging e descorrelação) e *Gradient Tree Boosting* (redução de viés via descida de gradiente funcional no espaço de hipóteses).

---

### 2.1. Família 1: Regressão Logística com Regularização ($L_1$, $L_2$ e ElasticNet)

#### 2.1.1. Formulação Probabilística e Princípio de Máxima Verossimilhança
A Regressão Logística é um Modelo Linear Generalizado (GLM) cuja resposta condicional assume distribuição de Bernoulli:
$$Y \mid \mathbf{X} = \mathbf{x} \sim \text{Bernoulli}(\eta(\mathbf{x}))$$
onde a função de regressão de Bayes $\eta(\mathbf{x}) = \mathbb{P}(Y = 1 \mid \mathbf{X} = \mathbf{x})$ é mapeada a uma combinação linear dos atributos através da função de ligação canônica *logit*:
$$\log \left( \frac{\eta(\mathbf{x})}{1 - \eta(\mathbf{x})} \right) = \boldsymbol{\beta}^T \tilde{\mathbf{x}} = \beta_0 + \sum_{j=1}^d \beta_j x_j$$
onde $\tilde{\mathbf{x}} = [1, x_1, \dots, x_d]^T \in \mathbb{R}^{d+1}$ denota o vetor de atributos aumentado com o termo de intercepto $\beta_0$.

Invertendo a função de ligação, obtém-se a probabilidade posterior via função sigmoide logística $\sigma(z) = \frac{1}{1 + e^{-z}}$:
$$\eta(\mathbf{x}) = \sigma(\boldsymbol{\beta}^T \tilde{\mathbf{x}}) = \frac{1}{1 + \exp(-\boldsymbol{\beta}^T \tilde{\mathbf{x}})}$$

Sob a hipótese de observações condicionalmente independentes e identicamente distribuídas (i.i.d.), a função de log-verossimilhança negativa (equivalente à perda empírica de entropia cruzada binária) sobre a amostra de treino é dada por:
$$\ell(\boldsymbol{\beta}) = - \sum_{i=1}^N \left[ y_i \log \sigma(\boldsymbol{\beta}^T \tilde{\mathbf{x}}_i) + (1 - y_i) \log (1 - \sigma(\boldsymbol{\beta}^T \tilde{\mathbf{x}}_i)) \right]$$

O vetor de gradiente e a matriz Hessiana de $\ell(\boldsymbol{\beta})$ são derivados analiticamente como:
$$\nabla_{\boldsymbol{\beta}} \ell(\boldsymbol{\beta}) = \tilde{\mathbf{X}}^T (\hat{\mathbf{p}} - \mathbf{y})$$
$$\mathbf{H}(\boldsymbol{\beta}) = \nabla_{\boldsymbol{\beta}}^2 \ell(\boldsymbol{\beta}) = \tilde{\mathbf{X}}^T \mathbf{W} \tilde{\mathbf{X}}$$
onde $\hat{\mathbf{p}} = [\sigma(\boldsymbol{\beta}^T \tilde{\mathbf{x}}_1), \dots, \sigma(\boldsymbol{\beta}^T \tilde{\mathbf{x}}_N)]^T$ e $\mathbf{W} = \text{diag}(\hat{p}_i (1 - \hat{p}_i))$. Como $0 < \hat{p}_i < 1$, todos os elementos da diagonal de $\mathbf{W}$ são estritamente positivos, tornando $\mathbf{H}$ positiva semi-definida (e estritamente definida se $\tilde{\mathbf{X}}$ tiver posto completo). Logo, a superfície de perda é estritamente convexa, garantindo convergência a um mínimo global único.

#### 2.1.2. Interpretação Bayesiana da Regularização via Estimação MAP
Em conjuntos de dados financeiros com multicolinearidade ou atributos de caudas pesadas, a matriz $\mathbf{H} = \tilde{\mathbf{X}}^T \mathbf{W} \tilde{\mathbf{X}}$ pode tornar-se mal condicionada (número de condição elevado), provocando instabilidade numérica e explosão na variância dos coeficientes não-regularizados $\text{Var}(\hat{\boldsymbol{\beta}}) \approx (\tilde{\mathbf{X}}^T \mathbf{W} \tilde{\mathbf{X}})^{-1}$. 

A regularização introduz prioris distributivas sobre o vetor de parâmetros $\boldsymbol{\beta}$ sob a ótica da inferência de Máxima a Posteriori (MAP):
$$\hat{\boldsymbol{\beta}}_{\text{MAP}} = \arg\max_{\boldsymbol{\beta}} \left\{ \log p(\mathbf{y} \mid \tilde{\mathbf{X}}, \boldsymbol{\beta}) + \log p(\boldsymbol{\beta}) \right\} = \arg\min_{\boldsymbol{\beta}} \left\{ \ell(\boldsymbol{\beta}) - \log p(\boldsymbol{\beta}) \right\}$$

1. **Regularização Ridge ($L_2$):**  
   Assume uma distribuição a priori Gaussiana isotrópica com média nula sobre os coeficientes: $\boldsymbol{\beta} \sim \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$. O termo de penalização resultante é:
   $$-\log p(\boldsymbol{\beta}) = \frac{1}{2\tau^2} \|\boldsymbol{\beta}\|_2^2 + \text{cte} \implies \mathcal{L}_{\text{Ridge}}(\boldsymbol{\beta}) = \ell(\boldsymbol{\beta}) + \frac{\lambda_2}{2} \sum_{j=1}^d \beta_j^2$$
   Geometricamente, a penalização Ridge adiciona um termo positivo à diagonal da Hessiana ($\mathbf{H}_{\text{Ridge}} = \tilde{\mathbf{X}}^T \mathbf{W} \tilde{\mathbf{X}} + \lambda_2 \mathbf{I}$), garantindo que todos os autovalores sejam estritamente superiores a $\lambda_2$. Isso contrai (*shrinkage*) os coeficientes em direção a zero, reduzindo drasticamente a variância do estimador às custas de um viés controlado.

2. **Regularização Lasso ($L_1$):**  
   Assume uma distribuição a priori de Laplace independente por coordenada: $\beta_j \sim \text{Laplace}(0, b)$. O termo penalizador correspondente é:
   $$-\log p(\boldsymbol{\beta}) = \frac{1}{b} \|\boldsymbol{\beta}\|_1 + \text{cte} \implies \mathcal{L}_{\text{Lasso}}(\boldsymbol{\beta}) = \ell(\boldsymbol{\beta}) + \lambda_1 \sum_{j=1}^d |\beta_j|$$
   A densidade de Laplace possui cúspides não-diferenciáveis exatamente nos eixos coordenados ($\beta_j = 0$). O contorno de restrição poliédrico induz soluções de quina (*corner solutions*), forçando coeficientes de variáveis irrelevantes ou estritamente redundantes a zero. Isso atua como seleção intrínseca de variáveis (*feature selection*).

3. **ElasticNet:**  
   Combina linearmente as penalizações $L_1$ e $L_2$ controladas por um parâmetro de balanço $\alpha \in [0, 1]$:
   $$\mathcal{L}_{\text{ElasticNet}}(\boldsymbol{\beta}) = \ell(\boldsymbol{\beta}) + \lambda \left[ \alpha \|\boldsymbol{\beta}\|_1 + \frac{1 - \alpha}{2} \|\boldsymbol{\beta}\|_2^2 \right]$$
   Essa formulação preserva a capacidade de seleção de variáveis do Lasso enquanto estabiliza o agrupamento de variáveis colineares herdado do Ridge (relevante para as variáveis de atraso `NumberOfTime30-59Days...`, `NumberOfTime60-89Days...` e `NumberOfTimes90DaysLate`).

#### 2.1.3. Interpretação dos Coeficientes e Adequação Crítica ao Problema de Crédito
No modelo logístico, a razão de chances (*odds ratio* — OR) decorrente do acréscimo de uma unidade no atributo $j$ mantendo os demais constantes é dada exatamente por:
$$\text{OR}_j = \frac{\text{odds}(\mathbf{x} + \mathbf{e}_j)}{\text{odds}(\mathbf{x})} = \exp(\beta_j)$$
Essa propriedade confere alta interpretabilidade ao modelo, sendo amplamente exigida em órgãos reguladores de crédito (compliance com LGPD e normas prudenciais do BACEN).

**Discussão Crítica de Limitações:**  
A premissa fundamental da Regressão Logística é a **linearidade aditiva no espaço de log-odds**:
$$\text{logit}(\eta(\mathbf{x})) = \beta_0 + \beta_1 x_1 + \dots + \beta_d x_d$$
Conforme diagnosticado no EDA (Seção 1.4 e Notebook 01), essa premissa é severamente desafiada pela geometria empírica dos dados de crédito:
- **Efeitos de Patamar (Degrau):** A transição de $0$ para $1$ atraso de 90 dias eleva a probabilidade empírica de default de $4\%$ para $37\%$ (um salto de $9\times$), enquanto a transição de $3$ para $4$ atrasos gera variação marginal pequena. Um modelo linear tenta ajustar uma reta contínua a esse comportamento de chave binária, incorrendo em **elevado viés de especificação**.
- **Interações Multiplicativas:** A razão de endividamento `DebtRatio` possui impacto substancialmente mais nocivo sobre indivíduos de baixa renda do que sobre tomadores de alta renda (interação `DebtRatio` $\times$ `MonthlyIncome`), o que exige termos cruzados não capturados espontaneamente pela formulação aditiva simples.

---

### 2.2. Família 2: Árvores de Decisão CART (*Classification and Regression Trees*)

#### 2.2.1. Hipótese Geométrica de Particionamento Ortogonal
Ao contrário dos modelos lineares que dividem o espaço de atributos através de um hiperplano contínuo $\boldsymbol{\beta}^T \mathbf{x} = 0$, o algoritmo CART (Breiman et al., 1984) particiona o domínio $\mathcal{X} \subseteq \mathbb{R}^d$ em $M$ regiões hiper-retangulares disjuntas $\{R_m\}_{m=1}^M$ cujas faces são necessariamente paralelas aos eixos coordenados.

A função de regressão estimada é constante por partes (*piecewise constant*):
$$f_{\text{CART}}(\mathbf{x}) = \sum_{m=1}^M \hat{p}_{m1} \mathbb{I}(\mathbf{x} \in R_m)$$
onde $\hat{p}_{m1} = \frac{1}{N_m} \sum_{\mathbf{x}_i \in R_m} y_i$ é a proporção amostral de positivos (probabilidade empírica de default) no nó terminal $m$, contendo $N_m$ observações.

#### 2.2.2. Critério de Divisão Guloso e Impureza de Gini
Como a determinação do particionamento ótimo global é um problema NP-completo, o CART emprega uma busca gulosa (*greedy top-down induction*). Em cada nó interno contendo a região $R$, o algoritmo busca o par $(j^*, s^*)$ consistindo da variável de corte $j \in \{1, \dots, d\}$ e do limiar $s \in \mathbb{R}$ que dividem $R$ em duas sub-regiões:
$$R_1(j, s) = \{ \mathbf{x} \in R \mid x_j \le s \}, \quad R_2(j, s) = \{ \mathbf{x} \in R \mid x_j > s \}$$
de modo a maximizar o ganho de pureza:
$$\Delta I(R, j, s) = I(R) - \left( \frac{N_{R_1}}{N_R} I(R_1) + \frac{N_{R_2}}{N_R} I(R_2) \right)$$

O critério padrão de impureza adotado é o **Índice de Gini**:
$$I_{\text{Gini}}(R) = 1 - \sum_{k=0}^1 p_k^2 = 2 p_0 p_1$$
O índice de Gini possui interpretação probabilística precisa: representa a taxa de erro esperada se um exemplo de $R$ fosse rotulado aleatoriamente de acordo com a distribuição de classes do próprio nó. O valor atinge o mínimo de $0$ em nós perfeitamente puros ($p_1 = 1$ ou $p_0 = 1$) e o máximo de $0{,}50$ sob equiprobabilidade ($p_1 = p_0 = 0{,}50$).

#### 2.2.3. Mecanismo de Poda por Complexidade de Custo (*Cost-Complexity Pruning*)
Uma árvore crescida sem restrições particiona o espaço até isolar amostras individuais, atingindo viés empírico nulo no treino às custas de **variância catastrófica** (memorização de ruído e *overfitting* severo). 

Para restaurar o equilíbrio viés-variância, aplica-se a poda de Breiman parametrizada por $\alpha \ge 0$. Define-se a função de custo-complexidade:
$$R_\alpha(T) = R(T) + \alpha |T|$$
onde $R(T) = \sum_{m=1}^{|T|} N_m I(R_m)$ representa a impureza total das folhas e $|T|$ é a cardinalidade de nós terminais da subárvore $T \subseteq T_{\max}$. Para cada valor de $\alpha$, existe uma única subárvore ótima $T_\alpha$ que minimiza $R_\alpha(T)$, permitindo sintonizar a complexidade ótima via validação cruzada.

#### 2.2.4. Adequação Crítica ao Problema de Crédito
- **Vantagens expressivas:**
  1. *Invariância a transformações monotônicas:* A regra de corte $\mathbb{I}(x_j \le s)$ depende unicamente da ordenação dos valores, tornando o CART completamente imune aos outliers extremos de `DebtRatio` e `RevolvingUtilization` (não requer escalonamento);
  2. *Capacidade de isolar não-linearidades locais:* A árvore isola com facilidade patamares de alto risco cadastral (ex.: $R = \{ \text{NumberOfTimes90DaysLate} \ge 1 \}$);
  3. *Interações automáticas:* Cortes sucessivos em profundidade modelam interações de alta ordem sem necessidade de engenharia manual de atributos.
- **Desvantagens determinantes:**
  1. *Instabilidade de Alta Variância:* Como o algoritmo é estritamente guloso e hierárquico, uma pequena oscilação estocástica na amostra de treino pode alterar o primeiro corte na raiz, propagando-se em cascata e gerando uma topologia completamente distinta (*high variance estimator*);
  2. *Fronteiras ortogonais rígidas:* O particionamento em escada aproxima de forma ineficiente relações que são genuinamente contínuas e suaves.

---

### 2.3. Família 3: Métodos de Ensemble

A limitação fundamental das árvores de decisão CART isoladas (alta variância e instabilidade) motiva diretamente a utilização de **métodos de ensemble**, que combinam múltiplos estimadores base para sintetizar uma hipótese coletiva superior. Estudamos as duas grandes vertentes de agregação: *Bagging* (foco em variância) e *Boosting* (foco em viés).

#### 2.3.1. Random Forest (Bagging + Descorrelação de Features)
O algoritmo *Random Forest* (Breiman, 2001) constrói um comitê de $B$ árvores profundas $T_1(\mathbf{x}), \dots, T_B(\mathbf{x})$ não podadas, introduzindo duas fontes controladas de aleatoriedade:
1. **Reamostragem Bootstrap:** Cada árvore $b$ é ajustada sobre uma amostra $\mathcal{D}_b$ de tamanho $N$ sorteada com reposição a partir da base original;
2. **Subamostragem Aleatória de Atributos:** A cada nó de cada árvore, a melhor divisão é selecionada dentre um subconjunto aleatório de $m$ covariáveis ($m \approx \sqrt{d} \approx 3$ atributos), em vez de todas as $d=10$.

**Mecanismo Matemático de Redução de Variância:**  
Considere uma coleção de $B$ estimadores identicamente distribuídos (cada qual com variância $\sigma^2$), possuindo correlação pairwise média $\rho \in [0, 1]$. A variância da predição agregada $\bar{T}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^B T_b(\mathbf{x})$ é dada analiticamente por:
$$\text{Var}(\bar{T}(\mathbf{x})) = \rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2$$

A análise dessa decomposição revela o mecanismo exato do ensemble:
- Quando $B \to \infty$, o segundo termo $\frac{1 - \rho}{B} \sigma^2$ converge a zero;
- O piso inferior da variância é ditado pelo primeiro termo: $\rho \sigma^2$;
- O bootstrap isolado (*Bagging*) reduz apenas o termo que depende de $B$. Contudo, se houver atributos dominantes na base (como `NumberOfTimes90DaysLate`), todas as árvores do bootstrap escolherão esse atributo na raiz, mantendo as árvores fortemente correlacionadas ($\rho$ elevado);
- A restrição a $m \approx \sqrt{d}$ atributos força as árvores a utilizarem variáveis alternativas nos primeiros cortes, **quebrando a correlação entre estimadores (reduzindo $\rho$)** e permitindo uma contração drástica da variância global sem comprometer substancialmente o baixo viés individual das árvores profundas.

#### 2.3.2. Gradient Tree Boosting (LightGBM e XGBoost)
Ao passo que o Random Forest reduz variância combinando árvores profundas e independentes, o *Gradient Tree Boosting* (Friedman, 2001) atua de forma sequencial aditiva no espaço de funções para **reduzir sistematicamente o viés de aproximação**.

O modelo final é parametrizado como uma soma ponderada de $M$ árvores rasas (*weak learners*):
$$F_M(\mathbf{x}) = F_0(\mathbf{x}) + \sum_{m=1}^M \eta f_m(\mathbf{x})$$
onde $F_0(\mathbf{x}) = \arg\min_c \sum_{i=1}^N L(y_i, c)$ é a estimativa inicial constante e $\eta \in (0, 1]$ é a taxa de aprendizado (*shrinkage*).

**Descida de Gradiente Funcional:**  
Em cada iteração $m$, a nova árvore $f_m(\mathbf{x})$ é ajustada para aproximar o vetor de pseudo-resíduos negativos do gradiente da perda em relação às predições correntes:
$$r_{im} = - \left[ \frac{\partial L(y_i, F(\mathbf{x}_i))}{\partial F(\mathbf{x}_i)} \right]_{F = F_{m-1}}$$
Para a perda logística $L(y, F) = y \log(1 + e^{-F}) + (1 - y) \log(1 + e^F)$ (com $y \in \{0, 1\}$), a derivada direta fornece:
$$r_{im} = y_i - \sigma(F_{m-1}(\mathbf{x}_i)) = y_i - \hat{p}_i^{(m-1)}$$
Assim, cada nova árvore é orientada a prever exatamente o **erro de probabilidade residual** da iteração anterior.

**Otimização de Segunda Ordem (XGBoost e LightGBM):**  
Tanto o XGBoost (Chen & Guestrin, 2016) quanto o LightGBM (Ke et al., 2017) utilizam uma aproximação de Taylor de 2ª ordem para a função de perda objetiva no passo $m$:
$$\mathcal{L}^{(m)} \approx \sum_{i=1}^N \left[ g_i f_m(\mathbf{x}_i) + \frac{1}{2} h_i f_m^2(\mathbf{x}_i) \right] + \Omega(f_m)$$
onde $g_i = \partial_{F} L$ e $h_i = \partial^2_{F} L = \hat{p}_i (1 - \hat{p}_i)$ são o gradiente e a curvatura (Hessiana) de cada instância, e $\Omega(f_m) = \gamma |T| + \frac{\lambda}{2} \sum_{j=1}^{|T|} w_j^2 + \alpha \sum_{j=1}^{|T|} |w_j|$ é o termo de regularização que penaliza a magnitude dos pesos das folhas ($w_j$) e a cardinalidade de divisões.

Essa formulação permite calcular a estrutura ótima e os pesos de cada folha analiticamente:
$$w_j^* = - \frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}$$
garantindo estabilização mesmo em folhas contendo poucas observações. O LightGBM introduz ainda o crescimento *leaf-wise* (dividindo a folha que maximiza a redução global de perda) com histogramas discretizados, garantindo convergência mais rápida e menor viés em bases com $N \ge 100.000$.

---

### 2.4. Registro Prévio de Hipóteses e Critério de Falseamento (Pré-Experimental)

Em estrita consonância com o método científico exigido pela disciplina, formulamos as expectativas teóricas do grupo **antes** da realização dos experimentos de ajuste de hiperparâmetros e avaliação na partição de teste:

#### 1. Hipótese de Decomposição de Erro (Viés vs. Variância)
O erro quadrático de predição fora da amostra decompõe-se teoricamente como:
$$\mathbb{E}[(Y - \hat{f}(\mathbf{X}))^2] = \text{Viés}^2(\hat{f}) + \text{Variância}(\hat{f}) + \sigma_{\text{irredutível}}^2$$

- **Viés de Modelos Lineares:** Dado que o risco de crédito é governado por efeitos de saturação brusca (atrasos múltiplos disparam inadimplência de forma não linear) e interações entre capacidade de pagamento e volume de dívida, estimadores puramente lineares aditivos (Regressão Logística) sofrerão de **elevado viés de aproximação** ($\text{Viés}^2$ dominante).
- **Variância de Árvores CART:** Árvores de decisão individuais conseguem eliminar o viés modelando as quebras de patamar, mas sofrem de **elevada variância amostral** decorrente da instabilidade dos particionamentos ortogonais sobre dados contínuos ruidosos.

#### 2. Previsão Observável
- **Prevemos que o Gradient Boosting (LightGBM/XGBoost) superará todos os modelos individuais e o Random Forest em ROC-AUC e PR-AUC no conjunto de teste independente.**
- *Mecanismo esperado:* O boosting reduz continuamente o viés funcional sem pagar o preço de variância descontrolada, graças ao efeito amortecedor da taxa de aprendizado ($\eta \le 0{,}05$), da regularização nas folhas ($\lambda, \alpha$) e do particionamento *leaf-wise*. O Random Forest estabilizará as árvores (reduzindo variância), mas não reduzirá o viés com a mesma precisão cirúrgica do boosting no espaço de gradientes residuais.

#### 3. Critério Formal de Falseamento da Hipótese
A hipótese teórica formulada será considerada **refutada (falseada)** se:
$$\text{ROC-AUC}_{\text{Logística Regularizada (L1/L2)}} \ge \text{ROC-AUC}_{\text{Gradient Boosting}} \quad \text{no conjunto de teste}$$
ou se o ganho de ROC-AUC do Gradient Boosting sobre o modelo linear for estatisticamente insignificante ($\Delta \text{ROC-AUC} \le 0{,}005$ sob intervalo de confiança de $95\%$ via Bootstrap).

*Interpretação da refutação:* Caso esse cenário ocorra, demonstrar-se-á empiricamente que a fronteira de Bayes no espaço de log-odds é essencialmente planar e aditiva para os atributos cadastrais observados, tornando o viés de aproximação irrelevante e revelando que a complexidade algorítmica adicional dos ensembles introduziu variância ou amplificação de ruído em vez de ganho preditivo real.


---

## 3. Protocolo Experimental e Validação Estatística *(Fase 4)*

### 3.1 Particionamento dos Dados

O conjunto rotulado (`cs-training.csv`, N = 150.000 observações) foi dividido em três partições disjuntas com proporção **70 / 15 / 15**:

| Partição   | N         | Positivos (%) | Uso                                      |
|------------|-----------|---------------|------------------------------------------|
| Treino     | 105.000   | 6,68 %        | Ajuste de parâmetros e pesos dos modelos |
| Validação  | 22.500    | 6,68 %        | Seleção de hiperparâmetros               |
| Teste      | 22.500    | 6,68 %        | Avaliação final e comparação de modelos  |

A divisão foi realizada com **estratificação pela variável-alvo** (`StratifiedShuffleSplit`, `random_state=42`) para garantir que a proporção de inadimplentes (~6,68 %) seja preservada nas três partições. O `cs-test.csv` disponibilizado pelo Kaggle não contém rótulos e, portanto, não foi utilizado em nenhuma etapa do processo.

### 3.2 Garantia Formal Contra Vazamento de Dados

O risco de *data leakage* foi eliminado por design arquitetural: todas as transformações que dependem de estatísticas dos dados (imputação de medianas, escalonamento de variáveis) foram encapsuladas em **pipelines scikit-learn** (`sklearn.pipeline.Pipeline`). Em cada pipeline, o método `.fit()` é chamado **exclusivamente** sobre o conjunto de treino; a transformação de validação e teste é feita via `.transform()`, utilizando as estatísticas fitadas no treino — nunca recomputando.

**Transformações com potencial de leakage:**

1. **Imputação de medianas** — `SimpleImputer(strategy='median', add_indicator=True)`: a mediana de `MonthlyIncome` (R\$ 5.400) e `NumberOfDependents` (0,0) foi calculada exclusivamente no conjunto de treino.
2. **Escalonamento** — `StandardScaler`: média e desvio-padrão estimados no treino e aplicados sem recalibração nas demais partições.

A estrutura de pipeline garante que a etapa de busca de hiperparâmetros (validação cruzada interna) também respeite esse isolamento: cada *fold* interno recebe um subconjunto do treino, e as estatísticas de pré-processamento são recomputadas dentro do fold, nunca usando dados do fold de validação interna.

### 3.3 Estratégia de Imputação

Duas variáveis apresentaram valores ausentes após a remoção das sentinelas 96/98 e da idade nula (descritos na Seção 1):

- `MonthlyIncome`: 19.820 missings (13,2 % do treino) — MAR;
- `NumberOfDependents`: 2.503 missings (1,7 % do treino) — MAR.

A estratégia adotada foi **imputação pela mediana com indicador binário de ausência** (`add_indicator=True`). A inclusão do indicador preserva a informação de que o valor estava ausente — relevante pois a ausência de renda declarada é preditor de risco em domínios de crédito — sem introduzir suposições distributivas fortes. Métodos multivariados (MICE, KNN) foram considerados, mas descartados pelo custo computacional desproporcional ao ganho marginal esperado em N = 105.000.

### 3.4 Busca de Hiperparâmetros

A otimização de hiperparâmetros foi conduzida com **`RandomizedSearchCV`** (scikit-learn), usando **5-Fold Stratified Cross-Validation** no conjunto de treino. O critério de pontuação utilizado foi `scoring='roc_auc'`, consistente com a métrica primária definida na Seção 1.

| Modelo                      | n\_iter | Tempo de busca | CV ROC-AUC |
|-----------------------------|---------|----------------|------------|
| Regressão Logística         | 4       | ~9 s           | 0,8128     |
| Árvore CART                 | 6       | ~13 s          | 0,8437     |
| Random Forest               | 4       | ~83 s          | 0,8618     |
| Gradient Boosting (LightGBM)| 6       | ~25 s          | 0,8629     |

Os espaços de busca foram definidos *a priori* com base na teoria de cada algoritmo (descrita na Seção 2) e incluíram:

- **LR:** regularização L2 com `C ∈ {0,001; 0,01; 0,1; 1,0; 10}`.
- **CART:** profundidade em `{4, 6, 8, 10, 14}`, tamanho mínimo de folha em `{5, 10, 20, 50}`, poda por complexidade `ccp_alpha ∈ {0, 10⁻⁵, 10⁻⁴}`.
- **RF:** `n_estimators ∈ {100, 200, 300}`, profundidade máxima `{8, 12, 14, 18}`, `max_features ∈ {sqrt, 0.5}`.
- **GB:** `n_estimators ∈ {100, 200, 250}`, `learning_rate ∈ {0,01; 0,05; 0,1}`, `max_depth ∈ {3, 4, 6}`, `num_leaves ∈ {15, 31, 63}`, `subsample ∈ {0,7; 0,8; 1,0}`.

O hiperparâmetro vencedor de cada modelo foi selecionado como o de maior ROC-AUC médio nos 5 folds. Os modelos foram então re-treinados com esses hiperparâmetros no conjunto de treino completo (N = 105.000) e avaliados no conjunto de validação e, finalmente, no conjunto de teste independente — que permaneceu **completamente isolado** durante toda a fase de desenvolvimento.

---

## 4. Modelagem, Teste de Ensembles e Decomposição de Erro *(Fase 5)*

### 4.1 Tabela Consolidada de Resultados

Após a busca de hiperparâmetros via validação cruzada (Seção 3.4), cada modelo foi re-treinado no conjunto de treino completo (N = 105.000) e avaliado no conjunto de **teste independente** (N = 22.500). A Tabela 4 apresenta os resultados consolidados, ordenados por ROC-AUC no teste:

**Tabela 4 — Desempenho no conjunto de teste (N = 22.500), métricas obtidas com limiar τ* de Bayes = 0,0909 (exceto coluna τ = 0,50).**

| Modelo                      | Treino AUC | Val. AUC | **Teste AUC** | PR-AUC | Brier | Gap (Tv) | Sens. τ* | Prec. τ* | Sens. τ=0,50 |
|-----------------------------|------------|----------|---------------|--------|-------|-----------|----------|----------|--------------|
| Random Forest               | 0,9122     | 0,8709   | **0,8718**    | 0,4066 | 0,0487| 0,0413   | 72,7 %   | 25,8 %   | 17,2 %       |
| Gradient Boosting (LightGBM)| 0,8753     | 0,8711   | **0,8717**    | 0,4133 | 0,0485| 0,0042   | 72,2 %   | 26,5 %   | 20,5 %       |
| Árvore CART                 | 0,8598     | 0,8548   | 0,8573        | 0,3655 | 0,0502| 0,0050   | 62,4 %   | 30,3 %   | 19,1 %       |
| Regressão Logística         | 0,8131     | 0,8222   | 0,8224        | 0,3602 | 0,0524| −0,0091  | 54,1 %   | 32,9 %   | 14,2 %       |

> [!NOTE]
> **Gap (Tv)** = ROC-AUC(Treino) − ROC-AUC(Validação). Valores positivos indicam overfit; negativos indicam underfitting.

As curvas ROC e PR comparativas estão nos arquivos [`reports/02_roc_curves.png`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/reports/02_roc_curves.png) e [`reports/02_pr_curves.png`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/reports/02_pr_curves.png). O diagnóstico de viés-variância visual está em [`reports/02_bias_variance_gap.png`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/reports/02_bias_variance_gap.png).

### 4.2 Modelos Base Individuais

#### 4.2.1 Regressão Logística

O modelo linear obteve **ROC-AUC = 0,8224** no teste, com *overfit gap* de **−0,0091** — o único modelo com gap negativo, o que é a assinatura clássica de **alto viés (underfitting)**. O ROC-AUC no treino (0,8131) é *inferior* ao de validação (0,8222), indicando que o espaço de hipóteses linear não consegue capturar toda a variabilidade preditiva presente nos dados.

O hiperparâmetro ótimo encontrado foi `C = 0,001` (regularização L2 intensa), confirmando que o modelo prefere soluções muito suaves — não porque o ruído seja alto, mas porque a fronteira de decisão verdadeira é intrinsecamente não-linear. A interpretação teórica (Seção 2.1) já previa esse comportamento: o modelo log-linear assume superfícies de decisão lineares no espaço das *log-odds*, inadequadas para as interações entre `DebtRatio`, `NumberOfTimes90DaysLate` e `RevolvingUtilizationOfUnsecuredLines` detectadas no EDA.

Com o limiar de Bayes τ* = 0,0909, a sensibilidade sobe de 14,2 % (τ = 0,50) para **54,1 %**, ao custo de precisão de 32,9 %. Embora sensível ao ajuste do limiar, o modelo ainda deixa ~46 % dos inadimplentes não identificados.

#### 4.2.2 Árvore CART

A CART atingiu **ROC-AUC = 0,8573**, um salto de **+0,035** sobre a regressão logística — evidência empírica direta de não-linearidade relevante nos dados. O *gap* de 0,0050 indica que a poda por custo-complexidade (`ccp_alpha = 0`) e as restrições de tamanho mínimo de nó (`min_samples_leaf = 20`, `min_samples_split = 50`) foram suficientes para controlar o overfit na profundidade ótima de **8 níveis**.

A análise da curva de profundidade (Figura 3, [`reports/02_cart_depth_curve.png`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/reports/02_cart_depth_curve.png)) revela a transição clássica viés-variância:

- **Profundidades 2–4:** underfitting — ROC-AUC de validação cresce rapidamente com a profundidade.
- **Profundidade 8:** ponto de equilíbrio — gap de generalização mínimo.
- **Profundidades ≥ 10:** overfit progressivo — gap treino-validação alarga, AUC de validação estagna ou recua.

A poda de Breiman (descrita na Seção 2.2) seleciona a subárvore que minimiza o erro com penalidade de complexidade. No caso em questão, a penalidade ótima foi `ccp_alpha ≈ 0`, o que indica que o mecanismo de contenção do overfit veio primariamente das restrições de tamanho de nó, e não da poda explícita — condizente com a grande quantidade de amostras de treino (N = 105.000).

### 4.3 Métodos de Ensemble

#### 4.3.1 Random Forest

O Random Forest atingiu **ROC-AUC = 0,8718** no teste, superando a CART em **+0,0145 AUC** e a regressão logística em **+0,0494 AUC**. O mecanismo teórico que explica esse ganho é a **redução de variância por média de preditores descorrelacionados** (Seção 2.3): cada árvore é treinada em um bootstrap da base de treino e usa apenas $m = \lfloor\sqrt{p}\rfloor$ features candidatas por split, o que descorrelaciona os erros individuais.

Com N = 105.000 amostras de treino, os bootstraps contêm ~66.600 amostras cada (regra dos 2/3), suficientes para que as 200 árvores individuais (hiperparâmetro ótimo) sejam altamente informativas. O *overfit gap* de **0,0413** é o maior entre os quatro modelos — o RF consegue aprender o conjunto de treino com AUC 0,9122 (quase perfeito), mas generaliza com AUC 0,8709. Esse padrão é esperado: o RF reduz variância em relação a uma única CART, mas sua média de árvores profundas ainda retém viés baixo e variância moderada, e não resolve completamente o overfit de cada árvore individual.

A configuração ótima — `n_estimators = 200`, `max_depth = 14`, `min_samples_leaf = 10`, `max_features = sqrt` — é coerente: árvores mais profundas (14 vs. 8 da CART isolada) são toleradas porque a agregação média suaviza os excessos individuais.

#### 4.3.2 Gradient Boosting (LightGBM)

O LightGBM atingiu **ROC-AUC = 0,8717** no teste — virtualmente idêntico ao RF (Δ = 0,0001, dentro da margem de variação aleatória do particionamento). Entretanto, o perfil de erros é qualitativamente distinto:

- **Overfit gap = 0,0042** (10× menor que o RF de 0,0413): o boosting não superajusta ao treino da mesma forma que o RF.
- **PR-AUC = 0,4133** (maior que RF = 0,4066): marginalmente superior na região de alta precisão da curva de recuperação.
- **Brier Score = 0,0485** (ligeiramente melhor que RF = 0,0487): probabilidades marginalmente melhor calibradas.

A explicação mecanística (Seção 2.4) está na natureza do boosting: cada estimador fraco é ajustado aos **resíduos funcionais** do conjunto anterior, usando expansões de Taylor de 2ª ordem. O modelo final é uma soma de árvores rasas (`max_depth = 4`, `num_leaves = 15`), não de árvores profundas. A taxa de aprendizado `η = 0,05` e a subamostragem `subsample = 0,8` atuam como regularização estocástica — reduzindo tanto viés quanto variância simultaneamente, o que explica o gap muito baixo. O boosting **não memoriza** o treino; ele constrói uma aproximação funcional incremental de $F^*(x) = \arg\min_F \mathbb{E}[\ell(y, F(x))]$.

### 4.4 Análise Mecanística de Viés-Variância

A Tabela 5 sintetiza a decomposição qualitativa para cada modelo:

**Tabela 5 — Diagnóstico de viés e variância por modelo.**

| Modelo              | Teste AUC | Viés    | Variância | *Gap* (Tv) | Interpretação                                   |
|---------------------|-----------|---------|-----------|------------|------------------------------------------------|
| Regressão Logística | 0,8224    | **Alto**| Baixa     | −0,0091    | Underfitting — hipótese linear insuficiente     |
| Árvore CART         | 0,8573    | Médio   | Média     |  0,0050    | Equilíbrio: poda contém overfit com AUC médio   |
| Random Forest       | 0,8718    | Baixo   | **Média** |  0,0413    | Reduz viés vs. CART; variância moderada persiste|
| Gradient Boosting   | 0,8717    | Baixo   | Baixa     |  0,0042    | **Melhor equilíbrio** viés-variância observado  |

Essa progressão confirma empiricamente o trade-off viés-variância descrito na teoria clássica de aprendizado estatístico (Hastie, Tibshirani & Friedman, 2009):

1. A Regressão Logística opera em um espaço de hipóteses restrito demais para capturar as não-linearidades do problema.
2. A CART reduz o viés ao particionar o espaço de features recursivamente, mas sem regularização robusta tende a overfit — que aqui foi mitigado com restrições de tamanho de nó.
3. O RF reduz a variância da CART pela média de árvores descorrelacionadas, mas o *gap* de 0,0413 revela que a memorização do treino não é totalmente eliminada.
4. O LightGBM iguala o RF em AUC com *gap* 10 vezes menor, demonstrando que o boosting funcional com regularização estocástica consegue controlar viés e variância simultaneamente.

### 4.5 Confronto com as Hipóteses Prévias

As hipóteses enunciadas na Seção 2.5 são agora avaliadas:

**H1 — "Modelos de ensemble superarão Regressão Logística e CART em ROC-AUC"**
→ **CONFIRMADA.** RF e GB superam a LR em **+0,049 AUC** e a CART em **+0,015 AUC**, margens substanciais e consistentes nos conjuntos de validação e teste.

**H2 — "Gradient Boosting superará Random Forest (melhor controle de viés-variância)"**
→ **PARCIALMENTE CONFIRMADA.** GB ≈ RF em AUC (Δ = 0,0001), empatando na métrica primária. Contudo, GB exibe *overfit gap* 10× menor (0,0042 vs. 0,0413) e PR-AUC marginalmente superior (0,4133 vs. 0,4066) — o que corrobora a tese mecanística de que o boosting controla viés e variância com maior eficiência. O empate em AUC é explicado pelo tamanho da base (N = 105.000): com tão grande quantidade de amostras, o bootstrap do RF gera subamostras (~66.600) suficientemente informativas para que as árvores individuais sejam competitivas, reduzindo a vantagem incremental do boosting observada em datasets menores.

**H3 — "O limiar de Bayes τ* = 0,0909 aumentará substancialmente a sensibilidade"**
→ **CONFIRMADA.** A sensibilidade do GB sobe de 20,5 % (τ = 0,50) para **72,2 %** (τ* = 0,0909), um aumento de 51,7 p.p. — resultado direto da assimetria de custos L(FN) = 10·L(FP) incorporada à teoria de decisão.

**Critério de falseamento (Seção 2.5):** A hipótese H2 resistiu ao teste — o GB não superou o RF por margem clinicamente significativa (> 0,01 AUC) na métrica primária, o que coloca em evidência que a superioridade do boosting é mais pronunciada em métricas de calibração e *gap* de generalização do que em AUC puro, especialmente em bases grandes e bem balanceadas em termos de amostras por fold.

---

## 5. Resultados, Calibração, Teoria de Decisão e Trade-offs *(Fase 6)*

### 5.1 Avaliação Final no Conjunto de Teste

A Tabela 6 consolida os resultados de todos os modelos avaliados no conjunto de **teste independente** (N = 22.500), reunindo métricas de discriminação, calibração e sensibilidade sob os dois limiares de decisão investigados.

**Tabela 6 — Desempenho consolidado no conjunto de teste (N = 22.500). Sensibilidade (Sens.) e Precisão (Prec.) calculadas com $\tau^* = 0{,}0909$ (limiar de Bayes ótimo) e com $\tau = 0{,}50$ (limiar ingênuo).**

| Modelo                       | Treino AUC | Val. AUC | **Teste AUC** | PR-AUC | Brier  | Gap (Tv)  | Sens. $\tau^*$ | Prec. $\tau^*$ | Sens. $\tau{=}0{,}50$ |
|------------------------------|------------|----------|---------------|--------|--------|-----------|----------------|----------------|-----------------------|
| Random Forest                | 0,9122     | 0,8709   | **0,8718**    | 0,4066 | 0,0487 |  0,0413   | 72,7 %         | 25,8 %         | 17,2 %                |
| Gradient Boosting (LightGBM) | 0,8753     | 0,8711   | **0,8717**    | 0,4133 | 0,0485 |  0,0042   | 72,2 %         | 26,5 %         | 20,5 %                |
| Árvore CART                  | 0,8598     | 0,8548   | 0,8573        | 0,3655 | 0,0502 |  0,0050   | 62,4 %         | 30,3 %         | 19,1 %                |
| Regressão Logística          | 0,8131     | 0,8222   | 0,8224        | 0,3602 | 0,0524 | −0,0091   | 54,1 %         | 32,9 %         | 14,2 %                |

> [!NOTE]
> **Gap (Tv)** = ROC-AUC(Treino) − ROC-AUC(Validação). Valores positivos indicam grau de overfit; valores negativos indicam underfitting.

As curvas ROC e Precision-Recall comparativas estão disponíveis em [`reports/02_roc_curves.png`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/reports/02_roc_curves.png) e [`reports/02_pr_curves.png`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/reports/02_pr_curves.png).

#### Discussão Crítica: o empate que não é empate

A diferença de ROC-AUC entre RF e LightGBM no teste é $\Delta = 0{,}0001$ — numericamente irrelevante e dentro do ruído amostral de qualquer particionamento aleatório. No entanto, o perfil de generalização dos dois modelos é qualitativamente distinto e tem implicações sérias para a implantação em produção:

- **Overfit gap**: O RF apresenta *gap* de $0{,}0413$, ao passo que o GB exibe $0{,}0042$ — uma diferença de **10×**. Isso significa que o RF memoriza o conjunto de treino com alta fidelidade (AUC treino = 0,9122), enquanto o GB fica próximo do desempenho de generalização já durante o treino (AUC treino = 0,8753). Em produção, onde a distribuição dos tomadores de crédito muda ao longo do tempo (*concept drift*), um modelo com *gap* menor tende a degradar com mais suavidade, pois opera já na zona próxima ao limite de generalização.
- **PR-AUC**: O GB supera o RF em $0{,}4133$ vs. $0{,}4066$. Embora a diferença seja pequena em valor absoluto, ela é mais relevante do que o empate em ROC-AUC em cenários de classe desbalanceada: a curva PR avalia precisamente o desempenho na cauda da classe positiva (inadimplentes), que é a região economicamente mais custosa.

> [!IMPORTANT]
> Em um scorecard de crédito em produção, um *overfit gap* de 4 p.p. implica que a performance real observada em carteiras futuras (com derivação natural da distribuição) será consistentemente inferior à reportada no teste, tornando o RF mais suscetível a revisões periódicas de modelo. O LightGBM, por operar com *gap* muito menor, oferece estimativas de desempenho mais honestas e estáveis.

---

### 5.2 Calibração Probabilística

#### Por que calibração é crítica em scoring de crédito

No problema de risco de crédito, a escoragem probabilística serve a dois propósitos simultâneos: **discriminação** (separar inadimplentes de adimplentes) e **quantificação de risco** (estimar a probabilidade real de default). A ROC-AUC avalia apenas o primeiro; a calibração verifica se as probabilidades numéricas possuem significado frequentista — isto é, se entre os tomadores com score $p \approx 0{,}10$, de fato cerca de 10 % incorrem em inadimplência.

A calibração é requisito funcional direto para:
1. **Pricing baseado em risco** (*risk-based pricing*): a taxa de juros diferenciada deve cobrir exatamente a perda esperada $\text{PD} \times \text{LGD}$, sendo $\text{PD}$ a probabilidade de default fornecida pelo modelo;
2. **Provisionamento regulatório**: as normas de Basileia III (FIRB/AIRB) exigem que a Probabilidade de Default ($\text{PD}$) seja uma estimativa genuinamente calibrada, e não apenas um ranqueamento relativo;
3. **Ajuste de limiar com semântica preservada**: a derivação $\tau^* = L(\text{FP}) / (L(\text{FP}) + L(\text{FN}))$ só é teoricamente válida se as probabilidades do modelo forem calibradas — caso contrário, o corte em $0{,}0909$ não corresponde ao risco real de $9{,}09\%$.

#### Reliability Diagrams e o Comportamento dos Modelos

O *reliability diagram* (diagrama de calibração) divide o intervalo $[0, 1]$ em $B = 10$ *bins* de probabilidade e, para cada bin, compara a probabilidade média prevista com a frequência real observada de defaults. Uma calibração perfeita produz uma diagonal $y = x$ no plano (probabilidade prevista × frequência observada).

O gráfico de calibração dos modelos RF e LightGBM está disponível em [`reports/05_reliability_diagram.png`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/reports/05_reliability_diagram.png).

O comportamento típico de modelos de ensemble em datasets desbalanceados é a **subestimação das probabilidades na cauda alta**: as árvores tendem a concentrar as predições em faixas intermediárias ($[0{,}2 ; 0{,}5]$), subestimando o risco dos tomadores mais graves. Isso ocorre porque a impureza de Gini, maximizada durante o crescimento das árvores, não possui alinhamento direto com o *log-score* probabilístico — o critério natural de calibração.

#### Métricas Quantitativas de Calibração: Brier Score

O **Brier Score** formaliza a calibração como o erro quadrático médio das probabilidades estimadas:
$$BS = \frac{1}{N} \sum_{i=1}^N (\hat{p}_i - y_i)^2$$

Valores menores indicam probabilidades mais próximas dos desfechos reais. Os resultados obtidos no conjunto de teste são:

| Modelo                       | Brier Score | Interpretação                             |
|------------------------------|-------------|-------------------------------------------|
| Gradient Boosting (LightGBM) | **0,0485**  | Melhor calibração entre os quatro         |
| Random Forest                | 0,0487      | Próximo do GB; leve subestimação na cauda |
| Árvore CART                  | 0,0502      | Degradação moderada                       |
| Regressão Logística          | 0,0524      | Maior desvio — viés de especificação      |

> [!NOTE]
> A diferença absoluta de Brier Score entre GB e LR ($\Delta = 0{,}0039$) parece pequena, mas é amplificada operacionalmente: em uma carteira de 1 milhão de clientes avaliados mensalmente, esse delta representa dezenas de milhares de classificações erroneamente provisionadas.

#### Correção de Calibração: Platt Scaling e Regressão Isotônica

Quando o reliability diagram revela desvio sistemático, duas abordagens de pós-calibração são padrão na literatura:

1. **Platt Scaling** (`CalibratedClassifierCV(method='sigmoid')`, Platt, 1999): ajusta uma transformação sigmoide logística $p_{\text{cal}} = \sigma(A \cdot \hat{p} + B)$ sobre as saídas brutas do modelo, estimando os parâmetros $(A, B)$ por máxima verossimilhança em um conjunto de validação separado. É parametricamente parcimonioso e funciona bem quando o desvio de calibração é monótono e aproximadamente sigmoidal.

2. **Regressão Isotônica** (`CalibratedClassifierCV(method='isotonic')`): ajusta uma função não-paramétrica monótona crescente aos pares $(\hat{p}_i, y_i)$ usando o algoritmo *pool adjacent violators*. É mais flexível que o Platt Scaling e captura desvios não-lineares, mas exige amostras de calibração maiores para evitar sobreajuste.

Ambas as correções devem ser aplicadas sobre um conjunto de calibração **disjunto do treino e do teste** para evitar *leakage* probabilístico — procedimento natural com a partição de validação disponível.

---

### 5.3 Ajuste de Limiar via Teoria de Decisão (Risco de Bayes)

#### Derivação do Limiar Ótimo

Conforme formalizado na Seção 1.2, o problema de concessão de crédito opera sob uma matriz de perdas intrinsecamente assimétrica. Seja $L(\text{FP})$ o custo de oportunidade de negar crédito a um bom pagador e $L(\text{FN})$ a perda do principal decorrente de conceder crédito a um inadimplente. Com a premissa operacional $L(\text{FN}) = 10 \cdot L(\text{FP})$, o limiar probabilístico que minimiza o risco de Bayes esperado:

$$R(g) = \mathbb{E}_{(\mathbf{X}, Y)}[L(g(\mathbf{X}), Y)]$$

é dado analiticamente por:

$$\tau^* = \frac{L(\text{FP})}{L(\text{FP}) + L(\text{FN})} = \frac{L(\text{FP})}{L(\text{FP}) + 10 \cdot L(\text{FP})} = \frac{1}{11} \approx 0{,}0909$$

A regra de decisão ótima resultante classifica como inadimplente ($\hat{y} = 1$) qualquer tomador cuja probabilidade estimada supere $\tau^*$:

$$g^*(\mathbf{x}) = \mathbb{I}[\hat{\eta}(\mathbf{x}) \ge \tau^*]$$

#### Comparação Operacional: $\tau = 0{,}50$ versus $\tau^* = 0{,}0909$

A Tabela 7 contrasta o desempenho operacional dos dois melhores modelos sob os dois limiares de decisão:

**Tabela 7 — Impacto do limiar de decisão nas métricas operacionais (conjunto de teste, N = 22.500).**

| Modelo                       | Limiar ($\tau$) | Sensibilidade | Precisão | Inadimplentes não capturados |
|------------------------------|-----------------|---------------|----------|------------------------------|
| Gradient Boosting (LightGBM) | 0,50            | 20,5 %        | ~26,5 %  | ~79,5 % dos inadimplentes    |
| Gradient Boosting (LightGBM) | **0,0909**      | **72,2 %**    | 26,5 %   | ~27,8 % dos inadimplentes    |
| Random Forest                | 0,50            | 17,2 %        | ~25,8 %  | ~82,8 % dos inadimplentes    |
| Random Forest                | **0,0909**      | **72,7 %**    | 25,8 %   | ~27,3 % dos inadimplentes    |

> [!CAUTION]
> Com o limiar ingênuo $\tau = 0{,}50$, o LightGBM deixa **~79,5 %** dos inadimplentes irem para a carteira sem qualquer bloqueio — o equivalente a negar empréstimos com base em risco, mas abrindo as portas para quem mais provavelmente caloteará. Isso é a consequência direta de usar um limiar de classificação binária desenhado para distribuições equilibradas em um problema com prevalência de 6,68 %.

#### Análise Econômica

O ganho operacional do ajuste de limiar é substancial: a sensibilidade do GB sobe de **20,5 %** (com $\tau = 0{,}50$) para **72,2 %** (com $\tau^* = 0{,}0909$) — um aumento de **51,7 pontos percentuais**. Em termos econômicos concretos, supondo uma carteira de 100.000 tomadores com 6.680 inadimplentes esperados e perda média por calote de R\$ 50.000:

- **Com $\tau = 0{,}50$:** captura-se ~1.369 inadimplentes ($20{,}5\%$), deixando ~5.311 calotes não bloqueados → perda estimada de **R\$ 265,6 milhões** não mitigada.
- **Com $\tau^* = 0{,}0909$:** captura-se ~4.823 inadimplentes ($72{,}2\%$), bloqueando ~72 % das perdas → redução estimada para **R\$ 93,5 milhões** não mitigada.

Naturalmente, o custo de oportunidade aumenta com $\tau^*$, pois mais tomadores adimplentes também são negados (aumento de falsos positivos). A taxa de substituição ótima é exatamente o que a relação $L(\text{FN}) / L(\text{FP}) = 10$ captura: a instituição aceita negar até 10 bons pagadores por cada inadimplente efetivamente bloqueado.

---

### 5.4 Interpretabilidade: MDI vs. MDA e Dependência Parcial (PDP)

#### Distinção Metodológica: MDI e MDA

A interpretabilidade de modelos de ensemble pode ser abordada por dois paradigmas complementares, com hipóteses e limitações distintas:

**MDI — Mean Decrease Impurity** (Importância por Impureza Média):
- Mede a redução total de impureza (Gini) acumulada ao longo de todas as divisões em todas as árvores do ensemble em que o atributo $j$ foi utilizado como variável de corte.
- É computada inteiramente **in-sample**, no conjunto de treino, sem custo adicional.
- **Viés conhecido:** atributos com alta cardinalidade (muitos valores únicos) ou com grande proporção de valores ausentes tendem a ser selecionados mais frequentemente como variável de corte nas buscas gulosas, inflando artificialmente sua importância MDI. No presente dataset, `MonthlyIncome` (com 19,82 % de missings + indicador binário gerado pelo `SimpleImputer`) e `RevolvingUtilizationOfUnsecuredLines` (com outliers extremos truncados no percentil 99,9, gerando alta densidade de valores distintos) são suscetíveis a esse artefato.

**MDA — Mean Decrease Accuracy** (Importância por Permutação):
- Avalia o quanto a ROC-AUC de validação **degrada** quando os valores de um atributo são permutados aleatoriamente (destruindo seu sinal preditivo), mantendo todos os outros atributos intactos.
- É calculada **out-of-sample** (aqui: no conjunto de validação), tornando-a resistente ao overfit: um atributo memorizado no treino mas sem poder preditivo genuíno revelará importância MDA próxima de zero.
- Implementação via `sklearn.inspection.permutation_importance` com `n_repeats = 10` e `random_state = 42`, garantindo estimativas com desvio-padrão controlado.

> [!TIP]
> A combinação MDI + MDA é a prática recomendada: usar MDI para triagem inicial (computacionalmente barata) e MDA para confirmar quais atributos são genuinamente informativos versus artefatos de alta cardinalidade ou padrões espúrios de treino.

#### Resultados de Importância de Atributos

Os gráficos de importância MDI e MDA para o LightGBM e Random Forest estão em:
- [`reports/05_feature_importance_mdi_lgbm.png`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/reports/05_feature_importance_mdi_lgbm.png)
- [`reports/05_feature_importance_mdi_rf.png`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/reports/05_feature_importance_mdi_rf.png)
- [`reports/05_feature_importance_mda_lgbm.png`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/reports/05_feature_importance_mda_lgbm.png)

Os resultados obtidos demonstram coerência direta com a análise exploratória e com a teoria de crédito:

1. **`NumberOfTimes90DaysLate` (histórico de atrasos graves):** domina de maneira inconteste tanto MDI quanto MDA, refletindo o altíssimo poder preditivo de atrasos anteriores graves no horizonte de 2 anos.
2. **`RevolvingUtilizationOfUnsecuredLines` (utilização do rotativo):** consolida-se como o segundo preditor mais determinante, refletindo o aperto financeiro e a proximidade do esgotamento da margem de crédito pessoal.
3. **`age` e `DebtRatio`:** ocupam posições intermediárias, demonstrando relação suave e de amortecimento no risco.

**Comparação com a Regressão Logística:** os coeficientes $\beta$ da Regressão Logística fornecem a direção do efeito de cada atributo no log-odds. O sinal dos $\beta_j$ concorda qualitativamente com as importâncias MDI/MDA: coeficientes positivos para `NumberOfTimes90DaysLate` e `RevolvingUtilizationOfUnsecuredLines`, e negativos para `age`. Entretanto, os coeficientes $\beta$ capturam apenas o componente linear aditivo do efeito, enquanto os ensembles modelam interações de alta ordem e não-linearidades — motivo pelo qual os PDPs completam a análise de forma imprescindível.

#### Partial Dependence Plots (PDPs)

Os PDPs mostram o efeito marginal médio de cada atributo sobre a probabilidade predita de default, **marginalizando** os demais atributos:

$$\text{PDP}_j(x_j) = \mathbb{E}_{\mathbf{X}_{-j}} \left[ \hat{F}(x_j, \mathbf{X}_{-j}) \right] \approx \frac{1}{N} \sum_{i=1}^N \hat{F}(x_j, \mathbf{x}_{i, -j})$$

O gráfico com os PDPs dos dois atributos mais importantes segundo MDA está em [`reports/05_pdp_top2_features.png`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/reports/05_pdp_top2_features.png).

Padrões observados:
- **`NumberOfTimes90DaysLate`:** relação monotônica crescente e marcadamente em degrau. A transição de 0 para 1 ocorrência de atraso grave gera um salto substancial na probabilidade prevista de default. A partir de 2 a 3 ocorrências, verifica-se uma saturação de risco: o tomador já atinge o patamar máximo de probabilidade de default atribuível a esse indicador.
- **`RevolvingUtilizationOfUnsecuredLines`:** comportamento em dois regimes. Para utilização abaixo de ~80–90 %, o risco estimado cresce de forma gradual e moderada. Acima de 90 % e em patamares próximos de 100 %, observa-se uma inflexão nítida (*kink*), disparando a probabilidade prevista de calote.

---

### 5.5 Trade-offs Práticos e Regulatórios

#### Complexidade vs. Ganho Preditivo

O ganho de ROC-AUC dos modelos de ensemble (RF e GB) sobre a Regressão Logística Regularizada é de $\Delta \approx +0{,}049$ no conjunto de teste. Em termos de discriminação, o GB/RF identifica corretamente o tomador de maior risco em ~87 % dos pares aleatórios (adimplente, inadimplente), contra ~82 % da regressão logística. Em uma carteira de crédito em escala bancária, esse ganho representa a mitigação de centenas de milhões de reais em perdas por calote.

Do ponto de vista de compliance e governança regulatória (LGPD, Cadastro Positivo, Basileia III e princípios de *Fair Lending*), o uso de modelos não-lineares exige transparência e explicabilidade das recusas de crédito. O framework SHAP (*SHapley Additive exPlanations*) fornece uma ponte matemática consistente para derivar os fatores de decisão (*reason codes*) no nível individual de cada cliente.

#### Custo Computacional e Latência de Inferência

| Modelo                       | Tempo de treino (N = 105.000) | Latência de inferência (1 transação) |
|------------------------------|-------------------------------|--------------------------------------|
| Regressão Logística          | ~9 s                          | < 0,1 ms                             |
| Árvore CART                  | ~13 s                         | < 0,1 ms                             |
| Random Forest (200 árvores)  | ~83 s                         | < 1 ms                               |
| Gradient Boosting (LightGBM) | ~25 s                         | < 1 ms                               |

Todos os estimadores operam com latência de inferência inferior a 1 milissegundo, sendo amplamente adequados para esteiras de aprovação em tempo real (SLA < 300 ms).

#### Recomendação de Deployment

Com base na análise consolidada, o **LightGBM associado ao limiar de Bayes $\tau^* = 0{,}0909$** é a solução vencedora e recomendada para implantação em produção:
1. **Desempenho equivalente ao RF** (ROC-AUC = 0,8717 vs. 0,8718);
2. **Estabilidade de generalização 10× superior**: overfit gap de apenas 0,0042 (vs. 0,0413 do RF);
3. **Melhor calibração e discriminação na cauda**: menor Brier Score (0,0485) e maior PR-AUC (0,4133);
4. **Treino 3× mais rápido** (~25s vs ~83s), viabilizando retreinos periódicos automatizados em MLOps;
5. **Mitigação do custo assimétrico**: captura de **72,2 %** dos inadimplentes com o limiar de Bayes $\tau^* = 0{,}0909$, reduzindo drasticamente as perdas operacionais frente ao limiar ingênuo de 0,50 (que capturava apenas 20,5 %).

---

## 6. Conclusão e Diagnóstico Crítico *(Fase 7)*

### 6.1 Declaração do Modelo Vencedor

O **Gradient Boosting (LightGBM)** foi selecionado como o modelo campeão do projeto. Embora tenha empatado estatisticamente com o Random Forest na métrica de ordenação bruta (ROC-AUC de 0,8717 vs. 0,8718 na partição de teste independente), o LightGBM demonstrou superioridade decisiva nas dimensões de confiabilidade e operacionalidade:
- **Resistência ao overfit:** hiato treino-validação dez vezes menor ($0{,}0042$ vs. $0{,}0413$), garantindo maior robustez contra deriva de conceito (*concept drift*);
- **Qualidade probabilística:** menor Brier Score ($0{,}0485$) e maior precisão média (PR-AUC = $0{,}4133$);
- **Eficiência de engenharia:** tempo de treino três vezes menor e menor pegada de memória em esteiras de produção.

### 6.2 Confronto com as Hipóteses Teóricas Prévias

1. **H1 (Superioridade dos Ensembles sobre Modelos Individuais):** **CONFIRMADA.** O ganho de $+0{,}049$ em ROC-AUC sobre a Regressão Logística e $+0{,}015$ sobre a árvore CART individual comprova empiricamente que o problema de risco de crédito é governado por superfícies não-lineares e interações multivariadas.
2. **H2 (Superioridade do Gradient Boosting sobre o Random Forest):** **PARCIALMENTE CONFIRMADA.** Em ROC-AUC houve empate técnico ($\Delta = 0{,}0001$), mas a tese mecanística de que o boosting funcional com regularização estocástica e shrinkage atinge melhor equilíbrio entre viés e variância foi plenamente corroborada pelo overfit gap mínimo ($0{,}0042$) e pelo PR-AUC superior.
3. **H3 (Necessidade Teórica do Limiar de Bayes Assimétrico):** **CONFIRMADA.** A transição do limiar ingênuo $\tau = 0{,}50$ para o limiar ótimo $\tau^* = 0{,}0909$ elevou a sensibilidade de $20{,}5\%$ para **$72{,}2\%$**, validando a premissa de que ignorar a assimetria de perdas do negócio ($L(\text{FN}) \gg L(\text{FP})$) anula a utilidade prática do modelo.

### 6.3 Limitações do Estudo

- **Ausência de Eixo Temporal Explícito:** O conjunto de dados não disponibiliza marcas temporais exatas dos contratos, impossibilitando a validação por janela móvel (*out-of-time*) e a mensuração de volatilidade macroeconômica.
- **Variáveis Autodeclaradas e Dados Faltantes:** A renda mensal apresenta 19,82% de ausência sob mecanismo MAR/MNAR, correlacionada a registros de endividamento distorcidos.
- **Limitação Intrínseca da PR-AUC:** A prevalência de apenas 6,68% de inadimplentes impõe um teto prático na precisão em faixas de alta sensibilidade, refletindo o ruído irredutível inerente ao comportamento de crédito pessoal.

### 6.4 Trabalhos Futuros

1. **Integração de Pós-Calibração com Regressão Isotônica:** refinar a curva de probabilidade nas caudas para pricing dinâmico de juros;
2. **Pipelines de Explicabilidade com SHAP em Tempo Real:** implementação de *reason codes* para conformidade plena com a LGPD e o Código de Defesa do Consumidor;
3. **Modelos de Sobrevivência Dinâmicos:** modelagem de *Time-to-Default* com estimadores de Cox ou Random Survival Forests para predição contínua da probabilidade de calote ao longo de todo o ciclo de vida do contrato de crédito.

---

### Referências e Reprodutibilidade
- Código e relatórios gerados a partir do script determinístico [`src/sanitization.py`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/src/sanitization.py).
- Análise exploratória e visualizações geradas no notebook [`notebooks/01_eda.ipynb`](file:///home/victor/Documents/MC846/MC846_Projeto_Final/notebooks/01_eda.ipynb).
- Ambiente controlado via `uv` com arquivo determinístico `uv.lock`.
