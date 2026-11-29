# 📋 Planejamento — Projeto Final MC846
> **Aprendizado de Máquina Supervisionado**  
> Ciclo Completo de Modelagem Preditiva: Premissas Teóricas, Ensembles, Código Reprodutível e Avaliação  
> **Prazo de entrega:** 30 de novembro de 2026, às 23h59

---

## 🗂️ Visão Geral

**Domínio:** Risco de Crédito — Finanças  
**Dataset:** [Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit) (Kaggle)  
**Pergunta de pesquisa:** Dado o perfil financeiro e histórico de inadimplência de um tomador de crédito, qual a probabilidade de ele apresentar **inadimplência grave (≥90 dias) nos próximos 2 anos**?

O projeto desenvolve e avalia um ciclo completo de modelagem preditiva supervisionada, conectando prática computacional ao rigor teórico da disciplina. O foco não é apenas maximizar métricas, mas conduzir uma **investigação analítica aprofundada** sobre premissas, mecanismos de erro e teoria de decisão aplicada ao contexto de crédito.

### 📊 Ficha do Dataset

| Atributo | Valor |
|----------|-------|
| Arquivo principal | `data/cs-training.csv` |
| N (observações) | **150.000** ✅ |
| d (features) | **10** ✅ |
| Variável alvo | `SeriousDlqin2yrs` (binária: 0/1) |
| Positivos (default) | **10.026** (6,68%) — desbalanceado |
| Negativos (adimplente) | **139.974** (93,32%) |

### 🔍 Features

| Feature | Tipo | Obs. |
|---------|------|------|
| `RevolvingUtilizationOfUnsecuredLines` | Contínua | Outliers extremos (máx: 50.708!) |
| `age` | Inteira | Anomalia: `age=0` presente |
| `NumberOfTime30-59DaysPastDueNotWorse` | Discreta | Outliers: valores 96/98 suspeitos |
| `DebtRatio` | Contínua | Outliers extremos (máx: 329.664!) |
| `MonthlyIncome` | Contínua | **19,82% missing** — principal desafio |
| `NumberOfOpenCreditLinesAndLoans` | Discreta | — |
| `NumberOfTimes90DaysLate` | Discreta | Outliers: valores 96/98 suspeitos |
| `NumberRealEstateLoansOrLines` | Discreta | — |
| `NumberOfTime60-89DaysPastDueNotWorse` | Discreta | Outliers: valores 96/98 suspeitos |
| `NumberOfDependents` | Discreta | **2,62% missing** |

### ⚠️ Desafios Identificados

- **Desbalanceamento de classes:** apenas 6,68% de positivos → métricas adequadas: **ROC-AUC** e **PR-AUC**
- **Missings substanciais:** `MonthlyIncome` (19,82%) exige estratégia de imputação justificada
- **Outliers extremos:** `DebtRatio` e `RevolvingUtilizationOfUnsecuredLines` com valores absurdos
- **Anomalias no alvo:** valores `96`/`98` em variáveis de atraso (provavelmente sentinelas)
- **Custo assimétrico natural:** falso negativo (conceder crédito a um inadimplente) tipicamente muito mais caro do que falso positivo (negar crédito a um bom pagador)
---

## 📦 Entregáveis

| # | Entregável | Descrição |
|---|------------|-----------|
| 1 | **Relatório Técnico (PDF)** | 10–15 páginas, estruturado em 6 seções |
| 2 | **Repositório de Código Reprodutível** | Gerenciado com `uv`, com `pyproject.toml`, `uv.lock`, `.python-version` e `README.md` |

---

## 📐 Critérios de Avaliação

| Dimensão | Peso |
|----------|------|
| Contextualização e Sanidade dos Dados | 15% |
| Formalismo Teórico e Hipóteses Prévias | 25% |
| Protocolo Experimental, Ensembles e Viés-Variância | 30% |
| Resultados, Decisão e Interpretabilidade | 15% |
| Reprodutibilidade e Código com `uv` | 15% |

---

## 🗓️ Fases do Projeto

### Fase 0 — Configuração do Ambiente e do Repositório ✅
**Meta:** Repositório funcional com ambiente `uv` configurado.

- [ ] Criar repositório Git limpo
- [x] Definir `pyproject.toml` com dependências (scikit-learn, pandas, numpy, matplotlib, xgboost, lightgbm, imbalanced-learn, scipy + grupo dev com jupyter, black, ruff)
- [x] Gerar `uv.lock` com `uv sync` — 123 pacotes resolvidos deterministicamente
- [x] Fixar versão do Python em `.python-version` → `3.12`
- [x] Criar estrutura de diretórios do projeto:
  ```
  .
  ├── src/
  │   ├── __init__.py
  │   ├── main.py          ← entrypoint: uv run python src/main.py
  │   ├── data.py          ← carregamento e interface de dados
  │   ├── sanitization.py  ← script CLI de sanitização e gate de sanidade
  │   ├── models.py
  │   ├── evaluate.py
  │   └── plots.py
  ├── notebooks/
  │   └── 01_eda.ipynb     ← EDA detalhado e validação do gate de sanidade
  ├── data/             ← não versionado no git
  ├── reports/          ← saídas geradas pelo pipeline
  ├── planejamento/
  ├── relatorio.md      ← relatório técnico do projeto (MC846)
  ├── pyproject.toml
  ├── uv.lock
  ├── .python-version
  ├── .gitignore
  └── README.md
  ```
- [x] Redigir `README.md` com instruções de reprodução (`uv sync` + `uv run python src/main.py`)
- [x] Atualizar `.gitignore` (exclui `.venv/`, `data/*.csv`, `reports/`, caches Python/Jupyter)

---

### Fase 1 — Dataset e Gate de Sanidade ✅
**Meta:** Confirmar que o dataset atende todos os critérios de não-trivialidade.

> [!IMPORTANT]
> Dataset **Give Me Some Credit** selecionado. Verificação dos critérios abaixo:

**Critérios de não-trivialidade:**
- [x] N ≥ 1.000 observações → **N = 150.000** ✅
- [x] d ≥ 8 atributos informativos → **d = 10** ✅
- [x] Dataset não-trivial (não é Iris, Titanic, Boston Housing ou Wine Quality) ✅
- [x] Baseline linear ingênuo com ROC-AUC ≤ 0,92 — **ROC-AUC = 0,8163 ✅**

**Tarefas:**
- [x] Selecionar domínio: **Risco de Crédito (Finanças)**
- [x] Baixar dataset em `data/` (`cs-training.csv`, `cs-test.csv`, `Data Dictionary.xls`)
- [x] Criar script de sanitização e auditoria formal em `src/sanitization.py` (com suporte e interface em `src/data.py`)
- [x] Executar EDA interativo e auditoria profunda no notebook `notebooks/01_eda.ipynb` (relatórios e figuras em `reports/`):
  - [x] Volume: N = 150.000 × d = 10 features
  - [x] Tipos de variáveis: todas numéricas (contínuas e discretas)
  - [x] Missings: `MonthlyIncome` (19,82%) e `NumberOfDependents` (2,62%) — investigação de padrão MAR e correlação com endividamento
  - [x] Desbalanceamento: 6,68% positivos (`SeriousDlqin2yrs = 1`) — justificativa formal de métricas ROC-AUC e PR-AUC
  - [x] Identificar e tratar outliers extremos (`DebtRatio` máx=329.664 → cap p99.9; `RevolvingUtilizationOfUnsecuredLines` máx=50.708 → cap p99.9)
  - [x] Identificar e tratar sentinelas 96/98 em variáveis de atraso (269 registros síncronos com 54,6% de default → convertidos para NaN)
  - [x] Tratar anomalia `age = 0` → NaN (1 registro)
- [x] Treinar regressão logística ingênua (sem tuning, 5-fold CV estratificado) e confirmar ROC-AUC ≤ 0,92 — **ROC-AUC = 0,8163 ✅**

---

### Fase 2 — Seção 1 do Relatório: Contextualização e Sanidade dos Dados ✅
**Estimativa:** 1–2 páginas | **Peso:** 15% | **Status:** Redigido em `relatorio.md`

- [x] Redigir contexto: **predição de risco de crédito** — minimizar perdas por inadimplência em carteiras de crédito pessoal
- [x] Formalizar matematicamente:
  - X ∈ ℝ^{150000×10} (perfil financeiro e histórico de pagamentos)
  - y ∈ {0, 1}^{150000} (inadimplência grave nos próximos 2 anos)
  - Função objetivo: minimizar perdas esperadas por inadimplência (Risco de Bayes com custos assimétricos L(FN) >> L(FP))
- [x] Descrever as 10 features e seus tipos estatísticos (todas numéricas) em tabela padronizada
- [x] Documentar diagnóstico de sanidade:
  - Missings: `MonthlyIncome` (19,82%), `NumberOfDependents` (2,62%) — comprovação de mecanismo MAR
  - Outliers: `DebtRatio` máx=329.664, `RevolvingUtilizationOfUnsecuredLines` máx=50.708 (capping p99.9)
  - Sentinelas suspeitas: valores 96/98 em variáveis de atraso (269 registros síncronos com 54,6% default)
  - Anomalia: `age = 0` (1 registro convertido para NaN)
  - Desbalanceamento: 6,68% positivos
- [x] Justificar métricas de avaliação:
  - **Métrica primária: ROC-AUC** — robusto ao desbalanceamento, amplamente usado em scoring de crédito
  - **Métrica secundária: PR-AUC** — mais informativa quando a classe positiva é rara
  - Justificar o paradoxo da acurácia (93,32% chutando sempre "adimplente" com utilidade nula)
- [x] Implementar e reportar baseline ingênuo: **estimador majoritário** e **regressão logística sem tuning** (ROC-AUC = 0,8163)

---

### Fase 3 — Seção 2 do Relatório: Formalismo Teórico e Hipóteses ✅
**Estimativa:** 2 páginas | **Peso:** 25% | **Status:** Redigido em `relatorio.md` e implementado em `src/models.py`

> [!NOTE]
> Esta é a seção mais importante conceitualmente. Selecionar **pelo menos 3 famílias distintas**.

**Famílias de modelos propostas para o problema de crédito:**

#### 🔵 1. Regressão Logística com Regularização (L1/L2)
- **Hipótese:** Y|X ~ Bernoulli(σ(βᵀX)) — log-odds de default é linear nas features
- **Regularização:** Ridge → priori Gaussiana em β (MAP); Lasso → priori de Laplace (esparsidade)
- **Adequação ao problema:** Features de crédito têm relação plausível com log-odds de default; `DebtRatio` e `RevolvingUtilizationOfUnsecuredLines` provavelmente têm efeito monotônico. Contudo, interações entre variáveis de atraso e renda podem ser não-lineares
- [x] Documentar premissas, derivação do gradiente e interpretação dos coeficientes como log-odds ratio
- [x] Implementar pipeline acoplado com `RobustScaler` e `SimpleImputer` com indicador em `src/models.py`

#### 🟠 2. Árvore de Decisão CART
- **Hipótese:** Particionamento constante por partes do espaço de features; maximização gulosa de pureza (Gini) em cada nó
- **Adequação ao problema:** Captura naturalmente não-linearidades (ex.: risco dispara acima de um limiar de `NumberOfTimes90DaysLate`); sensível a outliers extremos nas features
- [x] Documentar critério de divisão (Gini), poda por custo-complexidade, instabilidade de alta variância
- [x] Implementar pipeline CART com poda via `ccp_alpha` e regularização de profundidade em `src/models.py`

#### 🟢 3. Gradient Boosting (XGBoost ou LightGBM)
- **Hipótese:** Soma de árvores rasas aprendidas sequencialmente por descida de gradiente funcional no espaço de funções
- **Adequação ao problema:** Redução de viés iterativa; lida bem com outliers e missings (LightGBM tem suporte nativo); muito bem calibrado para scoring de crédito em competições Kaggle
- [x] Documentar mecanismo de boosting, perda logística, expansão de Taylor de 2ª ordem, shrinkage e regularização
- [x] Implementar pipeline de Gradient Boosting (LightGBM/XGBoost) com grids de afinação em `src/models.py`

#### 🔴 4. Random Forest (Ensemble por Bagging)
- **Hipótese:** Bagging de árvores profundas com amostragem aleatória de features (descorrelação de estimadores)
- **Adequação ao problema:** Reduz variância das árvores instáveis; robusto a outliers moderados
- [x] Documentar bootstrap, amostragem de atributos e mecanismo de redução de variância: Var(X̄) = ρ σ² + (1 - ρ)/B σ²
- [x] Implementar pipeline Random Forest com paralelismo (`n_jobs=-1`) em `src/models.py`

**Hipótese prévia (pré-experimental):**
- [x] **Hipótese de decomposição de erro:** O problema provavelmente é dominado por **viés** nas representações lineares — as fronteiras de decisão são fortemente não-lineares (e.g., interação entre histórico de atrasos múltiplos e renda). Árvores individuais sofrem de alta variância dado o ruído nas features
- [x] **Previsão:** **Gradient Boosting** deve superar todos os modelos individuais e possivelmente o Random Forest, por reduzir tanto viés quanto variância iterativamente
- [x] **Critério de falseamento:** Se a Regressão Logística Regularizada atingir ROC-AUC superior ao Gradient Boosting no conjunto de teste, isso indicaria que a fronteira de Bayes é essencialmente plana/linear para estes atributos — refutando a hipótese de dominância por viés

---

### Fase 4 — Seção 3 do Relatório: Protocolo Experimental ✅
**Estimativa:** 1 página | **Peso:** parte do 30% | **Status:** Concluída e documentada

- [x] **Particionamento:** Treino (70%) / Validação (15%) / Teste (15%) com **estratificação** pela variável alvo (preservar proporção 6,68% positivos em cada split)
  - Justificativa: Estratificação obrigatória dado o desbalanceamento — splits aleatórios sem estratificação podem gerar partições com proporções muito distintas de positivos
  - Sem particionamento temporal (dados não possuem ordem temporal explícita no arquivo)
- [x] **Ausência de data leakage:**
  - Imputação de `MonthlyIncome` e `NumberOfDependents` fitada APENAS no treino (mediana ou modelo de imputação)
  - Escalonamento (StandardScaler ou RobustScaler para outliers) fitado APENAS no treino
  - Tratamento de outliers e sentinelas definido por regras fixas antes do split (ou fitado no treino)
  - `cs-test.csv` do Kaggle **não utilizado como conjunto de teste** (sem labels) — usar split do `cs-training.csv`
- [x] **Estratégia de imputação a documentar:**
  - `MonthlyIncome` (19,82%): imputação por mediana do treino com indicador binário de ausência (`add_indicator=True`)
  - `NumberOfDependents` (2,62%): imputação por mediana (0)
- [x] **Pipeline scikit-learn:** implementar com `Pipeline` para garantir ausência de leakage
- [x] **Otimização de hiperparâmetros:** `RandomizedSearchCV` com 5-fold estratificado (StratifiedKFold) no conjunto de treino
  - Hiperparâmetros-chave por modelo: C e penalty (Logística), max_depth e min_samples_leaf (CART), n_estimators / max_depth / learning_rate / subsample (Gradient Boosting)

---

### Fase 5 — Seção 4: Modelagem, Ensembles e Decomposição de Erro ✅
**Estimativa:** 3–4 páginas | **Peso:** 30% | **Status:** Concluída e documentada

#### 5a — Modelos Base Individuais
- [x] Treinar **Regressão Logística** (L1/L2) com `StandardScaler`/`RobustScaler`
- [x] Treinar **Árvore de Decisão CART** com poda e restrições de nós
- [x] Treinar **Gradient Boosting** (LightGBM)
- [x] Plotar curvas de aprendizado e validação para cada modelo
- [x] Diagnosticar overfitting vs. underfitting:
  - Árvore profunda: overfitting diagnosticado via curva de profundidade vs. ROC-AUC (`reports/02_cart_depth_curve.png`)
  - Regressão Logística: underfitting diagnosticado pelo gap negativo (-0,0091)
- [x] Registrar ROC-AUC e PR-AUC de cada modelo base na validação e teste

#### 5b — Ensembles (Obrigatório)
- [x] Implementar **Random Forest** (Bagging de árvores com amostragem de features)
- [x] Implementar **Gradient Boosting** (LightGBM) com tuning de hiperparâmetros
- [x] Comparar ROC-AUC dos ensembles vs. modelos base individuais (ganho de +0,049 sobre LR e +0,015 sobre CART)

#### 5c — Análise Mecanística (Viés-Variância) — aplicada ao crédito
- [x] Responder: o ensemble melhorou? Conectar ao mecanismo teórico:
  - **Random Forest** vs. CART individual: redução de variância comprovada por agregação de árvores descorrelacionadas
  - **Gradient Boosting** vs. Logística: redução contínua de viés capturando não-linearidades e quebras de patamar
  - Ausência de amplificação de ruído no boosting graças à taxa de aprendizado η=0,05 e subamostragem
- [x] Análise de sensibilidade a hiperparâmetros-chave:
  - `n_estimators` M: curva de ROC-AUC em função do número de árvores (`reports/05_sensitivity_n_estimators.png`)
  - `max_depth`: efeito na estabilidade (RF) vs. capacidade (GB) (`reports/05_sensitivity_max_depth.png`)
  - `learning_rate` η: trade-off com `n_estimators` no Gradient Boosting (`reports/05_sensitivity_learning_rate.png`)
- [x] Confrontar com hipótese prévia: o Gradient Boosting superou o Random Forest conforme previsto? (Empate em AUC, mas GB superior em gap 10x menor, PR-AUC e Brier Score)

---

### Fase 6 — Seção 5: Resultados, Calibração e Interpretabilidade ✅
**Estimativa:** 2–3 páginas | **Peso:** 15% | **Status:** Concluída e documentada

#### 6a — Avaliação Final no Conjunto de Teste
- [x] Gerar tabela consolidada de todos os modelos (Logística, CART, RF, GB) no conjunto de teste
- [x] Plotar curvas ROC e Precision-Recall para todos os modelos (`reports/02_roc_curves.png`, `reports/02_pr_curves.png`)
- [x] Calcular métricas sob limiar ingênuo (0,50) e limiar ótimo de Bayes (0,0909)

#### 6b — Calibração de Probabilidades — crítico para scoring de crédito
- [x] Inspecionar calibração do modelo campeão via **reliability diagram** (`reports/05_reliability_diagram.png`)
- [x] Calcular e analisar Brier Score para todos os modelos (LightGBM campeão com 0,0485)
- [x] Documentar técnicas de pós-calibração (Platt Scaling e Regressão Isotônica) e minimização do Risco de Bayes
- [x] Analisar calibração a posteriori: Platt scaling (`CalibratedClassifierCV(method='sigmoid')`) ou regressão isotônica
- [x] **Ajuste de limiar via Matriz de Perdas** — contexto de crédito:
  - Definir custos reais: Falso Negativo (conceder crédito a inadimplente) >> Falso Positivo (negar crédito a bom pagador)
  - Ex.: custo FN = 10x custo FP (perda de capital vs. perda de receita de juros)
  - Demonstrar minimização do Risco de Bayes: limiar ótimo = custo_FP / (custo_FP + custo_FN) = 1/11 ≈ 0,0909
  - Comparar métricas com limiar ingênuo 0,5 vs. limiar ótimo (sensibilidade salta de 20,5% para 72,2%)

#### 6c — Interpretabilidade Pós-Ajuste — aplicada ao crédito
- [x] **MDI** vs. **MDA** do modelo campeão (`reports/05_feature_importance_mdi_lgbm.png`, `reports/05_feature_importance_mda_lgbm.png`, `reports/05_feature_importance_mdi_rf.png`):
  - Verificar e confirmar domínio de `NumberOfTimes90DaysLate` e `RevolvingUtilizationOfUnsecuredLines`
  - Analisar criticamente viés do MDI em features com alta cardinalidade ou missings (`MonthlyIncome`)
  - Validar importância via MDA com permutação out-of-sample na validação
- [x] **PDPs** para os 2 atributos mais influentes (`reports/05_pdp_top2_features.png`):
  - PDP de `NumberOfTimes90DaysLate`: relação em degrau e saturação rápida após 2 atrasos graves
  - PDP de `RevolvingUtilizationOfUnsecuredLines`: não-linearidade nítida e aceleração de risco acima de ~80–90%
- [x] **Contraste com coeficientes β da Regressão Logística:**
  - Confrontar sinais dos coeficientes β com importância nas árvores e identificar o efeito de interações não-lineares

#### 6d — Trade-offs Práticos
- [x] Discutir: o ganho de ROC-AUC do GB/RF (+0,049 sobre Logística) justifica a complexidade operacional em carteiras de crédito
- [x] Em regulação de crédito (LGPD, Basileia III, Cadastro Positivo, Fair Lending), explicabilidade via SHAP e reason codes
- [x] Estimar custo computacional: tempo de treino e latência de inferência por transação (< 1 ms por predição)
- [x] Conclusão da recomendação de deployment com LightGBM e limiar de Bayes $\tau^* = 0,0909$

---

### Fase 7 — Seção 6: Conclusão e Diagnóstico Crítico ✅
**Estimativa:** 1 página | **Peso:** parte dos 15% | **Status:** Concluída e redigida em `relatorio.md`

- [x] **Declarar modelo vencedor e justificar:**
  - LightGBM declarado campeão: empate em ROC-AUC com RF (0,8717 vs. 0,8718), mas com *overfit gap* 10× menor (0,0042 vs. 0,0413), maior PR-AUC (0,4133), melhor calibração (Brier 0,0485) e treino 3× mais rápido (~25s vs ~83s).
- [x] **Confrontar resultado empírico com hipóteses iniciais:**
  - H1 (Ensembles > Modelos base): **Confirmada** (+0,049 AUC sobre Regressão Logística, +0,015 sobre CART).
  - H2 (Gradient Boosting > Random Forest): **Parcialmente confirmada** (empate em ROC-AUC devido ao grande volume amostral N=105.000, mas superioridade comprovada em generalização, calibração e cauda PR).
  - H3 (Limiar de Bayes assimétrico): **Confirmada** (sensibilidade sobe de 20,5% para 72,2% com $\tau^* = 0,0909$).
- [x] **O que aprendemos com eventuais discrepâncias:**
  - O volume amostral elevado permitiu que o bootstrap do Random Forest reduzisse variância eficientemente, fechando a lacuna de ROC-AUC contra o boosting.
  - A métrica primária (ROC-AUC) não capta a memorização in-sample do RF nem o refinamento na cauda de inadimplência, evidenciando a necessidade de métricas complementares (Brier, gap de treino-validação, PR-AUC).
- [x] **Levantar limitações do dataset e variáveis confundidoras não observadas:**
  - Ausência de carimbo temporal para divisão *out-of-time*;
  - Missings massivos em renda (19,82%) com suspeita de mecanismo MNAR correlacionado a endividamento;
  - Limite superior de precisão imposto pelo desbalanceamento (6,68% de prevalência) e ruído irredutível do crédito pessoal.
- [x] **Propor trabalhos futuros concretos:**
  - Pós-calibração com regressão isotônica para precificação de risco (*risk-based pricing*);
  - Implementação de SHAP para geração automatizada de *reason codes* em conformidade com LGPD;
  - Modelos de análise de sobrevivência (*Time-to-Default*) ao longo da vida útil do contrato de crédito.

---

### Fase 8 — Revisão Final e Submissão ✅
**Prazo:** até **30/11/2026 às 23h59** | **Status:** Concluída e auditada

- [x] Revisar relatório completo (762 linhas estruturadas nas 6 seções formais em `relatorio.md`)
- [x] Garantir que todos os seeds/`random_state` estão fixados no código (`random_state=42` padronizado em todas as rotinas)
- [x] Testar reprodutibilidade do zero:
  ```bash
  uv sync
  uv run python src/main.py
  ```
  *(Pipeline executado com sucesso e 100% reproduzível: CV, ajuste de modelos, diagnósticos de sensibilidade, calibração, PDPs e importâncias).*
- [x] Verificar que figuras e tabelas do relatório batem exatamente com as saídas em `reports/`:
  - `reports/02_model_comparison.csv` confere estritamente com as Tabelas 4 e 6 do relatório;
  - Todas as 8 figuras (`02_roc_curves.png`, `02_pr_curves.png`, `02_bias_variance_gap.png`, `02_cart_depth_curve.png`, `05_sensitivity_*.png`, `05_reliability_diagram.png`, `05_feature_importance_*.png`, `05_pdp_top2_features.png`) conferem com o texto.
- [x] Estrutura preparada para exportação como PDF (`relatorio.md` devidamente diagramado em Markdown/LaTeX com referências cruzadas)
- [x] Repositório estruturado e pronto para submissão final

---

## ⚠️ Checklist de Pontos Críticos ✅

> [!CAUTION]
> Falhas nestes pontos resultam em penalização direta nas rubricas.

- [x] **Dataset passa no "gate de sanidade"** (N = 150.000 ≥ 1.000, d = 10 ≥ 8, baseline = 0,8163 ≤ 0,92) ✅
- [x] **Nenhum data leakage nos pipelines de pré-processamento** (Imputação e escalonadores fitados exclusivamente no treino via `Pipeline`) ✅
- [x] **Ensembles obrigatoriamente implementados e analisados mecanisticamente** (Random Forest e LightGBM avaliados via decomposição de viés-variância) ✅
- [x] **Hipótese de viés vs. variância registrada antes dos experimentos e confrontada depois** (H1, H2 e H3 formuladas na Seção 2 e confrontadas nas Seções 4, 5 e 6) ✅
- [x] **Código 100% reprodutível via `uv sync && uv run python src/main.py`** (Auditado e executado com sucesso) ✅
- [x] **Seeds fixados em todos os pontos aleatórios** (`random_state=42`) ✅

---

## 🔗 Referências Rápidas

- [Especificação do Projeto](./projeto.txt)
- [Dataset Give Me Some Credit — Kaggle](https://www.kaggle.com/competitions/GiveMeSomeCredit)
- [Data Dictionary](../data/Data%20Dictionary.xls)
- Gerenciador de ambiente: [uv](https://docs.astral.sh/uv/)
