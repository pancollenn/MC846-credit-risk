# MC846 · Predição de Risco de Crédito

Estudo experimental reproduzível de Aprendizado de Máquina Supervisionado para estimar a probabilidade de inadimplência grave em dois anos na base [*Give Me Some Credit*](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) ($N = 150.000$, $d = 10$, prevalência positiva de $6,68\%$), já incluída em `data/cs-training.csv`.

O estudo compara modelos individuais — **Regressão Logística $L_2$ (Ridge)**, **Regressão Logística $L_1$ (Lasso)**, **Árvore CART** e **Rede Neural MLP** — contra *ensembles* de árvores — **Random Forest** (*Bagging*), **XGBoost** e **LightGBM** (*Gradient Boosting*).

---

## Reprodução com `uv`

1. Instale o [uv](https://docs.astral.sh/uv/getting-started/installation/) e, a partir da raiz do repositório, sincronize o ambiente exatamente conforme o lockfile (`Python 3.12`):

```sh
uv sync --locked
```

2. Execute o pipeline completo de modelagem, decomposição Viés²–Variância, calibração, Risco de Bayes e interpretabilidade (gera todas as tabelas e figuras em `reports/`):

```sh
uv run --locked python src/main.py
```

3. Comandos auxiliares (auditoria inicial do Gate de Sanidade ou abertura dos notebooks interativos):

```sh
uv run --locked python src/sanitization.py
uv run --locked jupyter lab
```

---

## Principais Resultados e Descobertas

### 1. Desbalanceamento, Discriminação e Seleção do Campeão
Como $93,32\%$ da base é adimplente, a acurácia bruta é dominada pela classe majoritária (baseline linear: $\text{Acurácia} = 0,9361$, $\text{F1} = 0,2295$, $\text{ROC-AUC} = 0,8163$). Avaliando por métricas adequadas ao desbalanceamento no conjunto de teste ($N = 22.500$), os *ensembles* superaram com folga os modelos lineares:

| Modelo | Val. ROC-AUC | Teste ROC-AUC | Teste PR-AUC | Brier Score | ECE | Custo Bayes ($\tau^*=1/11$) |
|---|---:|---:|---:|---:|---:|---:|
| Regressão Logística ($L_2$) | 0,8222 | 0,8224 | 0,3602 | 0,0524 | 0,0169 | 0,3813 |
| Regressão Logística ($L_1$) | 0,8254 | 0,8273 | 0,3617 | 0,0527 | 0,0301 | 0,3691 |
| Árvore CART | 0,8548 | 0,8573 | 0,3655 | 0,0502 | 0,0045 | 0,3475 |
| Rede Neural MLP | 0,8702 | 0,8685 | 0,3919 | 0,0494 | 0,0053 | 0,3286 |
| Random Forest | 0,8713 | **0,8722** | 0,4076 | 0,0487 | 0,0054 | 0,3212 |
| **XGBoost (Campeão Val.)** | **0,8714** | 0,8716 | **0,4136** | **0,0485** | 0,0042 | 0,3232 |
| LightGBM | 0,8711 | 0,8717 | 0,4133 | **0,0485** | **0,0037** | **0,3194** |

![Curvas ROC no teste](reports/02_roc_curves.png)

### 2. Decomposição Empírica Viés²–Variância ($B = 25$ Bootstraps)
* **Random Forest (*Bagging*):** Reduz a variância amostral em **97,7%** frente à CART profunda (`0,00960` $\to$ `0,000224`) e em **91,4%** frente à CART afinada (`0,00260`).
* **XGBoost e LightGBM (*Boosting*):** Atingem o menor **Viés²** (`0,04849` e `0,04850`) e o menor erro quadrático probabilístico (`0,04880`), contra `0,05200` da Regressão Logística $L_2$.

![Decomposição empírica Viés-Variância](reports/02_bias_variance_decomposition.png)

### 3. Risco de Bayes sob Custos Assimétricos ($C_{\text{FP}} = 1, C_{\text{FN}} = 10$)
* O corte ótimo analítico $\tau^* = 1/11 \approx 0,0909$ reduz o custo operacional em mais de **40%** frente ao limiar padrão $\tau = 0,50$ (`0,5398` $\to$ `0,3194` no LightGBM; `0,5401` $\to$ `0,3232` no XGBoost), coincidindo com os mínimos empíricos observados na varredura de limiares.

![Curva de Risco de Bayes](reports/02_bayes_cost_curve.png)

### 4. Interpretabilidade: Não-Linearidades Capturadas pelos Ensembles
* **Contraste Linear vs. MDA:** Na Logística $L_2$, `RevolvingUtilizationOfUnsecuredLines` recebe peso padronizado quase nulo ($\beta = +0,0062$, $0,38\%$ do total) e é zerado na $L_1$, mas lidera o ranking MDA fora de amostra do XGBoost e do LightGBM com **$\approx 41\%$** da importância total.
* **Quebras de Patamar (PDPs):** A probabilidade média prevista salta abruptamente quando o uso do rotativo ultrapassa $1,0$ ($11,5\% \to 17,3\%$) e logo no primeiro atraso de 90+ dias ($5,3\% \to 17,4\%$).

![Contraste Coeficientes Lineares vs MDA](reports/05_linear_coefs_vs_mda.png)

![Dependência Parcial Top 2](reports/05_pdp_top2_features.png)

---

## Estrutura do Repositório

| Caminho | Conteúdo |
|---|---|
| `src/sanitization.py`, `src/data.py` | Sanidade, baseline, *capping* p99,9 e divisão estratificada 70/15/15 (`seed=42`) |
| `src/models.py`, `src/main.py` | Pipelines (`L2`, `L1`, `CART`, `MLP`, `RF`, `XGBoost`, `LightGBM`) e execução completa |
| `src/evaluate.py`, `src/plots.py`, `src/sensitivity.py` | Métricas, Viés²–Variância, bootstrap pareado, calibração, Bayes e interpretabilidade |
| `notebooks/01_eda.ipynb`, `notebooks/02_pipeline_completo.ipynb` | Análise exploratória e pipeline experimental completo |
| `reports/` | Tabelas CSV e gráficos gerados pelo pipeline |

[Enunciado](planejamento/projeto.txt) · [Planejamento](planejamento/planejamento.md) · [Relatório editável](relatorio.md) · [PDF](output/pdf/relatorio-mc846.pdf)
