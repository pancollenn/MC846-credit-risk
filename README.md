# MC846 · Predição de risco de crédito

Projeto final de Aprendizado de Máquina Supervisionado na Unicamp. A tarefa estima a probabilidade de inadimplência grave nos próximos dois anos com os dados [Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) ($N = 150.000$, $d = 10$, prevalência de $6,68\%$).

O estudo compara modelos individuais — Regressão Logística L2 (Ridge) e L1 (Lasso), Árvore de Decisão CART e Rede Neural MLP — contra *ensembles* de árvores — Random Forest (*Bagging*), XGBoost e LightGBM (*Gradient Boosting*). A acurácia de $0,9361$ do baseline linear sem ajuste excede o teto literal de $0,92$ devido ao forte desbalanceamento da base ($93,32\%$ adimplentes), enquanto F1 ($0,2295$) e ROC-AUC ($0,8163$) ficam dentro do limite. O relatório discute o impacto desse desbalanceamento sobre o critério de admissibilidade.

## Reprodução

1. Obtenha o arquivo `cs-training.csv` da competição e coloque-o em `data/cs-training.csv`. O conjunto de teste oficial do Kaggle não é necessário. A partição de teste do estudo vem do CSV rotulado.
2. Instale o [uv](https://docs.astral.sh/uv/getting-started/installation/) e, a partir da raiz do repositório, execute:

```sh
uv sync --locked
uv run --locked python src/main.py
```

O SHA-256 da [cópia pública usada na revisão](https://github.com/wang-weishuai/GiveMeSomeCredit/blob/main/cs-training.csv) é `1bd46da486a5708c58c7b01a034fae2a13b327f6f7b62ea7ba4fe3b5824b24ac`. O arquivo de dados fica fora do controle de versão.

Para rodar somente a auditoria e o baseline ou abrir os notebooks interativos:

```sh
uv run --locked python src/sanitization.py
uv run --locked jupyter lab
```

## Fluxo e saídas

O pipeline estratifica os dados em treino ($70\% = 105.000$), validação ($15\% = 22.500$) e teste ($15\% = 22.500$), com semente `42`. O corte no percentil $99,9$, a imputação por mediana (com indicadores de ausência) e o escalonamento são ajustados exclusivamente dentro dos folds de treino. A busca usa ROC-AUC e o campeão é definido pela ROC-AUC na validação.

| Caminho | Conteúdo |
|---|---|
| `src/sanitization.py`, `src/data.py` | Sanidade, baseline, transformações e divisão estratificada |
| `src/models.py`, `src/main.py` | Pipelines (Logística L2/L1, CART, MLP, RF, XGBoost, LightGBM) e execução completa |
| `src/evaluate.py`, `src/plots.py`, `src/sensitivity.py` | Métricas, decomposição Viés²–Variância, bootstrap pareado, calibração pós-ajuste, curva de Bayes e interpretabilidade |
| `notebooks/01_eda.ipynb`, `notebooks/02_pipeline_completo.ipynb` | Análise exploratória detalhada e pipeline experimental reproduzível |
| `reports/01_*` | Auditoria, gráficos de EDA e métricas do baseline |
| `reports/02_*` | Comparação, decomposição Viés²–Variância, calibração, custos de Bayes, tuning e bootstrap |
| `reports/05_*` | Curvas de sensibilidade, confiabilidade, importâncias (MDI/gain/MDA), contraste linear e PDPs |

[Enunciado](planejamento/projeto.txt) · [Planejamento](planejamento/planejamento.md) · [Relatório editável](relatorio.md) · [PDF](output/pdf/relatorio-mc846.pdf)
