# MC846 · Predição de risco de crédito

Projeto final de Aprendizado de Máquina Supervisionado na Unicamp. A tarefa estima a probabilidade de inadimplência grave nos próximos dois anos com os dados [Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit/data).

O estudo compara regressão logística regularizada, CART, MLP, Random Forest e LightGBM. A acurácia de 0,9361 da logística sem ajuste excede o teto literal de 0,92 do enunciado. O F1 é 0,2295 e a ROC-AUC é 0,8163. O relatório discute o impacto do desbalanceamento sobre a interpretação desse critério.

## Reprodução

1. Obtenha o arquivo `cs-training.csv` da competição e coloque-o em `data/cs-training.csv`. O conjunto de teste oficial do Kaggle não é necessário. A partição de teste do estudo vem do CSV rotulado.
2. Instale o [uv](https://docs.astral.sh/uv/getting-started/installation/) e, a partir da raiz do repositório, execute:

```sh
uv sync --locked
uv run --locked python src/main.py
```

O SHA-256 da [cópia pública usada na revisão](https://github.com/wang-weishuai/GiveMeSomeCredit/blob/main/cs-training.csv) é `1bd46da486a5708c58c7b01a034fae2a13b327f6f7b62ea7ba4fe3b5824b24ac`. O arquivo de dados fica fora do controle de versão.

Para rodar somente a auditoria e o baseline ou abrir o notebook de apoio:

```sh
uv run --locked python src/sanitization.py
uv run --locked jupyter lab
```

## Fluxo e saídas

O pipeline estratifica os dados em treino, validação e teste, com semente 42. O corte no percentil 99,9, a imputação e o escalonamento são ajustados dentro dos folds de treino. A busca usa ROC-AUC e o campeão é definido pela ROC-AUC na validação. Os tempos variam com a máquina.

| Caminho | Conteúdo |
|---|---|
| `src/sanitization.py`, `src/data.py` | Sanidade, baseline, transformações e divisão |
| `src/models.py`, `src/main.py` | Configurações de modelos e execução dos experimentos |
| `src/evaluate.py`, `src/plots.py`, `src/sensitivity.py` | Métricas, bootstrap, visualizações e interpretabilidade |
| `reports/01_*` | Auditoria e métricas do baseline |
| `reports/02_*` | Comparação, configuração escolhida, custos, benchmark e intervalos |
| `reports/05_*` | Curvas de sensibilidade, calibração, importâncias, coeficientes e PDPs |

[Enunciado](planejamento/projeto.txt) · [Planejamento](planejamento/planejamento.md) · [Relatório editável](relatorio.md) · [PDF](output/pdf/relatorio-mc846.pdf)
