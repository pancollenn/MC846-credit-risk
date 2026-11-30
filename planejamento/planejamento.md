# Planejamento do projeto final MC846

O projeto estima o risco de inadimplência grave em dois anos com os dados *Give Me Some Credit*. O prazo informado no enunciado é 30 de novembro de 2026, às 23h59.

## 1. Sanidade e admissibilidade

- [x] Confirmar a origem da base, o alvo binário, $N = 150.000$ e $d = 10$.
- [x] Documentar frequência de inadimplência ($6,68\%$), valores ausentes, sentinelas (`96`/`98`) e extremos.
- [x] Medir acurácia ($0,9361$), F1 ($0,2295$) e ROC-AUC ($0,8163$) da logística sem tuning, com limiar $0,50$.
- [x] Documentar e justificar a admissibilidade do dataset sob desbalanceamento severo ($93,32\%$ negativos): a acurácia excede $0,92$ apenas pela prevalência majoritária, enquanto F1 e ROC-AUC ficam abaixo do teto e mostram ampla margem de ganho preditivo ($+0,056$ em ROC-AUC pelos *ensembles*).

## 2. Hipóteses e modelos

- [x] Comparar três famílias individuais: Regressão Logística regularizada (L2 Ridge e L1 Lasso), Árvore CART e Rede Neural MLP (com convergência completa via Adam).
- [x] Avaliar Random Forest (*Bagging*), XGBoost e LightGBM (*Gradient Boosting*) como *ensembles* de árvores.
- [x] Registrar e testar a hipótese de viés vs. variância e confrontar o ganho frente à logística ($\Delta\text{ROC-AUC} > 0,005$) e ao Random Forest via bootstrap pareado (ROC-AUC e PR-AUC).

## 3. Regras de validação

- [x] Separar treino ($70\%$), validação ($15\%$) e teste ($15\%$) estratificados com semente `42`.
- [x] Aprender percentis superiores (`p99.9`), medianas, indicadores de ausência e escalas exclusivamente em cada treino de fold/pipeline.
- [x] Selecionar hiperparâmetros por ROC-AUC em 5 folds estratificados no treino e escolher o campeão pela ROC-AUC de validação (`XGBoost`, $0,8714$).

## 4. Comparação, decomposição de erro e diagnóstico

- [x] Exportar curva CART por profundidade ($2$ a $22$) e curvas dos ensembles por `max_depth`, `n_estimators` e `learning_rate`.
- [x] Executar decomposição empírica Viés²–Variância via reamostragem bootstrap ($B=25$) comprovando a redução de variância do Random Forest ($97,7\%$ vs. CART profunda) e redução de viés do Boosting.
- [x] Exportar ROC, Precision–Recall, Brier Score, ECE e intervalos bootstrap pareados (1.000 reamostragens) para ROC-AUC e PR-AUC.

## 5. Decisão, calibração e interpretação

- [x] Comparar calibração direta (diagrama de confiabilidade, Brier e ECE) e avaliar calibração pós-ajuste (Platt Scaling e Regressão Isotônica na validação $\to$ teste).
- [x] Derivar o limiar de Bayes $\tau^* = 1/11$ para $C_{\text{FP}} = 1$ e $C_{\text{FN}} = 10$, comparar $\tau = 0,50$ vs. $\tau^* = 1/11$ e traçar a curva empírica de custo operacional.
- [x] Comparar MDI / ganho interno vs. permutação (MDA), traçar PDPs do campeão e contrastar visualmente os coeficientes padronizados da Regressão Logística com o ranking MDA.
- [x] Medir separadamente busca, ajuste final e inferência de uma observação.

## 6. Entregáveis

- [x] Versionar ambiente via `uv` (`pyproject.toml`, `uv.lock`, `.python-version`), scripts modulares e notebooks (`01_eda.ipynb`, `02_pipeline_completo.ipynb`) 100% executados.
- [x] Atualizar `relatorio.md` com todos os novos resultados, tabelas e figuras geradas.
- [x] Compilar e conferir o PDF final (`output/pdf/relatorio-mc846.pdf`) com as 6 seções, equações, tabelas e figuras incorporadas.

[Enunciado](projeto.txt) · [Instruções de reprodução](../README.md) · [Relatório editável](../relatorio.md) · [PDF](../output/pdf/relatorio-mc846.pdf)
