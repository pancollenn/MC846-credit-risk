# Planejamento do projeto final MC846

O projeto estima o risco de inadimplência grave em dois anos com os dados Give Me Some Credit. O prazo informado no enunciado é 30 de novembro de 2026, às 23h59.

## 1. Sanidade e admissibilidade

- [x] Confirmar a origem da base, o alvo binário, N = 150.000 e d = 10.
- [x] Documentar frequência de inadimplência, valores ausentes, possíveis sentinelas e extremos.
- [x] Medir acurácia, F1 e ROC-AUC da logística sem tuning, com limiar 0,50 para métricas de classe.
- [ ] Obter confirmação da admissibilidade do dataset. A acurácia de 0,9361 excede o teto literal de 0,92. F1 de 0,2295 e ROC-AUC de 0,8163 ficam dentro do teto. A classe majoritária já representa 93,32% da base, por isso a discriminação é mais informativa para este problema.

## 2. Hipóteses e modelos

- [x] Comparar três famílias de modelos individuais, regressão logística L2, árvore CART e rede neural MLP.
- [x] Avaliar Random Forest e LightGBM como ensembles de árvores.
- [x] Registrar no relatório a previsão original de que o boosting superaria os modelos individuais e o RF. Confrontar o ganho relativo à logística com a margem de 0,005 em ROC-AUC e a previsão relativa ao RF com ROC-AUC e AP. Identificar quais critérios foram refinados na revisão após a primeira análise.

## 3. Regras de validação

- [x] Separar treino, validação e teste estratificados em 70/15/15 com semente 42. A ausência de datas impede uma validação temporal.
- [x] Aprender percentis superiores, medianas, indicadores de ausência e escalas em cada treino de fold, dentro dos pipelines. Aplicar as regras fixas de idade e sentinelas por registro.
- [x] Selecionar hiperparâmetros por ROC-AUC em cinco folds de treino. Escolher o campeão por ROC-AUC de validação, antes de usar as métricas de teste desta execução. Registrar que o estudo original já havia usado essa partição.

## 4. Comparação e diagnóstico

- [x] Exportar curva CART por profundidade e curvas dos ensembles por profundidade, número de árvores e taxa de aprendizado.
- [x] Comparar treino e validação para diagnosticar indícios de subajuste ou sobreajuste. Interpretar as diferenças à luz do mecanismo de cada modelo e da incerteza amostral.
- [x] Exportar ROC, precisão–sensibilidade, AP, Brier e intervalos bootstrap pareados para diferenças de ROC-AUC.

## 5. Decisão e interpretação

- [x] Comparar calibração do campeão e dos ensembles com um diagrama de confiabilidade e contagem por faixa.
- [x] Derivar o limiar de Bayes para FP = 1 e FN = 10. Comparar 0,50 e 1/11 com a matriz de confusão e o custo empírico.
- [x] Usar MDI para RF, ganho das divisões para LightGBM e importância por permutação na validação. Traçar PDPs do campeão e contrastar com os coeficientes logísticos.
- [x] Medir separadamente busca, ajuste final e inferência de uma observação.

## 6. Entregáveis

- [x] Versionar especificação do ambiente, lockfile, versão de Python, scripts e instruções de reprodução.
- [x] Reexecutar o pipeline com a base completa e atualizar os valores do relatório.
- [x] Exportar e conferir o PDF com as seis seções, tabelas e figuras incorporadas.

[Enunciado](projeto.txt) · [Instruções de reprodução](../README.md) · [Relatório editável](../relatorio.md) · [PDF](../output/pdf/relatorio-mc846.pdf)
