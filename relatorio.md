# Predição de inadimplência em crédito pessoal

## Relatório técnico · MC846

Instituto de Computação · Universidade Estadual de Campinas
Aprendizado de Máquina Supervisionado · 2º semestre de 2026
Docente · Prof. Dr. Marcos Medeiros Raimundo

### Resumo

Estimamos o risco de inadimplência grave em dois anos na base Give Me Some Credit. Comparamos regressão logística, CART e MLP com Random Forest e LightGBM. A escolha final usa a ROC-AUC de validação. No teste, avaliamos discriminação, calibração e o custo de decisões sob perdas assimétricas. O baseline atingiu 0,9361 de acurácia, 0,2295 de F1 e 0,8163 de ROC-AUC. A acurácia excede o teto literal de 0,92. A discussão de admissibilidade depende da aceitação da ROC-AUC como critério nessa base desbalanceada.

<!-- pagebreak -->

## 1. Contextualização e sanidade dos dados

### Pergunta de pesquisa

A partir do perfil financeiro e do histórico de pagamentos disponíveis na avaliação, qual a probabilidade de um tomador apresentar inadimplência grave nos próximos dois anos? Na tarefa supervisionada, X ∈ ℝ<sup>N×d</sup> representa os atributos antes da imputação, com N = 150.000 observações e d = 10 preditores. O alvo y ∈ {0, 1}<sup>N</sup> vale 1 quando ocorre inadimplência grave, definida pelo campo SeriousDlqin2yrs da base Give Me Some Credit [1].

Cada estimador produz uma probabilidade p(x) da classe positiva. Avaliamos a capacidade de ordenar tomadores por risco e, com uma razão de custos explícita, a utilidade da decisão binária. Da perspectiva da instituição, o falso negativo concede crédito a um futuro inadimplente. O falso positivo recusa crédito a um tomador que pagaria. O objetivo operacional é minimizar a perda esperada por tomador sob esses dois erros.

| Decisão / desfecho | Adimplente (y = 0) | Inadimplente (y = 1) |
|---|---:|---:|
| Conceder (a = 0) | 0 | 10 |
| Recusar (a = 1) | 1 | 0 |

Os valores da matriz são unidades de custo ilustrativas. A comparação assume custo constante por erro e não incorpora valor de contrato, margem, recuperações ou custos específicos de cada tomador. O alvo descreve o comportamento observado na população da base. As probabilidades precisam ser revalidadas antes de uso em uma população diferente.

### Métricas e linha de base

A ROC-AUC resume a capacidade de ranquear um caso positivo acima de um negativo. A precisão média (AP) resume a curva precisão–sensibilidade e é especialmente informativa quando os positivos são raros. A AP de referência de uma ordenação sem informação corresponde à prevalência. O Brier mede o erro quadrático médio da probabilidade. A análise no limiar usa acurácia e F1 para o gate e reporta precisão, sensibilidade e custo para a decisão.

<!-- pagebreak -->

### Variáveis e qualidade da amostra

| Atributo | Interpretação e tipo |
|---|---|
| RevolvingUtilizationOfUnsecuredLines | Utilização de crédito rotativo, razão contínua |
| age | Idade, anos inteiros |
| NumberOfTime30-59DaysPastDueNotWorse | Contagem de atrasos de 30 a 59 dias |
| DebtRatio | Razão declarada de endividamento, contínua |
| MonthlyIncome | Renda mensal informada, contínua |
| NumberOfOpenCreditLinesAndLoans | Contagem de linhas e empréstimos abertos |
| NumberOfTimes90DaysLate | Contagem histórica de atrasos de pelo menos 90 dias |
| NumberRealEstateLoansOrLines | Contagem de empréstimos e linhas imobiliárias |
| NumberOfTime60-89DaysPastDueNotWorse | Contagem de atrasos de 60 a 89 dias |
| NumberOfDependents | Contagem de dependentes |

A base tem 10.026 positivos (6,68%) e 139.974 negativos (93,32%). Renda mensal tem 29.731 valores ausentes (19,82%) e número de dependentes, 3.924 (2,62%). A mediana limita a influência dos extremos e os indicadores permitem que os modelos usem o padrão de ausência. Os dados disponíveis deixam o mecanismo de ausência em aberto.

Há um registro com idade zero e 269 ocorrências de 96/98 em cada coluna de atraso. Tratamos a idade zero como inválida e os códigos de atraso como possíveis sentinelas, preservando os registros por meio da transformação em valores ausentes. A utilização do rotativo e DebtRatio chegam a 50.708 e 329.664. Limitamos apenas a cauda superior dessas duas variáveis, no percentil 99,9 aprendido no treino de cada ajuste.

### Gate de não trivialidade

Um classificador que sempre prevê adimplente obtém 93,32% de acurácia, F1 = 0 e ROC-AUC = 0,50. A regressão logística de referência usa mediana, padronização e configuração padrão, sem busca de hiperparâmetros.

| Métrica do baseline linear em teste | Valor | Teto de 0,92 |
|---|---:|---|
| Acurácia a 0,50 | 0,9361 | Excede |
| F1 a 0,50 | 0,2295 | Dentro |
| ROC-AUC | 0,8163 | Dentro |

N e d superam os mínimos e a ROC-AUC mostra margem de ganho em discriminação. Pela leitura literal com as três métricas, a base **falha no critério de acurácia**. A desproporção de classes explica por que a acurácia isolada é inadequada para medir o desafio preditivo neste caso. A aceitação da base pelo critério de ROC-AUC requer confirmação da disciplina.

<!-- pagebreak -->

## 2. Formalismo teórico e premissas dos modelos

### Regressão logística regularizada

A logística supõe Y|X = x ∼ Bernoulli(p(x)), com log(p/(1 − p)) = β₀ + βᵀx. A estimação minimiza a soma das perdas de entropia cruzada mais uma penalidade proporcional a ‖β‖². O termo quadrático equivale, em uma interpretação MAP, a uma priori Gaussiana centrada em zero nos coeficientes penalizados. Uma penalidade L1 corresponderia à priori de Laplace. Nesta execução avaliamos L2 e ajustamos C, o inverso da força de regularização.

A especificação implica que, mantidos os demais preditores fixos, um incremento unitário tem efeito constante no logaritmo das chances. A padronização torna comparáveis as escalas da penalidade para razões, renda e contagens. Coeficientes individuais devem ser lidos como associações condicionais e podem redistribuir peso quando as três faixas de atraso são correlacionadas. Limiares de atraso e interações entre utilização e renda podem exigir uma base de funções mais rica do que o logit aditivo.

### Árvore de decisão CART

Cada folha Rⱼ atribui a todos os seus registros uma mesma probabilidade pⱼ, estimada pela proporção de positivos observada na folha. Os cortes são ortogonais e escolhidos de forma gulosa. Para a classe positiva com frequência p, a impureza de Gini é 2p(1 − p). A entropia de Bernoulli, uma alternativa na busca, equivale à perda logística média minimizada por cada proporção empírica. A redução ponderada da impureza compara um nó com sua divisão proposta.

Cortes sucessivos modelam efeitos locais e interações sem exigir escalas comuns. Uma primeira ocorrência de atraso pode separar riscos muito diferentes e definir partições úteis para um corte posterior de utilização. A profundidade e o tamanho mínimo da folha controlam a flexibilidade. O custo de complexidade acrescenta uma penalização proporcional ao número de folhas para limitar a árvore. Folhas pequenas elevam o erro de estimação de pⱼ, especialmente para eventos raros.

### Rede neural MLP

A MLP também usa saída Bernoulli e minimiza entropia cruzada com regularização L2. A predição é σ(gθ(x)), em que a rede combina transformações afins com ativações ReLU nas camadas ocultas. O logit é linear por partes e pode variar conjuntamente com vários atributos. As amostras são padronizadas e a otimização usa Adam em lotes de 512. A largura, o número de camadas e a penalidade α controlam a flexibilidade. A perda é não convexa e o ajuste pode depender da inicialização e do critério de parada.

<!-- pagebreak -->

### Random Forest e Gradient Boosting

Na floresta, cada árvore é ajustada em uma reamostra bootstrap e considera um subconjunto aleatório de atributos a cada divisão [2]. A predição agrega probabilidades de folhas. Para M previsões com variância comum σ² e correlação média ρ, a variância de sua média é σ²[ρ + (1 − ρ)/M]. A agregação reduz a parcela dependente de M. A subamostragem de atributos favorece a diversidade de cortes e pode reduzir ρ. A fórmula descreve o mecanismo sob as hipóteses dadas, enquanto a relevância de ρ depende dos dados e do ajuste.

No boosting, cada etapa adiciona ao escore uma árvore com peso η. Para o logit F e a perda logística, o gradiente negativo por exemplo é y − σ(F). O LightGBM usa informação de primeira e segunda ordem para ajustar os incrementos e cresce as folhas segundo ganhos locais [3, 4]. Profundidade, número de folhas, subamostragem, regularização e taxa de aprendizado restringem o processo. Mais etapas podem reduzir erro de aproximação, com possibilidade de aumentar erro fora da amostra se o ajuste começar a absorver ruído.

### Hipótese e critérios de avaliação

A hipótese registrada no projeto original atribui parte do erro da logística à restrição aditiva. Espera-se que CART tenha capacidade para aprender degraus, porém apresente maior sensibilidade à amostra quando muito profunda. A previsão original foi de superioridade do boosting sobre os modelos individuais e a floresta em ROC-AUC e AP. Em erro quadrático, o erro esperado de uma probabilidade estimada pode ser decomposto em viés ao quadrado, variância entre treinos e ruído de Bernoulli. Essa identidade orienta a interpretação, enquanto ROC-AUC mede discriminação.

A revisão operacionaliza o ganho relevante de LightGBM sobre a logística como ΔROC-AUC > 0,005. Um intervalo pareado inteiramente acima de 0,005 sustenta esse ganho. Um intervalo inteiramente abaixo ou igual à margem evidencia que o ganho ficou aquém da expectativa. Para a previsão de vantagem sobre o RF, examinamos o sinal de ΔROC-AUC e de ΔAP e quantificamos a incerteza da diferença em ROC-AUC. Um intervalo que inclui zero deixa em aberto qual tem melhor desempenho populacional. A MLP integra a revisão como terceiro modelo individual.

A revisão reutiliza a partição de teste de um estudo já relatado. As comparações recuperam as previsões originais, mas os critérios refinados e a MLP foram adicionados após a primeira análise. Um novo conjunto externo permitiria uma confirmação prospectiva com o protocolo completo previamente fixado.

<!-- pagebreak -->

## 3. Protocolo experimental e validação estatística

### Partições e fronteira do pré-processamento

Separamos 105.000 registros de treino, 22.500 de validação e 22.500 de teste em duas divisões estratificadas pela classe, ambas com semente 42. A base não contém datas de referência nem identificadores de cliente úteis para agrupar exposições. O índice do CSV fica fora do conjunto de atributos. Renda, exposição e atrasos são interpretados como informações do perfil no momento da previsão de acordo com a descrição da base. A ausência de datas impede verificar cronologia em nível de registro.

As regras fixas de idade e sentinelas operam por linha. Dentro de cada fit, são estimados os dois percentis superiores, as medianas, as colunas indicadoras de ausência e, para a logística e a MLP, média e desvio para padronização. Na busca, cada fold ajusta suas próprias transformações a partir do treino daquele fold. Após a busca, a configuração vencedora é reajustada no treino completo. Validação e teste passam apenas por transformações já ajustadas.

### Busca e seleção

A busca aleatória usa cinco folds estratificados no treino, com embaralhamento e semente 42, e maximiza a ROC-AUC média. Cada espaço indica os valores candidatos. O orçamento controla quantas combinações de cada espaço foram executadas.

| Modelo | Espaço de busca | Candidatos |
|---|---|---:|
| Logística | C = 0,001, 0,01, 0,1, 1, 10. Penalidade L2. | 4 |
| CART | Gini ou entropia. Profundidade 4, 6, 8, 10 ou livre. Mínimo de divisão 20 ou 50. Mínimo de folha 10, 20 ou 50. Poda 0, 0,0005 ou 0,001. | 6 |
| MLP | Camadas (16), (32) ou (32, 16). α = 0,001 ou 0,01. | 6 |
| RF | 100, 150 ou 200 árvores. Profundidade 8, 10 ou 14. Folha mínima 10 ou 20. Atributos por corte √d ou 40%. | 4 |
| LightGBM | 150 ou 250 árvores. η = 0,03, 0,05 ou 0,10. Profundidade 4, 5 ou 6. 15 ou 31 folhas. Fração de linhas 0,8 ou 1,0. | 6 |

O campeão é o maior ROC-AUC na **validação**, com empates exatos resolvidos pela ordem declarada dos modelos. A pontuação de teste apenas descreve o desempenho das configurações já escolhidas nesta revisão. A busca é limitada e os resultados não implicam que os hiperparâmetros sejam os ótimos globais.

<!-- pagebreak -->

## 4. Modelagem, ensembles e decomposição de erro

### Modelos ajustados e sensibilidade da CART

| Configuração | Hiperparâmetros escolhidos | AUC CV |
| --- | --- | --- |
| Logística | C = 0,001. | 0,8128 |
| CART | divisão mín. = 50. folha mín. = 20. prof. = 8. critério = gini. poda = 0,0. | 0,8437 |
| MLP | camadas = 32 × 16. α = 0,001. | 0,8531 |
| RF | árvores = 200. folha mín. = 10. atributos por corte = sqrt. prof. = 14. | 0,8618 |
| LightGBM | fração de linhas = 0,8. folhas = 15. árvores = 250. prof. = 4. η = 0,05. | 0,8629 |

O ajuste final da logística terminou em 13 iterações. A MLP chegou a 92 épocas no ajuste final. O teto é de 100 épocas, e a busca emitiu avisos de convergência para configurações que atingiram esse limite. CART e ensembles seguiram os critérios de parada e limites de crescimento especificados.

Na curva de validação da CART, a árvore de profundidade 2 obteve ROC-AUC 0,7793 na validação. O máximo ocorreu em profundidade 8 com 0,8562. Na profundidade 22, a AUC de treino foi 0,9383 e a de validação foi 0,7785, um padrão compatível com sobreajuste na árvore mais profunda.

![Curva de validação da CART em função da profundidade](reports/02_cart_depth_curve.png)

A diferença entre treino e validação sinaliza quanto desempenho aparente deixa de se repetir em novos registros da mesma base. Cada valor compara duas amostras e um mesmo ajuste. A decomposição de viés e variância exigiria múltiplas amostras de treino e uma definição do preditor verdadeiro ou procedimento controlado de estimação. A floresta melhora em cerca de 0,0145 de AUC sobre a CART em teste. O resultado é compatível com estabilização de árvores por agregação, embora os modelos também tenham profundidades e regras de divisão diferentes. Já a MLP melhora em 0,0420 sobre a logística, reforçando a hipótese de que funções mais flexíveis capturam sinal adicional.

<!-- pagebreak -->

### Sensibilidade dos ensembles

![Sensibilidade ao número de árvores em Random Forest e LightGBM](reports/05_sensitivity_n_estimators.png)

![Sensibilidade à profundidade máxima em Random Forest e LightGBM](reports/05_sensitivity_max_depth.png)

![Sensibilidade do LightGBM à taxa de aprendizado](reports/05_sensitivity_learning_rate.png)

Na floresta, a ROC-AUC de validação sobe com as primeiras dezenas de árvores e se estabiliza em torno de 0,871. Esse platô é compatível com ganhos decrescentes da agregação. Aumentar a profundidade até 14 eleva muito a AUC de treino, enquanto a validação atinge o máximo perto de profundidade 10.

Para o LightGBM, a validação estabiliza perto de 150 árvores. Com 150 árvores fixas, η = 0,05 obteve a melhor validação da grade diagnóstica. A taxa 0,20 aumentou a AUC de treino e reduziu a de validação. Ao variar a profundidade com 100 árvores e 31 folhas máximas, a validação atingiu o pico em profundidade 6. As curvas usam configurações controladas e ilustram a sensibilidade à capacidade. Os resultados são compatíveis com redução de viés ao adicionar árvores e aumento de sobreajuste nas configurações mais flexíveis.

<!-- pagebreak -->

## 5. Resultados, calibração, decisão e trade-offs

### Discriminação no teste

| Modelo | AUC treino | AUC val. | AUC teste | IC 95% AUC | AP teste | Brier | Gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logística | 0,8131 | 0,8222 | 0,8224 | 0,810 a 0,835 | 0,3602 | 0,0524 | -0,0091 |
| CART | 0,8598 | 0,8548 | 0,8573 | 0,847 a 0,867 | 0,3655 | 0,0502 | 0,0050 |
| MLP | 0,8649 | 0,8658 | 0,8644 | 0,855 a 0,875 | 0,3827 | 0,0496 | -0,0009 |
| RF | 0,9122 | 0,8709 | 0,8718 | 0,863 a 0,881 | 0,4066 | 0,0487 | 0,0413 |
| LightGBM | 0,8753 | 0,8711 | 0,8717 | 0,862 a 0,881 | 0,4133 | 0,0485 | 0,0042 |

AP representa a precisão média da curva PR. IC 95% percentil por bootstrap estratificado de 1.000 reamostragens, com os mesmos índices para todos os modelos. Os intervalos estimam a incerteza da amostra de teste com os modelos fixos.

| Comparação de ROC-AUC | Diferença | IC inferior | IC superior |
| --- | --- | --- | --- |
| LightGBM − Regressão Logística | 0,0492 | 0,0407 | 0,0568 |
| LightGBM − Random Forest | -0,0001 | -0,0020 | 0,0017 |

![Curva ROC no teste](reports/02_roc_curves.png) ![Curva precisão–sensibilidade no teste](reports/02_pr_curves.png)

O intervalo do ganho sobre a logística fica inteiramente acima de 0,005. O intervalo da diferença para a floresta inclui zero. A superioridade em ROC-AUC fica em aberto. O LightGBM obteve AP 0,4133 e o RF obteve 0,4066. O gap de ROC-AUC entre treino e validação foi 0,0413 no RF e 0,0042 no LightGBM.

<!-- pagebreak -->

### Calibração das probabilidades

O diagrama compara a probabilidade média prevista com a taxa de inadimplência observada em cada uma de dez faixas de largura fixa. O Brier, média de (p − y)², mede qualidade probabilística agregada. Diferenças nesse escore também refletem discriminação e resolução. As frequências por faixa estão em reports/05_reliability_diagram.csv. Faixas vazias são omitidas e faixas com poucos casos podem apresentar grande erro amostral.

![Diagrama de calibração em teste com dez faixas de largura fixa](reports/05_reliability_diagram.png)

O campeão foi LightGBM, com Brier de 0,0485. Na faixa com média prevista mais próxima de 1/11, a probabilidade média foi 13,7% e a frequência observada foi 15,3% (n = 1,809). Na última faixa ocupada, a média prevista foi 93,2% e a frequência foi 100,0% (n = 1). Esses valores indicam onde as probabilidades se aproximam dos desfechos e onde há pouco suporte para avaliar a cauda.

Todos os modelos avaliados fornecem probabilidades. O trabalho avalia as saídas diretas. Um experimento futuro pode ajustar uma transformação sigmoide ou isotônica em um conjunto de calibração reservado e medir, em um teste novo, se o ajuste melhora Brier, erro em torno do limiar e custo operacional.

<!-- pagebreak -->

### Risco de Bayes com erros assimétricos

Ao recusar, o erro ocorre quando Y = 0, com risco condicional 1 × (1 − p). Ao conceder, ocorre quando Y = 1, com risco condicional 10 × p. Portanto, a decisão de risco mínimo recusa quando 1 − p ≤ 10p, ou seja, p ≥ 1/11. O limiar de 0,50 corresponde a custos simétricos de erro quando a probabilidade é correta. Aplicamos os dois limiares às probabilidades estimadas e medimos a perda observada, (FP + 10 × FN)/N, em unidades por registro.

| Estimador | Limiar | FP | FN | Sens. | Precisão | Custo |
| --- | --- | --- | --- | --- | --- | --- |
| Logística | 0,50 | 143 | 1290 | 14,2% | 59,9% | 0,5797 |
| Logística | 1/11 | 1660 | 692 | 54,0% | 32,8% | 0,3813 |
| CART | 0,50 | 236 | 1216 | 19,1% | 55,0% | 0,5509 |
| CART | 1/11 | 2158 | 566 | 62,4% | 30,3% | 0,3475 |
| MLP | 0,50 | 185 | 1244 | 17,3% | 58,4% | 0,5611 |
| MLP | 1/11 | 3130 | 445 | 70,4% | 25,3% | 0,3369 |
| RF | 0,50 | 151 | 1247 | 17,1% | 63,0% | 0,5609 |
| RF | 1/11 | 3142 | 412 | 72,6% | 25,8% | 0,3228 |
| LightGBM | 0,50 | 196 | 1195 | 20,5% | 61,2% | 0,5398 |
| LightGBM | 1/11 | 3007 | 418 | 72,2% | 26,5% | 0,3194 |

Para LightGBM, o custo por registro passou de 0,5398 a 0,3194. Os casos de inadimplência não sinalizados passaram de 1195 a 418, com aumento de 196 a 3007 falsos positivos.

### Custo de ajuste, inferência e explicabilidade

| Modelo | Busca (s) | Ajuste (s) | Inferência (ms) |
| --- | --- | --- | --- |
| Logística | 2,7 | 0,13 | 2,18 |
| CART | 10,8 | 0,37 | 2,16 |
| MLP | 177,5 | 9,73 | 2,23 |
| RF | 75,0 | 4,73 | 27,99 |
| LightGBM | 14,5 | 0,53 | 2,59 |

A coluna de busca inclui todos os candidatos, os cinco folds e o reajuste no treino completo. A coluna de ajuste mede apenas o reajuste final. A inferência é a mediana de 30 chamadas de predict_proba para uma linha, após aquecimento, incluindo o pré-processamento. A medição foi feita no ambiente local com limite de quatro threads nas bibliotecas numéricas. Os tempos dependem do hardware, tamanho do lote e carga da máquina.

A logística é a mais direta para explicar contribuições no logit. As árvores individuais permitem seguir uma trajetória até a folha. A floresta e o boosting combinam muitos cortes e exigem inspeção agregada e validação adicional para justificar ações em nível individual.

<!-- pagebreak -->

### Interpretabilidade dos ensembles e do campeão

O MDI da floresta soma reduções ponderadas de impureza. A medida interna do LightGBM soma o ganho das divisões, conforme o seu objetivo regularizado. Ambas vêm do ajuste e podem favorecer variáveis com muitas oportunidades de corte. A permutação mede a queda de ROC-AUC na validação após embaralhar uma coluna original, com dez repetições. Indicações de ausência aparecem separadamente na importância interna, enquanto a permutação de uma coluna embaralha em conjunto valores observados e ausências. As figuras mostram as seis primeiras posições. Os CSVs preservam os rankings completos.

| Modelo | 1º | 2º | 3º |
| --- | --- | --- | --- |
| RF · MDI | Atrasos de 90 dias ou mais | Utilização do rotativo | Atrasos de 60 a 89 dias |
| RF · Permutação | Utilização do rotativo | Atrasos de 90 dias ou mais | Atrasos de 30 a 59 dias |
| LightGBM · Ganho | Utilização do rotativo | Atrasos de 90 dias ou mais | Atrasos de 30 a 59 dias |
| LightGBM · Permutação | Utilização do rotativo | Atrasos de 90 dias ou mais | Atrasos de 30 a 59 dias |

![Importância interna do Random Forest](reports/05_internal_random_forest.png) ![Queda de ROC-AUC após permutação no Random Forest](reports/05_permutation_random_forest.png)

![Ganho das divisões no LightGBM](reports/05_internal_gradient_boosting.png) ![Queda de ROC-AUC após permutação no LightGBM](reports/05_permutation_gradient_boosting.png)

Os dois atributos líderes coincidem entre as métricas. No RF, o rotativo passa do segundo lugar em MDI para o primeiro em permutação, mantendo destaque fora do treino. Os três primeiros do LightGBM coincidem também em ordem.

<!-- pagebreak -->

### Dependência parcial e comparação com o modelo linear

A dependência parcial de um atributo substitui seu valor por um mesmo ponto da grade para cada caso de referência e calcula a média das probabilidades resultantes. Usamos 2.000 registros de validação amostrados com semente 42 e os dois primeiros atributos de acordo com a permutação do campeão. O gráfico mostra a resposta do modelo na escala de probabilidade. Como a substituição pode criar combinações raras de atributos correlacionados, os efeitos são descritivos do modelo.

![Dependência parcial para os dois atributos mais influentes do campeão](reports/05_pdp_top2_features.png)

**Utilização do rotativo.** O maior passo na grade ocorre de 1,00 a 1,11, com a probabilidade média passando de 11,8% a 17,6%. O coeficiente logístico padronizado é 0,006.

**Atrasos de 90 dias ou mais.** O maior passo na grade ocorre de 0,00 a 1,00, com a probabilidade média passando de 5,2% a 17,4%. O coeficiente logístico padronizado é 0,384.

Na logística, cada coeficiente determina variação constante no logit por desvio padrão do atributo. Nos ensembles, a diferença entre passos depende dos cortes e dos valores dos outros atributos.

## 6. Conclusão e diagnóstico crítico

**LightGBM foi escolhido pela validação** (ROC-AUC 0,8711). Obteve ROC-AUC 0,8717 e AP 0,4133 no teste. O LightGBM obteve ROC-AUC menor e AP maior que o RF. O intervalo do ganho sobre a logística fica inteiramente acima de 0,005. O intervalo da diferença para a floresta inclui zero. A superioridade em ROC-AUC fica em aberto. Para o campeão, o custo com o limiar derivado da matriz de perdas foi 0,3194, frente a 0,5398 com o corte em 0,50. A acurácia do baseline permanece acima do teto literal do enunciado.

A base é histórica, com apenas dez preditores e sem datas ou identificadores úteis para validar a generalização temporal e a independência por tomador. Há 646 linhas que repetem algum vetor de atributos bruto após a primeira ocorrência. Perfis idênticos podem corresponder a pessoas diferentes, e o particionamento estratificado por linha não garante separação de clientes. A razão de custos é ilustrativa e permanece constante para todos os contratos. Trabalhos futuros incluem validação temporal, validação em uma população recente de crédito e análise dos custos específicos por contrato.

<!-- pagebreak -->

## Referências e reprodução

1. Kaggle. [Give Me Some Credit, dados da competição](https://www.kaggle.com/competitions/GiveMeSomeCredit/data).
2. Breiman, L. (2001). [Random Forests](https://doi.org/10.1023/A:1010933404324). Machine Learning 45, 5–32.
3. Friedman, J. H. (2001). [Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451). The Annals of Statistics 29, 1189–1232.
4. Ke, G. et al. (2017). [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). NeurIPS 30.

Os comandos uv sync --locked e uv run --locked python src/main.py reproduzem as tabelas e figuras em reports/. A execução utilizou Python 3.12.16, scikit-learn 1.9.1 e LightGBM 4.7.0. O SHA-256 do CSV utilizado está no README.
