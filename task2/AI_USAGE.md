# Resumo de Uso de IA no Projeto

## Ferramentas usadas:
- GPT
- Claude

## Parte do Diagnóstico das Séries:

### P1:
- **Prompt:** Formas de gerar os gráficos da ACF e PACF para as 3 Séries.
- **Sugestão:** Usar a biblioteca **statsmodels**, mais especificamente **from statsmodels.graphics.tsaplots import plot_acf, plot_pacf**.

### P2:
- **Prompt:** Ajuda para escrever o código para os gráficos.
- **Sugestão:** Nos forneceu uma função chamada **diagnostico()** que plota os gráficos para as análises.

## Parte da comparação do SARIMA:

- **Prompt:** Correção e sugestões de melhoria para o texto.
- **Sugestão:** Nos forneceu o texto corrigido e algumas sugestões para melhorá-lo, como a inclusão da tabela com o percentual de decrescimento do SARIMA em relação às baselines.



### Erros dela:
- Os gráficos de ACF/PACF não marcavam os lags sazonais. Ajustamos a função para que os gráficos contivessem linhas verticais em 7, 14, ...

## Responsabilidade:
O grupo revisou, executou e entendeu todo o código e o texto entregues, e responde integralmente pelo conteúdo deste repositório.

---

# Task 2

## Ferramentas usadas
- Claude (Claude Code, no VS Code)

## Onde ajudou
- **Organização do repositório:** congelar as linhas da Task 1 (`carregar_task1()`), trocar `import *` por imports explícitos e renomear este arquivo para `AI_USAGE.md`, nome que o check procura.
- **Features (`features.py`):** montar a tabela da estratégia direta com calendário, eventos, SNAP, preço padronizado com o treino e lags de 28 dias ou mais. A tabela tem um `assert` que impede usar y da validação.
- **Modelo linear (`linear.py`):** OLS por série, previsão dos 28 dias e figura de previsão.
- **Texto:** primeira versão da seção da Task 2 no README, com a comparação do linear contra o naive sazonal e o SARIMA.
- **Rede (`rede.py`):** Rede Neural MLP por série, previsão dos 28 dias.

## Prompts representativos
1. "Leia os arquivos, o projeto e os enunciados para se ambientar e entender o que precisamos fazer."
2. "Antes, você sugere que alteremos alguma coisa que herdamos da task1 para melhorar?"
3. "Vamos fazer o modelo linear". A IA perguntou a regressão, a estratégia e as features; escolhemos OLS e a estratégia direta com lags ≥ 28, e pedimos a recomendação de features.
4. "Now I want you to build a function boosting(train, val, cov) which fits a boosting model in this dataset, its a time series data type, so dont shuffle the datapoints." A IA montou a função "boosting()". 
5. "Quero fazer a rede da Task 2. Com base no nosso `features.py` (31 colunas, ~1.830 linhas por série, estratégia direta), me diga qual tipo de rede usar e como definir os hiperparâmetros sem usar a validação, já que o enunciado proíbe escolher pelo erro dos 28 dias."



## Erros da IA que o grupo corrigiu
- **Linhas da Task 1 reescritas.** Para testar a reprodutibilidade, a IA rodou o `main.py`, que reajustava o SARIMA e sobrescreveu o `previsoes_validacao.csv`, o `metricas.csv` e as figuras entregues; o refit mudava o `yhat` do SARIMA na terceira casa decimal. Restauramos os arquivos pelo git e mudamos o `main.py` para reaproveitar as linhas entregues da Task 1. O refit ficou atrás de `--refazer-task1`.
- **Perda de precisão ao reler o CSV.** A primeira versão de `carregar_task1()` lia o CSV com o parser de float padrão do pandas, que perde o último dígito. Rodar o `main.py` reescrevia 66 linhas da Task 1. O `git diff` mostrou o problema e a correção foi `float_precision="round_trip"`.

## Ajustes do checklist da A2

### Onde ajudou
- **Backtest (`backtest.py`, `selecao.py`):** 7 origens dentro do treino, a regra da margem de 1% e a separação entre `selecao.py` (escolhas, lento) e `main.py` (só lê `selecao/escolhas.json`).
- **SARIMA (`sarima.py`):** `d` sequencial por ADF e KPSS depois da diferença sazonal, grade automática por AIC só com `d` e `D` fixos, coeficientes e raízes declarados.
- **Linear, árvore e rede:** OLS direto contra recursivo e Ridge/Lasso com `StandardScaler`; grade de boosting e floresta; grade de MLPs e de redes sequenciais (GRU/LSTM em PyTorch).

### Prompts representativos
1. "Não podemos escolher o modelo por aic/bic alterando a diferenciação. Escolher sarima: dado uma diferenciação, verificar se precisamos de uma outra diferenciação parcial (d). d=0, d=1, ..... até der certo. Como você sugere que alteremos isso?"
2. Anexamos o checklist da A2 e pedimos: "Use também com base essas sugestões." A IA cruzou cada item com o código, propôs uma branch por ajuste e perguntou a ordem e o escopo.

### Erros da IA que o grupo corrigiu
- **Raízes do MA com a parte sazonal.** Para descartar modelos com raízes AR e MA que se cancelam, a IA usou `res.maroots` do statsmodels. Ele devolve as raízes do polinômio MA completo, já multiplicado pelo sazonal, que fica perto de 1 sempre que $\Theta$ é grande. O teste do MA era sempre verdadeiro. Conferimos com um polinômio calculado à mão e passamos a montar só a parte não sazonal a partir de φ e θ.
- **Regra fraca demais.** A primeira regra só descartava AR e MA que quase se cancelavam (as duas raízes < 1,05). Em HOBBIES passou um `(2,0,1)` com raiz AR de 1,010, o mesmo `d = 1` disfarçado. Trocamos por uma regra direta: raiz AR < 1,05 fica fora. A mudança foi feita olhando só o treino.

## Responsabilidade
O grupo revisou, executou e entendeu todo o código e o texto da Task 2 e responde integralmente pelo que entregou. Toda escolha (ordem do SARIMA, colunas, estratégia, família e hiperparâmetros) foi feita só com o treino, e a validação apenas publica o resultado.
