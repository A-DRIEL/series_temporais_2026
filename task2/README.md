# Trabalho de Séries Temporais

Para rodar (a partir desta pasta):

```shell
python -m pip install -r requirements.txt
python main.py
```

O `main.py` ajusta todos os modelos só com o treino e regrava `previsoes_validacao.csv`, `metricas.csv` e as figuras. Com `--diagnostico`, refaz também as figuras de diagnóstico.

As escolhas (ordem do SARIMA e hiperparâmetros das classes da Task 2) ficam gravadas em `selecao/escolhas.json` e saem de `selecao.py`. Esse script usa só o treino e não lê a validação. Ele demora mais, por isso fica separado; para refazer as escolhas:

```shell
python selecao.py                    # todas as famílias
python selecao.py --familias sarima  # uma só
```

Check público da Task 2 (padrão `--ate rede`; aceita `--ate linear` ou `--ate arvore`):

```shell
python checks/check_task2.py --submission .
```

## Figuras

Todas as figuras ficam em `figuras/`, numa subpasta por etapa. As figuras dos modelos seguem o padrão `<modelo>_<tipo>_<série>.png`, por exemplo `linear_previsao_FOODS.png`.

| Pasta | Conteúdo |
|---|---|
| `diagnostico/` | série no tempo com ACF/PACF (`diagnostico_*.png`) e ACF/PACF depois da diferença sazonal (`acf_pacf_dif7_*.png`) |
| `baselines/` | previsões dos quatro baselines (`baselines_previsao_*.png`) |
| `sarima/` | previsão (`sarima_previsao_*.png`) e resíduos no treino (`sarima_residuos_*.png`) |
| `linear/` | previsão (`linear_previsao_*.png`) e resíduos no treino (`linear_residuos_*.png`) |
| `arvore/` | previsão (`arvore_previsao_*.png`) e resíduos no treino (`arvore_residuos_*.png`) da classe árvore (`boosting` ou `arvore` no CSV) |
| `rede/` | previsão (`rede_previsao_*.png`) e resíduos no treino (`rede_residuos_*.png`) |
| `sarimax/` | previsão (`sarimax_previsao_*.png`) e resíduos no treino (`sarimax_residuos_*.png`) |
| `metricas/` | MAE, RMSE e MASE de todos os modelos na validação, um painel por série (`metricas_mae.png`, `metricas_rmse.png`, `metricas_mase.png`) |

Um modelo novo salva as figuras na própria subpasta, com `pasta_figuras("<modelo>")` (definida em `config.py`), que cria a pasta se ela ainda não existir.

# Task 1

## Diagnóstico dos dados

### FOODS
- **Tendência:** sobe até um pico em meados de 2013 ($\sim 3400$ na média móvel) e depois cai devagar até $\sim 2600\text{–}3000$. O padrão anual é parecido com o do store_total, o que faz sentido: FOODS é a maior parte das vendas. O ADF também não rejeita no nível ($p = 0{,}15$).

- **Sazonalidade $m = 7$:** forte, com picos de ACF de $\sim 0{,}75\text{–}0{,}8$ a cada $7$ dias. Depois da diferença, o padrão é igual ao do total: $\text{AR}(1)$ + $\text{MA}(1)$ sazonal. O ciclo mensal (defasagens $28\text{–}32$, $\approx 0{,}33$) é mais forte do que no total, o que combina com o efeito SNAP, que pesa mais em alimentos.

- **Outliers:** os zeros de Natal e quedas pontuais no fim de novembro.

### STORE_TOTAL

- **Tendência:** sobe de $\sim 3000$ (2011) para $\sim 4500$ (meados de 2013) e depois fica estável entre $4200$ e $4700$. Há um padrão anual leve, com pico no meio do ano e queda na virada do ano. O ADF não rejeita raiz unitária no nível ($p = 0{,}25$).

- **Sazonalidade $m = 7$:** muito forte. A ACF tem picos de $\sim 0{,}8$ nas defasagens $7, 14, \dots, 56$ e eles quase não caem, o que pede a diferença sazonal $D = 1$. Depois de $(1 - B^7)$:
    - nas defasagens $1\text{–}4$ a ACF cai aos poucos e a PACF corta na $1$, o que sugere um $\text{AR}(1)$ não sazonal;
    - na defasagem $7$ há um pico isolado ($\approx -0{,}45$) e a PACF cai nas defasagens $7, 14, 21, 28$, o que indica um $\text{MA}(1)$ sazonal ($Q = 1$).
    - Há também uma elevação nas defasagens $26\text{–}33$, que parece um ciclo mensal (pode ser o dia do benefício SNAP).

- **Outliers:** os $5$ zeros de Natal, mais algumas quedas para $\sim 2000\text{–}2500$ no fim de novembro, que provavelmente são o Thanksgiving


### HOBBIES

- **Tendência:** diferente das outras duas. O nível fica em $\sim 400$ em 2011–2012, cai para $\sim 300$ no fim de 2012 e salta para $\sim 450\text{–}500$ no começo de 2013 (parece uma quebra estrutural). Depois cresce devagar até $\sim 550$. O ADF dá $p = 0{,}037$, mas como o teste não lida bem com quebras de nível, esse resultado é pouco confiável.

- **Sazonalidade $m = 7$:** existe, mas é mais fraca e a série tem mais ruído. Os picos de ACF ficam em $\sim 0{,}5$, e a ACF é positiva em todas as defasagens, caindo devagar, por causa da persistência do nível. Depois da diferença:
    - a ACF tem pico de $\approx -0{,}52$ na defasagem $7$ e quase nada nas outras, ou seja, um $\text{MA}(1)$ sazonal com $\Theta$ próximo de $1$. Isso sugere que a sazonalidade semanal é quase determinística (perto de diferenciar demais);
    - na parte não sazonal há só um efeito pequeno na defasagem $1$ ($\approx 0{,}2$);
    - não há ciclo mensal.
- **Outliers:** os zeros de Natal, um pico de $\sim 950$ no fim de 2014 e quedas para $\sim 150$ no fim de novembro de 2015.


## Métricas de validação

Ao executar `python main.py`, o projeto também grava `metricas.csv` com MAE, RMSE e MASE para cada modelo (média, naive, naive sazonal, drift e SARIMA) e cada série. As métricas são calculadas nos 28 dias de validação. A escala do MASE é o MAE in-sample do naive sazonal semanal no treino, isto é, a média de `|y[t] - y[t-7]|` para todos os pares disponíveis no treino.

## Baselines 

As quatro baselines exigidas (média, naive, naive sazonal e drift) foram calculadas para o horizonte de validação (28 dias) e estão consolidadas no arquivo `previsoes_validacao.csv`. 

Analisando o comportamento das previsões geradas (`figuras/baselines/baselines_previsao_*.png`), os principais resultados observados foram:

- **Naive Sazonal ($m=7$):** Como as três séries apresentam forte sazonalidade semanal, este foi, de longe, o baseline que apresentou o melhor resultado visual. Ele conseguiu reproduzir fielmente os ciclos de dias da semana (como os picos de fim de semana), acompanhando bem de perto a série de validação real.

- **Média, Naive e Drift:** Por serem métodos que não incorporam o componente sazonal, geraram apenas projeções retilíneas (retas horizontais ou com leve inclinação). Visualmente, eles "cortam" a série no meio, falhando em capturar a variação diária. 

Esses resultados mostram que a sazonalidade é o fator predominante das séries.


## ARIMA/SARIMA

O código está em `sarima.py`. O ajuste usa só o treino (até 2016-03-27), com os $5$ zeros de Natal interpolados, e a previsão cobre os $28$ dias da validação. Nenhuma covariável foi usada.

### Como as ordens foram escolhidas

A ordem é escolhida em `sarima.selecionar()` (rodado por `python selecao.py --familias sarima`). A grade inteira, com AIC, BIC, convergência e raízes, fica em `selecao/sarima.csv`. A ordem vencedora e os coeficientes ficam em `selecao/escolhas.json`. As regras foram fixadas nesta ordem, só com o treino:

1. **$D = 1$ pelo diagnóstico.** A ACF no nível tem picos de $\sim 0{,}8$ em $7, 14, \dots$ que quase não caem (`figuras/diagnostico/diagnostico_*.png`), então usamos $D = 1$ com $m = 7$ nas três séries.
2. **$d$ por teste de estacionariedade, depois da diferença sazonal.** Começando em $d = 0$, testamos $(1 - B)^d (1 - B^7) y$ com o ADF ($H_0$: raiz unitária) e o KPSS ($H_0$: estacionária). Paramos no menor $d$ em que o ADF rejeita **e** o KPSS não rejeita, a $5\%$. Se os dois discordam, diferenciamos mais uma vez. Essa é a regra declarada para margens pequenas entre duas diferenciações.

   | Série | $d$ | ADF $p$ | KPSS $p$ | Resultado |
   |---|---|---|---|---|
   | store_total | $0$ | $3{,}5 \times 10^{-30}$ | $\ge 0{,}10$ | estacionária |
   | FOODS | $0$ | $7{,}8 \times 10^{-28}$ | $\ge 0{,}10$ | estacionária |
   | HOBBIES | $0$ | $5{,}7 \times 10^{-27}$ | $\ge 0{,}10$ | estacionária |

   O statsmodels trunca o $p$ do KPSS em $0{,}10$; a estatística fica abaixo do valor crítico de $10\%$. Assim, $d = 0$ nas três séries. **Na Task 1, o $d = 1$ de HOBBIES tinha saído do AIC, comparando modelos com diferenciações diferentes. Isso não vale, porque a verossimilhança de séries diferenciadas de forma diferente não é comparável.**
3. **Com $d$ e $D$ fixos, grade automática por AIC.** Usamos $p, q \in \{0, 1, 2\}$ e $P, Q \in \{0, 1\}$, ou seja, $36$ modelos por série, todos com o mesmo $d = 0$ e $D = 1$. Vence o menor AIC entre os que convergiram. O ponto de partida da ACF/PACF de $(1 - B^7)y$, o $\text{SARIMA}(1,0,0)(0,1,1)_7$, está dentro da grade.
4. **Restrições ligadas.** `enforce_stationarity=True` e `enforce_invertibility=True`, com `maxiter=1000`. Todos os $108$ ajustes convergiram.
5. **Raiz AR quase unitária fica fora.** Sai da disputa o candidato com raiz do AR não sazonal de módulo $< 1{,}05$. Essa regra entrou depois de vermos, **no treino**, que o menor AIC era sempre um $(2,0,2)$ com raiz AR $\approx 1{,}00$ e raiz MA $\approx 1{,}04$. As duas quase se cancelam, e o AR encostado em $1$ é um $d = 1$ disfarçado, contra o que a regra 2 decidiu. Saíram $5$ candidatos em store_total, $4$ em FOODS e $10$ em HOBBIES. Os modelos descartados com menor AIC foram o $(2,0,2)(1,1,1)_7$ em store_total e FOODS e o $(2,0,2)(0,1,1)_7$ em HOBBIES.

Os quatro primeiros colocados de cada série depois das regras 3 a 5 (AIC / BIC):

| Posição | store_total | FOODS | HOBBIES |
|---|---|---|---|
| 1º | $(1,0,2)(0,1,1)_7$: $27758{,}3$ / $27786{,}0$ | $(1,0,2)(0,1,1)_7$: $26674{,}0$ / $26701{,}7$ | $(2,0,0)(0,1,1)_7$: $22041{,}9$ / $22064{,}1$ |
| 2º | $(1,0,1)(0,1,1)_7$: $27761{,}4$ / $27783{,}6$ | $(1,0,2)(1,1,1)_7$: $26675{,}7$ / $26708{,}9$ | $(2,0,0)(1,1,1)_7$: $22043{,}8$ / $22071{,}5$ |
| 3º | $(2,0,0)(0,1,1)_7$: $27763{,}3$ / $27785{,}4$ | $(1,0,1)(0,1,1)_7$: $26678{,}1$ / $26700{,}3$ | $(0,0,2)(0,1,1)_7$: $22059{,}0$ / $22081{,}1$ |
| 4º | $(1,0,1)(1,1,1)_7$: $27763{,}4$ / $27791{,}1$ | $(1,0,1)(1,1,1)_7$: $26679{,}9$ / $26707{,}5$ | $(0,0,2)(1,1,1)_7$: $22061{,}0$ / $22088{,}7$ |

As margens até o $2^\circ$ colocado são pequenas ($\Delta\text{AIC} = 3{,}1$, $1{,}7$ e $1{,}9$). Elas não foram desempatadas pela validação: vale o menor AIC, como fixado na regra 3.

### Modelos escolhidos

| Série | Modelo | $\phi_1$ | $\phi_2$ | $\theta_1$ | $\theta_2$ | $\Theta_1$ | Menor raiz AR / MA |
|---|---|---|---|---|---|---|---|
| store_total | $\text{SARIMA}(1,0,2)(0,1,1)_7$ | $0{,}801$ | — | $-0{,}388$ | $-0{,}115$ | $-0{,}870$ | $1{,}25$ / $1{,}71$ |
| FOODS | $\text{SARIMA}(1,0,2)(0,1,1)_7$ | $0{,}795$ | — | $-0{,}303$ | $-0{,}102$ | $-0{,}875$ | $1{,}26$ / $1{,}98$ |
| HOBBIES | $\text{SARIMA}(2,0,0)(0,1,1)_7$ | $0{,}230$ | $0{,}112$ | — | — | $-0{,}902$ | $2{,}13$ / — |

- **Coeficientes perto de $-1$.** Nenhum dos três vencedores tem coeficiente com $|\cdot| > 0{,}95$. O mais perto de $-1$ é o $\Theta_1$ sazonal, entre $-0{,}87$ e $-0{,}90$. Ele indica uma sazonalidade semanal forte e quase determinística, como o diagnóstico já mostrava, mas ainda dentro da região de invertibilidade.
- **Mudança em HOBBIES.** O modelo da Task 1, $(1,1,1)(0,1,1)_7$, tinha $\Theta_1 = -0{,}999$, na fronteira de invertibilidade, e um $d = 1$ que o teste não sustenta. Com $d = 0$, HOBBIES fica com um $\text{AR}(2)$ não sazonal e o mesmo $\text{MA}(1)$ sazonal das outras séries.
- **store_total e FOODS.** Ganham um $\theta_2$ pequeno em relação ao $(1,0,1)(0,1,1)_7$ da Task 1.

### Resíduos

As figuras `figuras/sarima/sarima_residuos_*.png` mostram os resíduos e suas ACF/PACF. O Ljung-Box rejeita ruído branco nas três séries ($p < 0{,}001$ nas defasagens $14$ e $28$), então os modelos não estão totalmente adequados. Em store_total e FOODS o que sobra é a autocorrelação nas defasagens $29\text{–}32$, o ciclo mensal já apontado no diagnóstico, que um SARIMA com $m = 7$ e sem regressores não consegue capturar. Por isso o `sarimax.py` acrescenta o SNAP e os eventos como regressores, com erro SARIMA de mesma ordem.

### Previsão

As figuras `figuras/sarima/sarima_previsao_*.png` mostram a previsão dos $28$ dias com intervalo de $95\%$ ao lado do realizado. As previsões são gravadas em `previsoes_validacao.csv` com `modelo = sarima`.


## Comparação do modelo complexo com os quatro baselines

O modelo mais complexo, o **SARIMA**, foi comparado com os quatro baselines (média, naive, naive sazonal com m = 7 e drift) no mesmo split, no horizonte de validação de 28 dias (2016-03-28 a 2016-04-24). As métricas estão em `metricas.csv`. Os números abaixo já usam as ordens escolhidas pela regra de diferenciação da seção anterior.

### Redução do erro do SARIMA frente a cada baseline

| Série | Métrica | vs. média | vs. naive | vs. naive sazonal | vs. drift |
|---|---|---:|---:|---:|---:|
| store_total | MAE | −61,4% | −63,5% | −31,5% | −63,6% |
| store_total | RMSE | −63,9% | −58,6% | −38,9% | −58,6% |
| FOODS | MAE | −58,2% | −66,9% | −36,0% | −66,9% |
| FOODS | RMSE | −60,1% | −62,9% | −36,2% | −62,9% |
| HOBBIES | MAE | −30,1% | −54,1% | −24,1% | −54,4% |
| HOBBIES | RMSE | −34,6% | −54,9% | −37,0% | −55,1% |

### Resultado geral

O SARIMA obteve o menor MAE, RMSE e MASE entre os modelos da Task 1 nas três séries. Ele não perdeu para nenhum baseline, incluindo a média e o naive sazonal, que são os mais competitivos neste problema.

### Contra o naive sazonal

O naive sazonal é o melhor baseline em `store_total` e `FOODS`, e o SARIMA o supera com folga: o MAE cai 31,5% em `store_total` e 36,0% em `FOODS`. Em `HOBBIES` a vantagem é menor (−24,1% no MAE).

O MASE do naive sazonal fica em torno de 1 (1,06 / 1,01 / 1,12), ou seja, na validação ele erra aproximadamente o mesmo que errou in-sample, que é o esperado para a escala usada. O SARIMA fica abaixo de 1 nas três séries (0,72 / 0,64 / 0,85), isto é, erra menos do que o naive sazonal errou no treino.

### Contra média, naive e drift

Esses três são claramente piores. O naive e o drift têm desempenho bem semelhante (MASE ≈ 1,85–1,98), porque a inclinação do drift estimada no treino é muito pequena e a previsão praticamente repete o último valor, sem capturar o padrão semanal. A média também ignora a sazonalidade e erra mais que o naive sazonal em `store_total` e `FOODS`.

### Outras observações

1. **HOBBIES é o caso mais apertado.** Nessa série o ganho do SARIMA é o menor e, no RMSE, a *média* (141,3) supera o naive sazonal (146,7), embora o naive sazonal ganhe da média no MAE (102,3 vs. 111,0). A série é ruidosa, com erros grandes pontuais que o naive sazonal replica ao copiar a semana anterior, e o sinal sazonal semanal é mais fraco que nas outras.
2. **Complexidade.** O SARIMA exige identificação de ordem e ajuste, enquanto o naive sazonal não tem parâmetros. Em `HOBBIES` o ganho absoluto é de ≈ 25 unidades de MAE.

### Conclusão

Nas três séries, o ganho do SARIMA sobre o naive sazonal é consistente em MAE, RMSE e MASE, o que justifica o uso do modelo, com a cautela acima para `HOBBIES`.


# Task 2

## Estratégia, features e backtest

O código comum está em `features.py` (tabelas de features), `backtest.py` (origens e regra de escolha) e `residuos.py` (diagnóstico dos resíduos no treino). Cada série tem o próprio ajuste: `store_total`, `FOODS` e `HOBBIES` nunca estão na mesma tabela.

### Colunas

| Grupo | Colunas | Origem |
|---|---|---|
| Dia da semana | 6 dummies (domingo é a referência) | calendário |
| Mês | 11 dummies (janeiro é a referência) | calendário |
| Natal, véspera, Thanksgiving | 3 dummies | calendário e `event_name_1/2` |
| Tipo de evento | Cultural, National, Religious, Sporting | `event_type_1/2` |
| SNAP | `snap_CA` | `covariaveis.csv` |
| Preço | `preco_<série>`, padronizado com média e desvio **do treino** | `covariaveis.csv` |
| y, estratégia direta | conjunto `lags` (`y[t-28]`, `y[t-35]`, `y[t-42]`, `y[t-49]`), `media` (média de `y[t-28]` a `y[t-55]`) ou `ambos` | treino |
| y, estratégia recursiva | `y[t-1]`, …, `y[t-7]`, `y[t-14]`, `y[t-21]`, `y[t-28]` e a média de `y[t-1]` a `y[t-28]` | treino e, no horizonte, a própria previsão |

- **Direta.** Toda coluna de y tem defasagem de $28$ dias ou mais, então o lag de qualquer dia do horizonte cai antes da origem. No código, a série dos lags é o histórico seguido de $28$ `NaN`, e um `assert` exige que a matriz do horizonte não tenha `NaN`.
- **Recursiva.** O modelo é ajustado com lags curtos. No horizonte, a previsão de cada dia volta como lag do dia seguinte. O y depois da origem nunca entra: o horizonte começa `NaN` e só recebe as previsões do próprio modelo, e um `assert` checa isso a cada passo.
- **Lags sobre a série sem os zeros de Natal** (`limpar_natal`), para um zero não contaminar os dias seguintes. O alvo é o y bruto, e o Natal fica a cargo da dummy.
- **Padronização** da série e do preço com média e desvio só do histórico até a origem.

### Backtest: como cada escolha é feita

A validação (2016-03-28 a 2016-04-24) só publica o resultado: ela não entra em nenhuma tabela em que se escolhe coluna, estratégia, família ou hiperparâmetro. As escolhas saem de `python selecao.py` por backtest **dentro do treino**:

- **Origens.** São $7$, todas domingos, a cada $28$ dias: 2015-09-13, 2015-10-11, 2015-11-08, 2015-12-06, 2016-01-03, 2016-01-31 e 2016-02-28. Cada uma prevê os $28$ dias seguintes, e a última janela termina em 2016-03-27, a origem real (domingo de Páscoa). A escolha nunca depende de uma janela só.
- **Critério.** MAE médio nas $7$ origens, sem o 25/12, quando a loja fecha e o zero é conhecido de antemão.
- **Regra para margens pequenas.** Vence o **primeiro candidato da grade** cujo MAE médio fica a até $1\%$ do menor. Cada grade começa pelo candidato mais simples (OLS, o default da biblioteca, a MLP menor). Uma diferença menor que $1\%$ entre $7$ janelas não se separa do ruído.
- **Tabelas.** Cada candidato em cada origem fica em `selecao/<família>.csv`, e o vencedor de cada série em `selecao/escolhas.json`, que é o que o `main.py` usa.

## `linear`

O código está em `linear.py`. A escolha tem duas etapas, as duas no backtest.

**Etapa 1, linear comum (OLS).** A estratégia direta com cada conjunto de colunas de y entra na mesma tabela que a estratégia recursiva (MAE médio nas $7$ origens):

| Candidato | store_total | FOODS | HOBBIES |
|---|---:|---:|---:|
| OLS direta, `lags` | $324{,}4$ | $270{,}8$ | $63{,}2$ |
| OLS direta, `media` | $325{,}6$ | $265{,}7$ | $\mathbf{59{,}6}$ |
| OLS direta, `ambos` | $320{,}2$ | $260{,}1$ | $59{,}5$ |
| OLS recursiva | $\mathbf{305{,}7}$ | $\mathbf{237{,}4}$ | $59{,}1$ |

Em store_total e FOODS a recursiva vence com folga ($-4{,}5\%$ e $-8{,}7\%$ contra a melhor direta) e ganha $4$ das $7$ origens. Em HOBBIES a recursiva tem o menor MAE, mas a direta com `media` e com `ambos` ficam a menos de $1\%$ dela, então vale a regra da margem: fica a primeira da grade dentro de $1\%$, a **direta com a média dos lags**.

**Etapa 2, só depois do OLS: Ridge e Lasso.** Partem da configuração que venceu a etapa 1 em cada série. As colunas são padronizadas (`StandardScaler`) antes da penalização, e o $\alpha$ é varrido em $\{0{,}1;\ 1;\ 10;\ 100;\ 1000\}$ (Ridge) e $\{10^{-4};\ 10^{-3};\ 10^{-2};\ 10^{-1}\}$ (Lasso). O OLS entra primeiro na mesma tabela. O melhor penalizado foi o Lasso com $\alpha = 10^{-3}$ em store_total ($304{,}8$ contra $305{,}7$) e em FOODS ($235{,}9$ contra $237{,}4$), margens de $0{,}3\%$ e $0{,}6\%$. Ficam abaixo de $1\%$, então o **OLS permanece**. Em HOBBIES nenhum penalizado chega perto. Como são $27$ a $37$ colunas, o Lasso faz o papel de seleção de variáveis que o checklist pede para muitos preditores, e ele não melhora o OLS de forma que se distinga do ruído.

| Série | Vencedor publicado como `linear` |
|---|---|
| store_total | OLS, estratégia recursiva |
| FOODS | OLS, estratégia recursiva |
| HOBBIES | OLS, estratégia direta, colunas de calendário/covariáveis + média de `y[t-28]` a `y[t-55]` |

- **Resíduos no treino** (`figuras/linear/linear_residuos_*.png`). Na recursiva, os lags curtos levam embora quase toda a autocorrelação: Ljung-Box $p(14) = 0{,}51$ em store_total e $0{,}40$ em FOODS (não rejeita ruído branco), com uma rejeição leve em $28$ ($p = 0{,}014$ e $0{,}025$). Em HOBBIES, na direta, o Ljung-Box rejeita com folga ($p < 10^{-78}$). Isso é esperado sem lags curtos, porque choques de uma semana para a seguinte ficam nos resíduos in-sample.
- **O que muda em HOBBIES em relação a FOODS.** HOBBIES tem ajuste e backtest próprios, com o preço da própria categoria. É mais ruidosa e não tem ciclo mensal, então nenhuma estratégia se destaca, e a regra da margem fica com a direta, que é mais simples.
- **Validação** (só publica): MAE $193{,}5$ em store_total, $148{,}9$ em FOODS e $75{,}5$ em HOBBIES. O linear não perde para o naive sazonal em nenhuma série nem métrica. A comparação completa com as outras classes está no resumo no fim do README.

## Árvore (`boosting`)

O código está em `boosting.py`. O default da biblioteca não é tratado como escolha: ele é só o primeiro ponto de uma grade que roda no backtest, em duas famílias, sobre a matriz direta de `features.py` (conjunto `ambos`):

- **Gradient boosting** (`HistGradientBoostingRegressor`): número de árvores (`max_iter`) $\in \{100, 300\}$, profundidade $\in \{\text{sem limite}, 3, 6\}$, mínimo por folha $\in \{20, 50\}$. Usamos `early_stopping=False`, porque senão o estimador separa uma fração embaralhada do treino, e `random_state=0`.
- **Floresta aleatória** (`RandomForestRegressor`): número de árvores $\in \{100, 300\}$, profundidade $\in \{\text{sem limite}, 8\}$, mínimo por folha $\in \{1, 10\}$.

A família pode mudar de série para série. No CSV, a classe sai como `boosting` se vencer o gradient boosting e como `arvore` se vencer a floresta. MAE médio nas $7$ origens (tabela completa em `selecao/arvore.csv`):

| | store_total | FOODS | HOBBIES |
|---|---:|---:|---:|
| Default (100 árvores, sem limite de profundidade, folha 20) | $328{,}1$ | $\mathbf{272{,}8}$ | $66{,}2$ |
| Melhor boosting da grade | $320{,}5$ (300, prof. 3, folha 20) | $272{,}5$ (100, prof. 6, folha 20) | $64{,}2$ (100, prof. 3, folha 20) |
| Melhor floresta da grade | $333{,}7$ | $281{,}5$ | $65{,}0$ |
| **Vencedor** (regra da margem de $1\%$) | **100, prof. 6, folha 20** ($321{,}1$) | **default** ($272{,}8$) | **100, prof. 3, folha 20** ($64{,}2$) |

- **Família.** O boosting vence a floresta nas três séries, de $1{,}2\%$ (HOBBIES) a $4{,}1\%$ (store_total), então as três ficam com `boosting`.
- **store_total.** O melhor MAE é o de 300 árvores com profundidade 3 ($320{,}5$), mas o de 100 árvores com profundidade 6 ($321{,}1$) fica a $0{,}2\%$ e vem antes na grade.
- **FOODS.** O default fica a $0{,}1\%$ do melhor e é o primeiro da grade, então fica o default.
- **HOBBIES, o que muda em relação a FOODS.** Vence a árvore rasa (profundidade 3). A série é mais ruidosa, e árvores profundas aprendem ruído do treino; isso aparece no backtest, sem precisar da validação.
- **Resíduos no treino** (`figuras/arvore/arvore_residuos_*.png`). O Ljung-Box rejeita ruído branco nas três séries ($p < 10^{-10}$). Com a estratégia direta e sem lags curtos, sobra autocorrelação de curto prazo.
- **Validação** (só publica): MAE $194{,}4$ em store_total, $180{,}3$ em FOODS e $78{,}6$ em HOBBIES. A árvore não perde para o naive sazonal em nenhuma série nem métrica.

## `rede`

O código está em `rede.py`. A grade tem duas arquiteturas de natureza diferente, e o hiperparâmetro varia dentro de cada uma. Cada configuração é a média de $3$ sementes (`SEMENTES = [0, 1, 2]`).

- **MLP** (`MLPRegressor`, ReLU, sem `early_stopping`), sobre a matriz direta de `features.py`. Camadas ocultas $\in \{(32, 16),\ (64),\ (64, 32)\}$ e penalização L2 $\alpha \in \{10^{-3},\ 10^{-2}\}$.
- **Sequencial** (PyTorch), na variante **GRU** com $16$ ou $32$ unidades ou **LSTM** com $32$:
  - **Entrada:** a rede lê os últimos $28$ dias. A cada dia entram a série padronizada (Natal interpolado), o SNAP e o dia da semana (seno e cosseno).
  - **Saída:** o estado final é concatenado ao calendário conhecido dos $28$ dias seguintes (SNAP, evento, Natal) e passa por uma camada densa que prevê os $28$ dias de uma vez (direta, multi-saída).
  - **Treino:** uma amostra por origem do histórico cujo alvo inteiro ainda está antes da origem do backtest. Usamos Adam ($\text{lr} = 10^{-3}$, `weight_decay` $= 10^{-4}$), $30$ épocas e lotes de $128$. O tamanho da janela, as épocas e o lote foram fixados pelo custo de computação (o backtest da rede leva $\sim 21$ min), não pela validação.

MAE médio nas $7$ origens (tabela completa em `selecao/rede.csv`):

| Candidato | store_total | FOODS | HOBBIES |
|---|---:|---:|---:|
| MLP (32, 16), $\alpha = 10^{-3}$ | $311{,}4$ | $261{,}5$ | $69{,}7$ |
| MLP (32, 16), $\alpha = 10^{-2}$ | $\mathbf{302{,}7}$ | $268{,}2$ | $71{,}2$ |
| MLP (64), $\alpha = 10^{-3}$ | $305{,}5$ | $259{,}7$ | $69{,}9$ |
| MLP (64), $\alpha = 10^{-2}$ | $302{,}6$ | $262{,}3$ | $70{,}1$ |
| MLP (64, 32), $\alpha = 10^{-3}$ | $317{,}9$ | $273{,}0$ | $76{,}3$ |
| MLP (64, 32), $\alpha = 10^{-2}$ | $315{,}7$ | $282{,}4$ | $75{,}3$ |
| GRU 16 | $338{,}0$ | $256{,}2$ | $64{,}7$ |
| GRU 32 | $315{,}4$ | $\mathbf{241{,}3}$ | $\mathbf{63{,}4}$ |
| LSTM 32 | $310{,}1$ | $241{,}8$ | $64{,}3$ |

- **A série fica com a arquitetura que venceu as origens dela.**
  - **store_total:** MLP (32, 16) com $\alpha = 10^{-2}$. A MLP (64) com o mesmo $\alpha$ tem MAE $0{,}1\%$ menor, mas fica dentro da margem e vem depois na grade.
  - **FOODS e HOBBIES:** a sequencial **GRU 32** vence com folga, $7{,}1\%$ e $9{,}0\%$ abaixo da melhor MLP. A LSTM 32 fica a menos de $1\%$ da GRU 32 nas duas séries, mas vem depois na grade.
- **O que muda em HOBBIES em relação a FOODS.** As duas ficam com a mesma arquitetura, mas cada uma tem ajuste e backtest próprios. Em HOBBIES as MLPs maiores (64, 32) pioram bastante ($\sim 76$ contra $\sim 70$), sinal de que a série ruidosa não sustenta muitos parâmetros sobre a matriz de $31$ colunas. A GRU, com poucas entradas por passo, generaliza melhor.
- **Resíduos no treino** (`figuras/rede/rede_residuos_*.png`). Para a GRU, o resíduo é o erro do primeiro dia previsto a partir de cada origem do treino. O Ljung-Box rejeita ruído branco nas três séries ($p < 10^{-4}$).
- **Validação** (só publica): MAE $246{,}7$ em store_total, $178{,}1$ em FOODS e $71{,}6$ em HOBBIES. A rede não perde para o naive sazonal em nenhuma série nem métrica. Em HOBBIES, a GRU 32 tem o menor MAE e MASE de todos os modelos.

## SARIMAX: covariáveis junto do erro do SARIMA

O código está em `sarimax.py`. Os resíduos do SARIMA ainda têm dependência (Ljung-Box $p < 0{,}001$), concentrada no ciclo mensal das defasagens $29\text{–}32$. Por isso ajustamos uma regressão com erro SARIMA:

- **Erro:** mesma ordem escolhida para o SARIMA em cada série, lida de `selecao/escolhas.json`.
- **Regressores**, todos conhecidos na origem: `snap_CA`, as dummies de tipo de evento e a de Thanksgiving.

A ordem do erro não é reescolhida, e os regressores foram fixados antes de olhar a validação. O efeito do SNAP é de $+379$ unidades/dia em store_total, $+325$ em FOODS e só $+20$ em HOBBIES, o que bate com o diagnóstico: o SNAP pesa em alimentos, e HOBBIES não tem ciclo mensal. O Ljung-Box dos resíduos ainda rejeita ruído branco ($p < 10^{-6}$), mas o desvio dos resíduos cai em relação ao SARIMA ($390 \to 354$ em store_total, $293 \to 268$ em FOODS e $85 \to 84$ em HOBBIES). As figuras estão em `figuras/sarimax/`.

## Resumo comparativo da Task 2

As escolhas dentro de cada classe saíram do backtest; a tabela abaixo é **a validação, que só publica**. MAE / RMSE na validação, com o melhor de cada série em negrito:

| Modelo | store_total | FOODS | HOBBIES |
|---|---|---|---|
| naive sazonal | $459{,}2$ / $655{,}5$ | $343{,}9$ / $420{,}1$ | $102{,}3$ / $146{,}7$ |
| SARIMA | $314{,}6$ / $400{,}2$ | $220{,}0$ / $268{,}2$ | $77{,}6$ / $92{,}4$ |
| SARIMAX | $202{,}5$ / $260{,}6$ | $\mathbf{138{,}8}$ / $\mathbf{171{,}3}$ | $78{,}1$ / $89{,}9$ |
| `linear` | $\mathbf{193{,}5}$ / $\mathbf{245{,}3}$ | $148{,}9$ / $180{,}3$ | $75{,}5$ / $\mathbf{89{,}3}$ |
| `boosting` | $194{,}4$ / $260{,}2$ | $180{,}3$ / $223{,}4$ | $78{,}6$ / $93{,}5$ |
| `rede` | $246{,}7$ / $308{,}8$ | $178{,}1$ / $226{,}7$ | $\mathbf{71{,}6}$ / $93{,}3$ |

O MASE segue o MAE (mesma escala por série): o melhor é $0{,}445$ (`linear`) em store_total, $0{,}406$ (SARIMAX) em FOODS e $0{,}784$ (`rede`) em HOBBIES. Os três gráficos estão em `figuras/metricas/`.

- **Contra o naive sazonal.** Nenhuma classe perde em nenhuma série nem métrica. As reduções de MAE vão de $46\%$ a $58\%$ em store_total, de $48\%$ a $60\%$ em FOODS e de $23\%$ a $30\%$ em HOBBIES.
- **Contra o SARIMA.**
  - **store_total e FOODS:** as três classes ganham com folga, de $-15\%$ a $-39\%$ no MAE e no RMSE.
  - **HOBBIES:** a margem é pequena e há derrotas, que declaramos:
    - o `boosting` perde no MAE e no RMSE ($+1{,}2\%$ nos dois);
    - a `rede` perde no RMSE ($+1{,}0\%$), embora tenha o menor MAE de todos ($-7{,}8\%$);
    - o SARIMAX perde no MAE ($+0{,}6\%$);
    - o `linear` ganha nas duas ($-2{,}7\%$ e $-3{,}3\%$).
- **O que muda em HOBBIES em relação a FOODS.** Cada série tem ajuste e backtest próprios, e as escolhas mudaram:
  - **linear:** direta, contra recursiva em FOODS;
  - **árvore:** rasa, com profundidade 3;
  - **rede:** a mesma GRU 32 de FOODS.

  Em HOBBIES não há ciclo mensal (o SNAP vale $+20$ contra $+325$ em FOODS), e o sinal é fraco, então as covariáveis ajudam pouco e todos os modelos ficam perto do SARIMA.
- **Validação contra backtest.** A validação às vezes discorda do backtest, e isso é esperado. Dois exemplos:
  - em FOODS, o OLS recursivo venceu as $7$ origens do treino, mas na validação erra mais ($148{,}9$) que o OLS direto da Task 2 original ($122{,}0$);
  - em store_total, a rede escolhida (MLP) erra mais que o boosting.

  Não trocamos nada por isso. O checklist e o enunciado pedem que a validação publique e não escolha, e uma janela só (que começa no domingo de Páscoa) não separa uma margem desse tamanho do ruído.
