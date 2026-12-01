"""Tabelas de features da Task 2, as mesmas para linear, árvore e rede.

Tudo aqui recebe o histórico até uma origem qualquer (a real, 2016-03-27, ou uma do backtest) e
devolve as linhas dos H dias seguintes sem usar nenhum y depois da origem.
"""
import numpy as np
import pandas as pd

from carregar import limpar_natal
from config import CONJUNTOS, H, LAGS_RECURSIVOS, TRAIN_END

TIPOS_EVENTO = ["Cultural", "National", "Religious", "Sporting"]


def calendario(datas: pd.DatetimeIndex, cov: pd.DataFrame, serie: str, media_preco: float, desvio_preco: float) -> pd.DataFrame:
    """Colunas que só dependem da data e de covariaveis.csv (conhecidas na origem)."""
    c = cov.loc[datas]
    X = pd.DataFrame(index=datas)
    # Dia da semana e mês, com domingo e janeiro como referência.
    for d in range(6):
        X[f"dow_{d}"] = (datas.dayofweek == d).astype(float)
    for m in range(2, 13):
        X[f"mes_{m}"] = (datas.month == m).astype(float)
    X["natal"] = ((datas.month == 12) & (datas.day == 25)).astype(float)
    X["vespera_natal"] = ((datas.month == 12) & (datas.day == 24)).astype(float)
    X["thanksgiving"] = ((c["event_name_1"] == "Thanksgiving") | (c["event_name_2"] == "Thanksgiving")).astype(float)
    for tipo in TIPOS_EVENTO:
        X[f"evento_{tipo}"] = ((c["event_type_1"] == tipo) | (c["event_type_2"] == tipo)).astype(float)
    X["snap"] = c["snap_CA"].astype(float)
    X["preco"] = (c[f"preco_{serie}"] - media_preco) / desvio_preco
    return X


def _base(y_treino: pd.Series, cov: pd.DataFrame, serie: str):
    """Datas do horizonte, calendário, série padronizada e (média, desvio), tudo só com o histórico."""
    origem = y_treino.index.max()
    assert origem <= TRAIN_END
    datas_val = pd.date_range(origem + pd.Timedelta(days=1), periods=H, freq="D")
    datas = y_treino.index.append(datas_val)
    mu, sd = float(y_treino.mean()), float(y_treino.std())
    preco_treino = cov.loc[y_treino.index, f"preco_{serie}"]
    X = calendario(datas, cov, serie, float(preco_treino.mean()), float(preco_treino.std()))
    z = ((limpar_natal(y_treino) - mu) / sd).reindex(datas)  # horizonte fica NaN
    return datas_val, X, z, mu, sd


def montar_features(y_treino: pd.Series, cov: pd.DataFrame, serie: str, conjunto: str = "ambos"):
    """Estratégia direta. Devolve (X_treino, y_treino padronizado, X_val, média, desvio).

    Os lags saem de limpar_natal(y) estendido com H NaN nas datas do horizonte: como todo lag é >= H,
    nenhum valor depois da origem é usado, e o assert no fim garante isso.
    Média e desvio (da série e do preço) saem só do histórico.
    """
    datas_val, X, z, mu, sd = _base(y_treino, cov, serie)
    lags, janela = CONJUNTOS[conjunto]
    for k in lags:
        X[f"lag_{k}"] = z.shift(k)
    if janela:
        ini, fim = janela
        X[f"media_{ini}_{fim}"] = z.shift(ini).rolling(fim - ini + 1).mean()

    X_treino = X.loc[y_treino.index].dropna()
    X_val = X.loc[datas_val]
    assert not X_val.isna().any().any(), "feature do horizonte dependeria de y depois da origem"
    y_z = ((y_treino - mu) / sd).loc[X_treino.index]
    return X_treino, y_z, X_val, mu, sd


def _lags_recursivos(z: pd.Series) -> pd.DataFrame:
    X = pd.DataFrame({f"lag_{k}": z.shift(k) for k in LAGS_RECURSIVOS}, index=z.index)
    X["media_1_28"] = z.shift(1).rolling(28).mean()
    return X


def prever_recursivo(modelo, y_treino: pd.Series, cov: pd.DataFrame, serie: str):
    """Estratégia recursiva: ajusta com lags curtos e, no horizonte, a previsão de cada dia volta como lag do seguinte.

    Devolve (yhat, resíduos no treino). O y depois da origem nunca entra: o z do horizonte começa NaN e só
    recebe as previsões do próprio modelo.
    """
    datas_val, cal, z, mu, sd = _base(y_treino, cov, serie)
    X = pd.concat([cal, _lags_recursivos(z)], axis=1)
    X_treino = X.loc[y_treino.index].dropna()
    y_z = ((y_treino - mu) / sd).loc[X_treino.index]
    modelo.fit(X_treino, y_z)

    for data in datas_val:
        linha = pd.concat([cal.loc[[data]], _lags_recursivos(z).loc[[data]]], axis=1)
        assert not linha.isna().any().any(), "lag recursivo sem previsão anterior"
        z.loc[data] = float(modelo.predict(linha)[0])
    yhat = z.loc[datas_val] * sd + mu
    resid = (y_z - modelo.predict(X_treino)) * sd
    return yhat, resid
