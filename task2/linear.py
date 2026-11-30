"""Classe `linear`, escolhida por backtest em duas etapas (só treino).

Etapa 1, linear comum (OLS): estratégia direta com cada conjunto de colunas de y (lags, média dos lags,
os dois) contra a estratégia recursiva, na mesma tabela.
Etapa 2, só depois do OLS: Ridge e Lasso sobre a configuração que venceu a etapa 1, com as colunas
padronizadas (StandardScaler) antes da penalização e o alpha varrido numa grade. O OLS da etapa 1 entra
na mesma tabela, primeiro, e fica com os empates.
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtest import ler_escolhas, rodar, vencedores
from config import H, M, SERIES, TRAIN_END, pasta_figuras
from features import montar_features, prever_recursivo
from residuos import diagnosticar_residuos

ETAPA1 = {
    "ols_direta_lags": {"regressao": "ols", "estrategia": "direta", "conjunto": "lags"},
    "ols_direta_media": {"regressao": "ols", "estrategia": "direta", "conjunto": "media"},
    "ols_direta_ambos": {"regressao": "ols", "estrategia": "direta", "conjunto": "ambos"},
    "ols_recursiva": {"regressao": "ols", "estrategia": "recursiva"},
}
# alpha na escala do y padronizado (desvio 1) e das colunas padronizadas.
ALFAS = {"ridge": [0.1, 1.0, 10.0, 100.0, 1000.0], "lasso": [1e-4, 1e-3, 1e-2, 1e-1]}


def _regressor(cfg: dict):
    if cfg["regressao"] == "ols":
        return LinearRegression()
    est = Ridge(alpha=cfg["alpha"]) if cfg["regressao"] == "ridge" else Lasso(alpha=cfg["alpha"], max_iter=20000)
    return make_pipeline(StandardScaler(), est)


def ajustar(cfg: dict, y_hist: pd.Series, cov: pd.DataFrame, s: str):
    """Ajusta no histórico até a origem e devolve (previsão dos H dias seguintes, resíduos no treino)."""
    modelo = _regressor(cfg)
    if cfg["estrategia"] == "recursiva":
        return prever_recursivo(modelo, y_hist, cov, s)
    X_treino, y_z, X_val, mu, sd = montar_features(y_hist, cov, s, cfg["conjunto"])
    modelo.fit(X_treino, y_z)
    yhat = pd.Series(modelo.predict(X_val) * sd + mu, index=X_val.index)
    resid = (y_z - modelo.predict(X_treino)) * sd
    return yhat, resid


def selecionar(treino: pd.DataFrame, cov: pd.DataFrame) -> dict:
    tabela1 = rodar("linear_etapa1", ETAPA1, ajustar, treino, cov, SERIES)
    v1 = vencedores(tabela1, ETAPA1)
    escolha = {}
    for s in SERIES:
        base = ETAPA1[v1[s]]
        etapa2 = {v1[s]: base}
        for regressao, alfas in ALFAS.items():
            for a in alfas:
                etapa2[f"{regressao}_a{a:g}_{v1[s]}"] = {**base, "regressao": regressao, "alpha": a}
        v2 = vencedores(rodar(f"linear_etapa2_{s}", etapa2, ajustar, treino, cov, [s]), etapa2)
        escolha[s] = {"candidato": v2[s], **etapa2[v2[s]]}
    return escolha


def descrever(cfg: dict) -> str:
    regressao = {"ols": "OLS", "ridge": f"Ridge α={cfg.get('alpha', 0):g}", "lasso": f"Lasso α={cfg.get('alpha', 0):g}"}
    estrategia = "recursiva" if cfg["estrategia"] == "recursiva" else f"direta, colunas: {cfg['conjunto']}"
    return f"{regressao[cfg['regressao']]}, {estrategia}"


def plotar_previsao(y: pd.Series, y_val: pd.Series, yhat: pd.Series, s: str, titulo: str) -> None:
    """A validação entra só aqui, para desenhar o realizado ao lado da previsão."""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y.index[-8 * M:], y.values[-8 * M:], lw=1, color="C0", label="treino (últimas 8 semanas)")
    ax.plot(y_val.index, y_val.values, lw=1, color="black", label="validação")
    ax.plot(yhat.index, yhat.values, lw=1.5, color="C2", label="linear")
    ax.axvline(TRAIN_END, color="gray", ls="--", lw=0.8)
    ax.set_title(f"{s} — linear ({titulo})")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(pasta_figuras("linear") / f"linear_previsao_{s}.png", dpi=120)
    plt.close(fig)


def linear(treino: pd.DataFrame, val: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    """Configuração vencedora do backtest em cada série, ajustada no treino inteiro."""
    escolhas = ler_escolhas()["linear"]
    previsoes = []
    for s in SERIES:
        cfg = escolhas[s]
        yhat, resid = ajustar(cfg, treino[s], cov, s)
        assert yhat.index.min() > TRAIN_END and len(yhat) == H
        print(f"[linear] {s:12s} {descrever(cfg)}")
        diagnosticar_residuos(resid, s, "linear")
        plotar_previsao(treino[s], val[s], yhat, s, descrever(cfg))
        previsoes.append(pd.DataFrame({"date": yhat.index, "series": s, "modelo": "linear", "yhat": yhat.values}))
    return pd.concat(previsoes, ignore_index=True)
