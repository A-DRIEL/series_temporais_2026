"""Classe árvore: gradient boosting (HistGradientBoosting) ou floresta aleatória, escolhida por série no backtest.

O default da biblioteca entra como um ponto da grade, não como escolha. Varre-se o número de árvores,
a profundidade e o mínimo de observações por folha, nas duas famílias, sobre a matriz direta de
features.py. Vence o menor MAE médio nas origens (só treino); no CSV o nome é `boosting` ou `arvore`
conforme a família vencedora.
"""
from itertools import product

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from backtest import ler_escolhas, rodar, vencedores
from config import H, M, SERIES, TRAIN_END, pasta_figuras
from features import montar_features
from residuos import diagnosticar_residuos

GRADE = {}
# HistGradientBoosting: max_iter = número de árvores. O primeiro ponto é o default da biblioteca.
for n, prof, folha in product([100, 300], [None, 3, 6], [20, 50]):
    GRADE[f"boosting_n{n}_prof{prof}_folha{folha}"] = {
        "familia": "boosting", "n_arvores": n, "profundidade": prof, "min_folha": folha}
for n, prof, folha in product([100, 300], [None, 8], [1, 10]):
    GRADE[f"floresta_n{n}_prof{prof}_folha{folha}"] = {
        "familia": "floresta", "n_arvores": n, "profundidade": prof, "min_folha": folha}


def _regressor(cfg: dict):
    if cfg["familia"] == "boosting":
        # early_stopping desligado: senão o estimador separa uma fração embaralhada do treino.
        return HistGradientBoostingRegressor(max_iter=cfg["n_arvores"], max_depth=cfg["profundidade"],
                                             min_samples_leaf=cfg["min_folha"], early_stopping=False,
                                             random_state=0)
    return RandomForestRegressor(n_estimators=cfg["n_arvores"], max_depth=cfg["profundidade"],
                                 min_samples_leaf=cfg["min_folha"], n_jobs=-1, random_state=0)


def ajustar(cfg: dict, y_hist: pd.Series, cov: pd.DataFrame, s: str):
    X_treino, y_z, X_val, mu, sd = montar_features(y_hist, cov, s)
    modelo = _regressor(cfg).fit(X_treino, y_z)
    yhat = pd.Series(modelo.predict(X_val) * sd + mu, index=X_val.index)
    resid = (y_z - modelo.predict(X_treino)) * sd
    return yhat, resid


def selecionar(treino: pd.DataFrame, cov: pd.DataFrame) -> dict:
    v = vencedores(rodar("arvore", GRADE, ajustar, treino, cov, SERIES), GRADE)
    return {s: {"candidato": v[s], **GRADE[v[s]]} for s in SERIES}


def nome_csv(cfg: dict) -> str:
    return "boosting" if cfg["familia"] == "boosting" else "arvore"


def plotar_previsao(y: pd.Series, y_val: pd.Series, yhat: pd.Series, s: str, cfg: dict) -> None:
    """A validação entra só aqui, para desenhar o realizado ao lado da previsão."""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y.index[-8 * M:], y.values[-8 * M:], lw=1, color="C0", label="treino (últimas 8 semanas)")
    ax.plot(y_val.index, y_val.values, lw=1, color="black", label="validação")
    ax.plot(yhat.index, yhat.values, lw=1.5, color="C3", label=nome_csv(cfg))
    ax.axvline(TRAIN_END, color="gray", ls="--", lw=0.8)
    ax.set_title(f"{s} — {cfg['candidato']}, estratégia direta")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(pasta_figuras("arvore") / f"arvore_previsao_{s}.png", dpi=120)
    plt.close(fig)


def boosting(treino: pd.DataFrame, val: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    """Família e hiperparâmetros vencedores do backtest em cada série, ajustados no treino inteiro."""
    escolhas = ler_escolhas()["arvore"]
    previsoes = []
    for s in SERIES:
        cfg = escolhas[s]
        yhat, resid = ajustar(cfg, treino[s], cov, s)
        assert yhat.index.min() > TRAIN_END and len(yhat) == H
        print(f"[arvore] {s:12s} {cfg['candidato']}")
        diagnosticar_residuos(resid, s, "arvore")
        plotar_previsao(treino[s], val[s], yhat, s, cfg)
        previsoes.append(pd.DataFrame({"date": yhat.index, "series": s, "modelo": nome_csv(cfg), "yhat": yhat.values}))
    return pd.concat(previsoes, ignore_index=True)
