"""Backtest em várias origens que terminam até 2016-03-27. A validação nunca entra aqui.

Cada família expõe ajustar(cfg, y_hist, cov, serie) -> (yhat, resíduos). O backtest corta o treino em cada
origem, prevê os H dias seguintes (ainda dentro do treino) e mede o MAE. O vencedor de cada série é o
primeiro candidato da grade cujo MAE médio nas origens fica a até TOLERANCIA do menor: uma margem
menor que essa não se separa do ruído entre origens, e cada grade começa pelo candidato mais simples.
"""
import json
import time
from typing import Callable

import numpy as np
import pandas as pd

from config import H, ORIGENS, SELECAO, TRAIN_END

TOLERANCIA = 0.01  # 1% do menor MAE médio


def erro_na_origem(ajustar: Callable, cfg: dict, treino: pd.DataFrame, cov: pd.DataFrame, s: str, origem) -> float:
    y_hist = treino.loc[:origem, s]
    y_fut = treino.loc[origem + pd.Timedelta(days=1): origem + pd.Timedelta(days=H), s]
    assert len(y_fut) == H and y_fut.index.max() <= TRAIN_END
    yhat, _ = ajustar(cfg, y_hist, cov, s)
    assert yhat.index.equals(y_fut.index)
    # 25/12 a loja fecha (y = 0, conhecido de antemão): não entra no erro de nenhum candidato.
    conta = ~((y_fut.index.month == 12) & (y_fut.index.day == 25))
    return float(np.abs(yhat.values - y_fut.values)[conta].mean())


def rodar(familia: str, candidatos: dict[str, dict], ajustar: Callable, treino: pd.DataFrame,
          cov: pd.DataFrame, series: list[str]) -> pd.DataFrame:
    """MAE de cada candidato em cada origem, por série (formato longo), e grava selecao/<familia>.csv."""
    linhas = []
    total, feitos, inicio = len(series) * len(candidatos), 0, time.time()
    for s in series:
        for nome, cfg in candidatos.items():
            t0 = time.time()
            for origem in ORIGENS:
                mae = erro_na_origem(ajustar, cfg, treino, cov, s, origem)
                linhas.append({"series": s, "candidato": nome, "origem": origem.date(), "mae": mae})
            media = np.mean([l["mae"] for l in linhas if l["series"] == s and l["candidato"] == nome])
            feitos += 1
            print(f"[{familia} {feitos}/{total}] {s:12s} {nome:40s} MAE médio={media:8.2f}  "
                  f"({time.time() - t0:.0f}s; {(time.time() - inicio) / 60:.1f} min no total)", flush=True)
    tabela = pd.DataFrame(linhas)
    SELECAO.mkdir(exist_ok=True)
    tabela.to_csv(SELECAO / f"{familia}.csv", index=False, float_format="%.4f")
    return tabela


def vencedores(tabela: pd.DataFrame, candidatos: dict[str, dict]) -> dict[str, str]:
    """Primeiro da grade a até TOLERANCIA do menor MAE médio, por série. Imprime quantas origens cada um venceu."""
    ordem = {nome: i for i, nome in enumerate(candidatos)}
    escolha = {}
    for s, g in tabela.groupby("series", sort=False):
        media = g.groupby("candidato")["mae"].mean()
        melhor = media.idxmin()
        perto = [c for c in media.index if media[c] <= media[melhor] * (1 + TOLERANCIA)]
        escolha[s] = min(perto, key=ordem.get)
        ganhou = g.loc[g.groupby("origem")["mae"].idxmin(), "candidato"].value_counts()
        nota = "" if escolha[s] == melhor else f"; menor MAE: {melhor} ({media[melhor]:.2f}), a menos de {TOLERANCIA:.0%}"
        print(f"  {s:12s} vencedor: {escolha[s]}  (MAE médio {media[escolha[s]]:.2f}; "
              f"venceu {ganhou.get(escolha[s], 0)} de {len(ORIGENS)} origens{nota})")
    return escolha


def ler_escolhas() -> dict:
    caminho = SELECAO / "escolhas.json"
    if not caminho.is_file():
        raise SystemExit("falta selecao/escolhas.json: rode antes `python selecao.py`")
    return json.loads(caminho.read_text(encoding="utf-8"))


def gravar_escolha(familia: str, por_serie: dict) -> None:
    caminho = SELECAO / "escolhas.json"
    escolhas = json.loads(caminho.read_text(encoding="utf-8")) if caminho.is_file() else {}
    escolhas[familia] = por_serie
    SELECAO.mkdir(exist_ok=True)
    caminho.write_text(json.dumps(escolhas, indent=2, ensure_ascii=False), encoding="utf-8")
