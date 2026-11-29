"""Classe `rede`, escolhida por série no backtest (só treino), numa grade com mais de uma arquitetura.

- MLP (sklearn) sobre a matriz direta de features.py: 3 arquiteturas x 2 valores de alpha (L2).
- Sequencial (PyTorch): GRU ou LSTM que lê os últimos JANELA dias e, junto com o calendário conhecido dos
  H dias seguintes, prevê os H dias de uma vez (direta multi-saída). A cada passo entram a série
  padronizada (Natal interpolado), o SNAP e o dia da semana (seno e cosseno).
Toda configuração é a média de len(SEMENTES) sementes. A série fica com a arquitetura que venceu as
origens dela.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.neural_network import MLPRegressor
from torch import nn

from backtest import ler_escolhas, rodar, vencedores
from carregar import limpar_natal
from config import H, M, SERIES, TRAIN_END, pasta_figuras
from features import montar_features
from residuos import diagnosticar_residuos

SEMENTES = [0, 1, 2]
# Fixados por custo de computação (backtest de 7 origens x 3 séries cabendo em minutos), não pela validação.
JANELA = 28
EPOCAS = 30
LOTE = 128

GRADE = {}
for camadas in [(32, 16), (64,), (64, 32)]:
    for alpha in [1e-3, 1e-2]:
        GRADE[f"mlp_{'x'.join(map(str, camadas))}_a{alpha:g}"] = {"tipo": "mlp", "camadas": list(camadas), "alpha": alpha}
for celula, oculto in [("gru", 16), ("gru", 32), ("lstm", 32)]:
    GRADE[f"{celula}_{oculto}"] = {"tipo": celula, "oculto": oculto}


# --- MLP -------------------------------------------------------------------------------------------

def _ajustar_mlp(cfg, y_hist, cov, s):
    X_treino, y_z, X_val, mu, sd = montar_features(y_hist, cov, s)
    modelos = [MLPRegressor(hidden_layer_sizes=tuple(cfg["camadas"]), alpha=cfg["alpha"], activation="relu",
                            max_iter=500, early_stopping=False, random_state=k).fit(X_treino, y_z)
               for k in SEMENTES]
    yhat = pd.Series(np.mean([m.predict(X_val) for m in modelos], axis=0) * sd + mu, index=X_val.index)
    resid = (y_z - np.mean([m.predict(X_treino) for m in modelos], axis=0)) * sd
    return yhat, resid


# --- Sequencial ------------------------------------------------------------------------------------

class Sequencial(nn.Module):
    def __init__(self, celula: str, oculto: int, n_passo: int, n_futuro: int):
        super().__init__()
        rnn = nn.GRU if celula == "gru" else nn.LSTM
        self.rnn = rnn(n_passo, oculto, batch_first=True)
        self.saida = nn.Sequential(nn.Linear(oculto + n_futuro, 64), nn.ReLU(), nn.Linear(64, H))

    def forward(self, passado, futuro):
        _, estado = self.rnn(passado)
        h = (estado[0] if isinstance(estado, tuple) else estado)[-1]
        return self.saida(torch.cat([h, futuro], dim=1))


def _entradas(y_hist: pd.Series, cov: pd.DataFrame):
    """Por dia: [z, snap, sen dow, cos dow] (passado) e [snap, evento, natal] (futuro conhecido)."""
    origem = y_hist.index.max()
    datas = pd.date_range(y_hist.index.min(), origem + pd.Timedelta(days=H), freq="D")
    mu, sd = float(y_hist.mean()), float(y_hist.std())
    z = ((limpar_natal(y_hist) - mu) / sd).reindex(datas)  # horizonte fica NaN
    alvo = ((y_hist - mu) / sd).reindex(datas)
    c = cov.loc[datas]
    dow = 2 * np.pi * datas.dayofweek.values / 7
    passo = np.column_stack([z.values, c["snap_CA"].values, np.sin(dow), np.cos(dow)]).astype(np.float32)
    natal = ((datas.month == 12) & (datas.day == 25)).astype(float)
    futuro = np.column_stack([c["snap_CA"].values, c["event_name_1"].notna().values, natal]).astype(np.float32)
    return datas, passo, futuro, alvo.values.astype(np.float32), mu, sd


def _janelas(passo, futuro, alvo, fins):
    """Uma amostra por origem t: passado [t-JANELA+1, t], futuro e alvo em [t+1, t+H]."""
    P = np.stack([passo[t - JANELA + 1: t + 1] for t in fins])
    F = np.stack([futuro[t + 1: t + 1 + H].ravel() for t in fins])
    Y = np.stack([alvo[t + 1: t + 1 + H] for t in fins])
    return torch.tensor(P), torch.tensor(F), torch.tensor(Y)


def _ajustar_sequencial(cfg, y_hist, cov, s):
    datas, passo, futuro, alvo, mu, sd = _entradas(y_hist, cov)
    n = len(y_hist)
    # Treino: toda origem cujo alvo inteiro ainda está no histórico (nenhum y depois da origem).
    fins = np.arange(JANELA - 1, n - H)
    P, F, Y = _janelas(passo, futuro, alvo, fins)
    Pv, Fv, _ = _janelas(passo, futuro, np.nan_to_num(alvo), [n - 1])
    assert not torch.isnan(Pv).any(), "janela da origem dependeria de y depois da origem"

    previsoes, ajustes = [], []
    for semente in SEMENTES:
        torch.manual_seed(semente)
        rede = Sequencial(cfg["tipo"], cfg["oculto"], P.shape[2], F.shape[1])
        otim = torch.optim.Adam(rede.parameters(), lr=1e-3, weight_decay=1e-4)
        gerador = torch.Generator().manual_seed(semente)
        for _ in range(EPOCAS):
            for lote in torch.randperm(len(P), generator=gerador).split(LOTE):
                otim.zero_grad()
                perda = nn.functional.mse_loss(rede(P[lote], F[lote]), Y[lote])
                perda.backward()
                otim.step()
        with torch.no_grad():
            previsoes.append(rede(Pv, Fv).numpy()[0])
            ajustes.append(rede(P, F).numpy()[:, 0])  # previsão um passo à frente de cada origem do treino
    yhat = pd.Series(np.mean(previsoes, axis=0) * sd + mu, index=datas[n:])
    resid = pd.Series((alvo[fins + 1] - np.mean(ajustes, axis=0)) * sd, index=datas[fins + 1])
    return yhat, resid


def ajustar(cfg: dict, y_hist: pd.Series, cov: pd.DataFrame, s: str):
    return _ajustar_mlp(cfg, y_hist, cov, s) if cfg["tipo"] == "mlp" else _ajustar_sequencial(cfg, y_hist, cov, s)


def selecionar(treino: pd.DataFrame, cov: pd.DataFrame) -> dict:
    v = vencedores(rodar("rede", GRADE, ajustar, treino, cov, SERIES), GRADE)
    return {s: {"candidato": v[s], **GRADE[v[s]]} for s in SERIES}


def plotar_previsao(y, y_val, yhat, s, candidato):
    """A validação entra só aqui, para desenhar o realizado ao lado da previsão."""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y.index[-8 * M:], y.values[-8 * M:], lw=1, color="C0", label="treino (últimas 8 semanas)")
    ax.plot(y_val.index, y_val.values, lw=1, color="black", label="validação")
    ax.plot(yhat.index, yhat.values, lw=1.5, color="C4", label="rede")
    ax.axvline(TRAIN_END, color="gray", ls="--", lw=0.8)
    ax.set_title(f"{s} — rede {candidato} (média de {len(SEMENTES)} sementes)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(pasta_figuras("rede") / f"rede_previsao_{s}.png", dpi=120)
    plt.close(fig)


def rede(treino: pd.DataFrame, val: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    """Arquitetura vencedora do backtest em cada série, ajustada no treino inteiro."""
    escolhas = ler_escolhas()["rede"]
    previsoes = []
    for s in SERIES:
        cfg = escolhas[s]
        yhat, resid = ajustar(cfg, treino[s], cov, s)
        assert yhat.index.min() > TRAIN_END and len(yhat) == H
        print(f"[rede] {s:12s} {cfg['candidato']}")
        diagnosticar_residuos(resid, s, "rede")
        plotar_previsao(treino[s], val[s], yhat, s, cfg["candidato"])
        previsoes.append(pd.DataFrame({"date": yhat.index, "series": s, "modelo": "rede", "yhat": yhat.values}))
    return pd.concat(previsoes, ignore_index=True)
