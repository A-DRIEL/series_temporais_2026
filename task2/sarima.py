"""SARIMA por série: D pelo diagnóstico, d por teste de estacionariedade, depois p, q, P, Q por AIC.

Regras fixadas antes de qualquer ajuste (ver README):
1. D = 1 (m = 7): a ACF no nível tem picos de ~0,8 em 7, 14, ... que quase não caem.
2. d sequencial a partir de 0 em (1 - B^7) y: para no menor d em que o ADF rejeita a raiz unitária
   E o KPSS não rejeita a estacionariedade (5%). Se os dois discordam, diferencia mais uma vez.
3. Com d e D fixos, grade automática p, q em {0, 1, 2} e P, Q em {0, 1}; vence o menor AIC entre os
   ajustes que convergiram. O AIC nunca compara modelos com d ou D diferentes.
4. Restrições de estacionariedade e invertibilidade ligadas, maxiter = 1000; coeficientes do vencedor
   declarados, com alerta quando |coef| > 0,95.
5. Sai da disputa o candidato com raiz AR não sazonal de módulo < 1,05: o AR encosta numa raiz unitária,
   um d = 1 disfarçado que a regra 2 já descartou (em geral com uma raiz MA perto dela, quase cancelando).
"""
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

from backtest import ler_escolhas
from carregar import limpar_natal
from config import H, M, SELECAO, SERIES, TRAIN_END, pasta_figuras
from diagnostico_series import marcar_sazonais

D_SAZONAL = 1
D_MAX = 2
ALFA = 0.05
GRADE_PQ = [0, 1, 2]
GRADE_PQ_SAZONAL = [0, 1]
MAXITER = 1000
PERTO_DE_UM = 0.95
RAIZ_PERTO = 1.05


def ordens() -> dict[str, tuple[tuple, tuple]]:
    """Ordem vencedora de cada série, gravada por `python selecao.py --familias sarima`."""
    escolhas = ler_escolhas()["sarima"]
    return {s: (tuple(escolhas[s]["ordem"]), tuple(escolhas[s]["sazonal"])) for s in SERIES}


def ajustar(y: pd.Series, ordem: tuple, sazonal: tuple):
    """Ajusta o SARIMA na série de treino, com os zeros de Natal interpolados."""
    modelo = SARIMAX(limpar_natal(y), order=ordem, seasonal_order=sazonal + (M,),
                     enforce_stationarity=True, enforce_invertibility=True)
    return modelo.fit(disp=False, maxiter=MAXITER)


def escolher_d(y: pd.Series) -> tuple[int, list[dict]]:
    """Menor d em que (1 - B)^d (1 - B^7) y passa no ADF e no KPSS (regra 2)."""
    z = limpar_natal(y).diff(M).dropna()
    testes = []
    for d in range(D_MAX + 1):
        p_adf = float(adfuller(z, autolag="AIC")[1])
        p_kpss = float(kpss(z, regression="c", nlags="auto")[1])  # o statsmodels trunca em [0,01; 0,10]
        estacionaria = p_adf < ALFA and p_kpss >= ALFA
        testes.append({"d": d, "adf_p": p_adf, "kpss_p": p_kpss, "estacionaria": estacionaria})
        if estacionaria:
            return d, testes
        z = z.diff().dropna()
    raise RuntimeError(f"nenhum d <= {D_MAX} passou nos dois testes")


def coeficientes(res) -> dict[str, float]:
    return {nome: float(valor) for nome, valor in res.params.items() if nome != "sigma2"}


def menores_raizes(res) -> tuple[float, float]:
    """Menor módulo das raízes de 1 - φ1 B - ... (AR) e de 1 + θ1 B + ... (MA), só a parte não sazonal.

    res.arroots/res.maroots não servem: incluem o polinômio sazonal, cujas raízes ficam perto de 1
    sempre que Θ é grande.
    """
    def menor(prefixo: str, sinal: int) -> float:
        coefs = [v for k, v in res.params.items() if k.startswith(f"{prefixo}.L")]
        return float(abs(np.polynomial.polynomial.polyroots([1, *(sinal * c for c in coefs)])).min()) if coefs else float("inf")
    return menor("ar", -1), menor("ma", 1)


def selecionar(treino: pd.DataFrame, cov: pd.DataFrame) -> dict:
    """Regras 1 a 4 para cada série, só no treino. Grava selecao/sarima.csv com a grade inteira."""
    escolha, linhas = {}, []
    for s in SERIES:
        d, testes = escolher_d(treino[s])
        for t in testes:
            print(f"[sarima] {s:12s} d={t['d']}  ADF p={t['adf_p']:.2e}  KPSS p={t['kpss_p']:.3f}  "
                  f"{'estacionária' if t['estacionaria'] else 'diferencia mais'}")
        for p, q, P, Q in product(GRADE_PQ, GRADE_PQ, GRADE_PQ_SAZONAL, GRADE_PQ_SAZONAL):
            res = ajustar(treino[s], (p, d, q), (P, D_SAZONAL, Q))
            raiz_ar, raiz_ma = menores_raizes(res)
            linhas.append({"series": s, "ordem": f"({p},{d},{q})({P},{D_SAZONAL},{Q})_{M}", "p": p, "d": d, "q": q,
                           "P": P, "D": D_SAZONAL, "Q": Q, "aic": res.aic, "bic": res.bic,
                           "convergiu": bool(res.mle_retvals["converged"]),
                           "menor_raiz_ar": raiz_ar, "menor_raiz_ma": raiz_ma,
                           "ar_quase_unitario": raiz_ar < RAIZ_PERTO})
        grade = pd.DataFrame([l for l in linhas if l["series"] == s])
        fora = grade[grade["ar_quase_unitario"]].sort_values("aic")
        validos = grade[grade["convergiu"] & ~grade["ar_quase_unitario"]].sort_values("aic")
        print(f"[sarima] {s:12s} fora da disputa: {int((~grade['convergiu']).sum())} sem convergência, "
              f"{len(fora)} com raiz AR < {RAIZ_PERTO} "
              f"(menor AIC entre estes: {fora.ordem.iloc[0] if len(fora) else '-'})")
        melhor = validos.iloc[0]
        ordem = [int(melhor.p), d, int(melhor.q)]
        sazonal = [int(melhor.P), D_SAZONAL, int(melhor.Q)]
        res = ajustar(treino[s], tuple(ordem), tuple(sazonal))
        coefs = coeficientes(res)
        print(f"[sarima] {s:12s} vencedor {melhor.ordem}  AIC={melhor.aic:.1f}  "
              f"(2º: {validos.iloc[1].ordem}, ΔAIC={validos.aic.iloc[1] - melhor.aic:.1f})  "
              f"menor raiz AR={melhor.menor_raiz_ar:.3f}  MA={melhor.menor_raiz_ma:.3f}")
        print("         " + "  ".join(f"{k}={v:.3f}" + (" (perto de ±1)" if abs(v) > PERTO_DE_UM else "")
                                     for k, v in coefs.items()))
        escolha[s] = {"ordem": ordem, "sazonal": sazonal, "aic": float(melhor.aic), "testes_d": testes,
                      "coeficientes": coefs, "menor_raiz_ar": float(melhor.menor_raiz_ar),
                      "menor_raiz_ma": float(melhor.menor_raiz_ma)}
    SELECAO.mkdir(exist_ok=True)
    pd.DataFrame(linhas).to_csv(SELECAO / "sarima.csv", index=False, float_format="%.2f")
    return escolha


def ljung_box(res, ordem: tuple, sazonal: tuple) -> pd.Series:
    """p-valores do Ljung-Box nos resíduos (sem os primeiros, que dependem da inicialização difusa)."""
    n_params = ordem[0] + ordem[2] + sazonal[0] + sazonal[2]
    queima = ordem[1] + sazonal[1] * M
    return acorr_ljungbox(res.resid.iloc[queima:], lags=[14, 28], model_df=n_params)["lb_pvalue"]


def plotar_residuos(res, s: str, titulo: str) -> None:
    resid = res.resid.iloc[M + 1:]
    fig = plt.figure(figsize=(12, 7))
    ax1 = fig.add_subplot(2, 1, 1)
    ax1.plot(resid.index, resid.values, lw=0.6)
    ax1.axhline(0, color="gray", lw=0.8)
    ax1.set_title(f"Resíduos — {s} — {titulo}")
    ax_acf = fig.add_subplot(2, 2, 3)
    plot_acf(resid, lags=35, ax=ax_acf, zero=False, auto_ylims=True, title=f"ACF dos resíduos — {s}")
    marcar_sazonais(ax_acf, 35)
    ax_pacf = fig.add_subplot(2, 2, 4)
    plot_pacf(resid, lags=35, ax=ax_pacf, zero=False, auto_ylims=True, method="ywm", title=f"PACF dos resíduos — {s}")
    marcar_sazonais(ax_pacf, 35)
    fig.tight_layout()
    fig.savefig(pasta_figuras("sarima") / f"sarima_residuos_{s}.png", dpi=120)
    plt.close(fig)


def plotar_previsao(y: pd.Series, y_val: pd.Series, prev, s: str, titulo: str) -> None:
    """A validação entra só aqui, para desenhar o realizado ao lado da previsão."""
    ic = prev.conf_int(alpha=0.05)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y.index[-8 * M:], y.values[-8 * M:], lw=1, color="C0", label="treino (últimas 8 semanas)")
    ax.plot(y_val.index, y_val.values, lw=1, color="black", label="validação")
    ax.plot(prev.predicted_mean.index, prev.predicted_mean.values, lw=1.5, color="C1", label="SARIMA")
    ax.fill_between(ic.index, ic.iloc[:, 0], ic.iloc[:, 1], color="C1", alpha=0.2, label="IC 95%")
    ax.axvline(TRAIN_END, color="gray", ls="--", lw=0.8)
    ax.set_title(f"{s} — {titulo}")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(pasta_figuras("sarima") / f"sarima_previsao_{s}.png", dpi=120)
    plt.close(fig)


def sarima(treino: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Ajusta o SARIMA escolhido de cada série só com o treino e prevê os H dias seguintes (formato longo)."""
    previsoes = []
    for s, (ordem, sazonal) in ordens().items():
        titulo = f"SARIMA{ordem}{sazonal}_{M}"
        res = ajustar(treino[s], ordem, sazonal)
        prev = res.get_forecast(H)
        yhat = prev.predicted_mean
        assert yhat.index.min() > TRAIN_END and len(yhat) == H

        lb = ljung_box(res, ordem, sazonal)
        coefs = "  ".join(f"{nome}={valor:.3f}" for nome, valor in coeficientes(res).items())
        print(f"[sarima] {s:12s} {titulo}  AIC={res.aic:.1f}  convergiu={res.mle_retvals['converged']}  "
              f"Ljung-Box p(14)={lb[14]:.3f}  p(28)={lb[28]:.3f}")
        print(f"         {coefs}")

        plotar_residuos(res, s, titulo)
        plotar_previsao(treino[s], val[s], prev, s, titulo)
        previsoes.append(pd.DataFrame({"date": yhat.index, "series": s, "modelo": "sarima", "yhat": yhat.values}))
    return pd.concat(previsoes, ignore_index=True)
