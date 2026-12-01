import pandas as pd
import numpy as np
from config import DADOS, H, TRAIN_END


def carregar() -> tuple[pd.DataFrame, pd.DataFrame]:
    treino = pd.read_csv(DADOS / "treino.csv", parse_dates=["date"], index_col="date").asfreq("D")
    val = pd.read_csv(DADOS / "validacao.csv", parse_dates=["date"], index_col="date")
    # Garantia contra vazamento: nada depois de 2016-03-27 entra no ajuste.
    assert treino.index.max() == TRAIN_END
    assert val.index.min() > TRAIN_END and len(val) == H
    return treino, val


def carregar_covariaveis() -> pd.DataFrame:
    """SNAP, eventos e preço semanal, de 2011-01-29 a 2016-05-22 (já conhecidos na origem)."""
    cov = pd.read_csv(DADOS / "covariaveis.csv", parse_dates=["date"], index_col="date").asfreq("D")
    assert cov.index.max() >= TRAIN_END + pd.Timedelta(days=H)
    return cov


def limpar_natal(y: pd.Series) -> pd.Series:
    """Zeros de 25/12 (loja fechada) viram NaN e são interpolados. Usado só no ajuste do SARIMA."""
    y = y.astype(float).copy()
    natal = (y.index.month == 12) & (y.index.day == 25)
    y[natal] = np.nan
    return y.interpolate()