import os
from pathlib import Path
import pandas as pd

# Sem isso o joblib tenta o `wmic` (removido do Windows 11) e imprime um traceback inofensivo.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count()))


ROOT = Path(__file__).resolve().parent
DADOS = ROOT / "dados"
FIG = ROOT / "figuras"
PREVISOES = ROOT / "previsoes_validacao.csv"
SERIES = ["store_total", "FOODS", "HOBBIES"]
H = 28  # horizonte de validação
M = 7  # sazonalidade semanal
TRAIN_END = pd.Timestamp("2016-03-27")
MODELOS_TASK1 = ["media", "naive", "naive_sazonal", "drift", "sarima"]
# Estratégia direta: todo lag é >= H, então o lag de um dia da validação sempre cai no treino.
LAGS = [28, 35, 42, 49]
JANELA_MEDIA = (28, 55)  # média de y[t-28], ..., y[t-55]
# Conjuntos de colunas de y testados no backtest (os de calendário e covariáveis entram em todos).
CONJUNTOS = {
    "lags": (LAGS, None),
    "media": ([], JANELA_MEDIA),
    "ambos": (LAGS, JANELA_MEDIA),
}
# Estratégia recursiva: lags curtos, preenchidos no horizonte com a própria previsão.
LAGS_RECURSIVOS = [1, 2, 3, 4, 5, 6, 7, 14, 21, 28]

# Backtest: 7 origens (domingos, a cada 28 dias). A última janela termina em 2016-03-27, a origem real.
ORIGENS = pd.date_range(end="2016-02-28", periods=7, freq="28D")
SELECAO = ROOT / "selecao"


def pasta_figuras(nome: str) -> Path:
    pasta = FIG / nome
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta
