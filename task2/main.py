import argparse
import warnings

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from baselines import calcular_baselines
from boosting import boosting
from carregar import carregar, carregar_covariaveis
from config import PREVISOES
from diagnostico_series import diagnostico
from grafico_metricas import plotar_metricas
from linear import linear
from metricas import salvar_metricas
from rede import rede
from sarima import sarima
from sarimax import sarimax

warnings.filterwarnings("ignore")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduz previsoes_validacao.csv e metricas.csv a partir de "
                                                 "dados/ e de selecao/escolhas.json (gerado por selecao.py).")
    parser.add_argument("--diagnostico", action="store_true", help="refaz também as figuras de diagnóstico")
    args = parser.parse_args()

    treino, val = carregar()
    cov = carregar_covariaveis()
    if args.diagnostico:
        diagnostico(treino)

    previsoes = pd.concat([calcular_baselines(treino, val), sarima(treino, val), linear(treino, val, cov),
                           boosting(treino, val, cov), rede(treino, val, cov), sarimax(treino, val, cov)],
                          ignore_index=True)
    previsoes.to_csv(PREVISOES, index=False)
    metricas = salvar_metricas(treino, val, previsoes)
    plotar_metricas(metricas)
    print("\nMétricas na validação (menor é melhor):")
    for serie, grupo in metricas.groupby("series", sort=False):
        print(f"\n{serie}")
        print("  {:<16} {:>10} {:>10} {:>10}".format("modelo", "MAE", "RMSE", "MASE"))
        for linha in grupo.itertuples(index=False):
            print("  {:<16} {:>10.3f} {:>10.3f} {:>10.3f}".format(
                linha.modelo, linha.mae, linha.rmse, linha.mase
            ))


if __name__ == '__main__':
    main()
