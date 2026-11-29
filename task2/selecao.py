"""Escolhas por backtest, só com o treino: grava selecao/<familia>.csv e selecao/escolhas.json.

Demora bem mais que o main.py, por isso fica separado. O main.py só lê selecao/escolhas.json.
    python selecao.py                    # todas as famílias
    python selecao.py --familias linear  # só uma
"""
import argparse
import warnings

import matplotlib

matplotlib.use("Agg")

from backtest import gravar_escolha
from carregar import carregar, carregar_covariaveis

warnings.filterwarnings("ignore")

# nome -> módulo com selecionar(treino, cov) -> {série: cfg}
FAMILIAS: dict[str, str] = {
    "sarima": "sarima",  # d por ADF/KPSS, depois AIC com d e D fixos (não usa backtest)
    "linear": "linear",  # OLS direto x recursivo e conjuntos de colunas; depois Ridge/Lasso
    "arvore": "boosting",  # HistGradientBoosting x floresta, grade de árvores, profundidade e folha
    "rede": "rede",  # MLPs e redes sequenciais (GRU/LSTM) na mesma grade
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--familias", nargs="+", choices=list(FAMILIAS), default=list(FAMILIAS))
    args = parser.parse_args()

    treino, _ = carregar()  # a validação não é usada em nenhuma escolha
    cov = carregar_covariaveis()
    for familia in args.familias:
        modulo = __import__(FAMILIAS[familia])
        print(f"\n===== {familia}")
        gravar_escolha(familia, modulo.selecionar(treino, cov))


if __name__ == "__main__":
    main()
