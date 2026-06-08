import argparse
import pandas as pd

from src import config, data
from src.inference import RiskScorer


def barra(prob, n=24):
    cheio = int(round(prob * n))
    return "#" * cheio + "." * (n - cheio)


def mostrar(i, linha):
    print(f"\nCliente {i}")
    print(f"  Adimplente   {linha['prob_adimplente']*100:5.1f}%  [{barra(linha['prob_adimplente'])}]")
    print(f"  Inadimplente {linha['prob_inadimplente']*100:5.1f}%  [{barra(linha['prob_inadimplente'])}]")
    print(f"  Score: {linha['score']}/1000  |  Risco: {linha['faixa_risco']}")
    print(f"  Predicao: {'INADIMPLENTE' if linha['predicao'] == 1 else 'ADIMPLENTE'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="csv de clientes (separador ;)")
    ap.add_argument("--output", help="csv de saida")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()

    scorer = RiskScorer()

    if args.demo or not args.input:
        df = data.clean(data.load_raw())
        amostra = df.drop(columns=[config.TARGET]).sample(5, random_state=7)
        res = scorer.predict(amostra)
        print("5 clientes de exemplo:")
        for i, (_, linha) in enumerate(res.iterrows(), 1):
            mostrar(i, linha)
        return

    df = pd.read_csv(args.input, sep=config.SEP)
    res = scorer.predict(df)
    saida = pd.concat([df.reset_index(drop=True), res], axis=1)
    if args.output:
        saida.to_csv(args.output, sep=config.SEP, index=False)
        print(f"{len(saida)} predicoes em {args.output}")
        print(res["faixa_risco"].value_counts().to_string())
    else:
        print(saida.to_string())


if __name__ == "__main__":
    main()
