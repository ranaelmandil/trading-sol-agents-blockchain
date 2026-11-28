r"""Pipeline complet : agents + portefeuille + backtest + blockchain.

    .\.venv\Scripts\python.exe main.py            -> VALIDATION (ledger_validation.json)
    .\.venv\Scripts\python.exe main.py --final    -> + TEST (ledger_test.json) : a faire UNE SEULE FOIS
"""
import argparse
from pathlib import Path

import pandas as pd

from blockchain import Blockchain
from simulation.backtest import THRESHOLD, run_backtest

BASE_DIR = Path(__file__).resolve().parent
STOP_LOSS = 0.10          # parametres figes : GRU, seuil 0,40 %, stop-loss 10 %, frais 0,1 %


def run(split):
    ledger = Blockchain()
    metrics, equity, events, data = run_backtest(split, threshold=THRESHOLD,
                                                 stop_loss=STOP_LOSS, ledger=ledger)
    db = BASE_DIR / "database"
    ledger_path = db / f"ledger_{split}.json"
    ledger.export_json(ledger_path)
    ok, msg = Blockchain.load_json(ledger_path).verify()

    pd.DataFrame({"datetime": data["datetime"], "close": data["close"],
                  "equity": equity}).to_csv(db / f"equity_{split}.csv", index=False)

    print(f"\n=== {split.upper()} : {data['datetime'].iloc[0]} -> {data['datetime'].iloc[-1]} ===")
    for k, v in metrics.items():
        print(f"  {k:<24}: {v}")
    print(f"  blocs enregistres       : {len(ledger.chain) - 1} transactions (+1 bloc de depart)")
    print(f"  verification blockchain : {msg}")
    print(f"  fichier registre        : {ledger_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    run("validation")
    if args.final:
        run("test")