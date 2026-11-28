r"""Phase B - etape 3 : backtest avec les 4 agents (rejoue le passe bougie par bougie).

Lancer :
    .\.venv\Scripts\python.exe -m simulation.backtest            -> VALIDATION
    .\.venv\Scripts\python.exe -m simulation.backtest --final    -> ajoute le TEST (une seule fois !)
"""
import argparse
from pathlib import Path

import pandas as pd

from agents.execution_agent import ExecutionAgent
from agents.prediction_agent import PredictionAgent
from agents.risk_agent import RiskAgent
from agents.strategy_agent import StrategyAgent
from simulation.baselines import FEE_RATE, INITIAL_CAPITAL, simulate_long_only
from simulation.metrics import compute_metrics
from simulation.portfolio import Portfolio

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_NAME = "gru_v2"
THRESHOLD = 0.004          # +0,40 % : choisi sur la validation


def run_backtest(split="validation", threshold=THRESHOLD, stop_loss=0.10,
                 max_exposure=1.0, ledger=None, model_name=MODEL_NAME):
    df = pd.read_csv(BASE_DIR / "database" / f"predictions_{model_name}.csv")
    data = df[df["split"] == split].reset_index(drop=True)

    portfolio = Portfolio(INITIAL_CAPITAL, FEE_RATE)
    predictor = PredictionAgent(data)
    strategy = StrategyAgent(threshold)
    risk = RiskAgent(max_exposure=max_exposure, stop_loss=stop_loss)
    executor = ExecutionAgent(portfolio, ledger)

    pending = ("HOLD", 0.0, "", 0.0, "HOLD")   # ordre decide a la cloture precedente
    equity, events = [], []

    for t in range(len(data)):
        # 1) execution a l'OUVERTURE de la bougie t de l'ordre decide a la cloture de t-1
        action, fraction, reason, pred_used, signal_used = pending
        if action != "HOLD":
            ev = executor.execute(action, fraction, data.loc[t, "open"],
                                  data.loc[t, "datetime"], pred_used, signal_used, reason)
            if ev:
                events.append(ev)
        # 2) valeur du portefeuille a la cloture
        close = data.loc[t, "close"]
        equity.append(portfolio.value(close))
        # 3) decision pour la bougie suivante (infos disponibles a la cloture de t)
        pred = predictor.get_prediction(t)
        signal = strategy.decide(pred, portfolio.qty > 0)
        action, fraction, reason = risk.review(signal, portfolio, close, t)
        pending = (action, fraction, reason, pred, signal)

    trades = list(portfolio.closed_trades)
    if portfolio.qty > 0:   # position encore ouverte a la fin : comptee au dernier cours
        last = portfolio.qty * data.loc[len(data) - 1, "close"] * (1 - FEE_RATE)
        trades.append({"pnl": last - portfolio.entry_value})
    metrics = compute_metrics(equity, trades, INITIAL_CAPITAL, portfolio.total_fees)
    return metrics, equity, events, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    splits = ["validation"] + (["test"] if args.final else [])

    for split in splits:
        rows = {}
        _, _, _, data = run_backtest(split)
        for label, sl in [("Agents sans stop-loss", None), ("Agents + stop-loss 10 %", 0.10)]:
            rows[label], _, _, _ = run_backtest(split, stop_loss=sl)
        # references
        n = len(data)
        for name, sig in [("Buy and Hold", [1] * n),
                          ("Croisement SMA 10/30", (data["sma_10"] > data["sma_30"]).astype(int).tolist()),
                          ("Cash", [0] * n)]:
            eq, tr, fees = simulate_long_only(data, sig)
            rows[name] = compute_metrics(eq, tr, INITIAL_CAPITAL, fees)
        print(f"\n=== {split.upper()} ({len(data)} bougies, seuil {THRESHOLD*100:.2f} %, frais 0,1 %) ===")
        print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()