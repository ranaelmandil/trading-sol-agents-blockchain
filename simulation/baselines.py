r"""Strategies de reference (Phase A) : Cash, Buy and Hold, croisement SMA 10/30.
Lancer depuis la racine du projet :
    .\.venv\Scripts\python.exe -m simulation.baselines
"""
from pathlib import Path

import pandas as pd

from simulation.metrics import compute_metrics

BASE_DIR = Path(__file__).resolve().parent.parent
INITIAL_CAPITAL = 10_000.0
FEE_RATE = 0.001  # 0,1 % par operation (achat ou vente)


def load_split(split="test"):
    df = pd.read_csv(BASE_DIR / "database" / "sol_prepared.csv")
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    return df[df["split"] == split].reset_index(drop=True)


def simulate_long_only(df, signal, capital=INITIAL_CAPITAL, fee_rate=FEE_RATE):
    """Simulation long uniquement (acheter / vendre / conserver).

    signal[t] = 1 (etre investi) ou 0 (etre en cash), calcule avec les infos
    disponibles A LA CLOTURE de la bougie t. L'ordre est execute a
    l'OUVERTURE de la bougie t+1 (pas de triche sur le prix).
    """
    cash, qty = capital, 0.0
    equity, trades = [], []
    total_fees = 0.0
    entry_value = 0.0
    n = len(df)

    for t in range(n):
        # 1) executer la decision prise a la cloture de la bougie precedente
        if t > 0:
            want = int(signal[t - 1])
            price = df.loc[t, "open"]
            if want == 1 and qty == 0:            # ACHAT : tout le cash
                fee = cash * fee_rate
                qty = (cash - fee) / price
                total_fees += fee
                entry_value = cash
                cash = 0.0
            elif want == 0 and qty > 0:           # VENTE : toute la position
                gross = qty * price
                fee = gross * fee_rate
                cash = gross - fee
                total_fees += fee
                trades.append({"pnl": cash - entry_value})
                qty = 0.0
        # 2) valoriser le portefeuille a la cloture
        equity.append(cash + qty * df.loc[t, "close"])

    # cloture de la derniere position ouverte (pour compter le dernier trade)
    if qty > 0:
        last = qty * df.loc[n - 1, "close"] * (1 - fee_rate)
        trades.append({"pnl": last - entry_value})

    return equity, trades, total_fees


def run_all(split="test"):
    df = load_split(split)
    n = len(df)
    strategies = {
        "Cash (ne rien faire)": [0] * n,
        "Buy and Hold": [1] * n,
        "Croisement SMA 10/30": (df["sma_10"] > df["sma_30"]).astype(int).tolist(),
    }
    rows = {}
    for name, sig in strategies.items():
        eq, trades, fees = simulate_long_only(df, sig)
        rows[name] = compute_metrics(eq, trades, INITIAL_CAPITAL, fees)
    return df, pd.DataFrame(rows).T


if __name__ == "__main__":
    for split in ["validation", "test"]:
        df, res = run_all(split)
        print(f"\n=== {split.upper()} : {df['datetime'].iloc[0].date()} -> "
              f"{df['datetime'].iloc[-1].date()} ({len(df)} bougies) ===")
        print(res.to_string())