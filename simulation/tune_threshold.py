r"""Phase B - etape 1 : choisir le seuil de decision sur la VALIDATION.

Lancer : .\.venv\Scripts\python.exe -m simulation.tune_threshold

Regle de decision testee : "etre investi si la prediction du modele depasse un seuil".
Option : en plus, n'acheter que si le prix est au-dessus de sa moyenne mobile 30 (filtre de tendance).
On ne regarde QUE la validation. Le test reste intact.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from simulation.baselines import INITIAL_CAPITAL, simulate_long_only
from simulation.metrics import compute_metrics

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_NAME = "gru_v2"          # change en "lstm_v2" pour comparer

df = pd.read_csv(BASE_DIR / "database" / f"predictions_{MODEL_NAME}.csv")
val = df[df["split"] == "validation"].reset_index(drop=True)
pred = val["predicted_return_6"].to_numpy()
trend_ok = (val["close"] > val["sma_30"]).to_numpy()

print(f"Modele : {MODEL_NAME} | {len(val)} bougies de VALIDATION")
print(f"Predictions : min {pred.min()*100:+.2f} %  mediane {np.median(pred)*100:+.2f} %  max {pred.max()*100:+.2f} %")

rows = []
for use_filter in (False, True):
    for q in (0.5, 0.6, 0.7, 0.8, 0.9):
        thr = float(np.quantile(pred, q))
        signal = pred > thr
        if use_filter:
            signal = signal & trend_ok
        eq, trades, fees = simulate_long_only(val, signal.astype(int).tolist())
        m = compute_metrics(eq, trades, INITIAL_CAPITAL, fees)
        rows.append({
            "seuil_%": round(thr * 100, 3),
            "filtre_tendance": "oui" if use_filter else "non",
            "rendement_%": m["rendement_total_%"],
            "drawdown_%": m["max_drawdown_%"],
            "sharpe": m["sharpe"],
            "trades": m["nb_trades"],
            "frais": m["frais_totaux"],
        })

print("\n=== STRATEGIE MODELE - VALIDATION (frais 0,1 % inclus) ===")
print(pd.DataFrame(rows).to_string(index=False))
print("\nReferences validation : Cash 0 % | Buy and Hold -39.6 % | Croisement SMA +3.7 %")