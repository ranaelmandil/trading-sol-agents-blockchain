r"""Diagnostic des predictions du LSTM (Phase A).
Lancer : .\.venv\Scripts\python.exe models\diagnose_lstm.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
FEE_ROUND_TRIP = 0.002  # 0,1 % achat + 0,1 % vente

df = pd.read_csv(BASE_DIR / "database" / "lstm_predictions.csv")
pred = df["predicted_return"].to_numpy()
real = df["target_return"].to_numpy()

print("=== DIAGNOSTIC DU LSTM (donnees de test) ===")
print(f"Nombre de predictions        : {len(pred)}")
print(f"Moyenne des predictions      : {pred.mean():.6f}")
print(f"Ecart-type des predictions   : {pred.std():.6f}")
print(f"Ecart-type des vrais rdmts   : {real.std():.6f}")
print(f"  -> ratio (pred/reel)       : {pred.std() / real.std():.3f}")
print("     (proche de 0 = le modele predit presque toujours la meme valeur)")

corr = np.corrcoef(pred, real)[0, 1]
print(f"\nCorrelation prediction/reel  : {corr:.4f}")
print("  (0 = aucun lien ; > 0.05 = debut de signal ; negatif = mauvais)")

# precision directionnelle par rapport a la mediane des predictions
pred_up = pred > np.median(pred)
real_up = real > 0
print(f"\nPrecision directionnelle     : {(pred_up == real_up).mean() * 100:.1f} %")
print(f"Part de hausses reelles      : {real_up.mean() * 100:.1f} %  (le hasard donne ~50 %)")

print("\n=== SI ON ACHETAIT QUAND LA PREDICTION EST ELEVEE ===")
for q in [0.5, 0.7, 0.9]:
    thr = np.quantile(pred, q)
    sel = pred > thr
    if sel.sum() > 0:
        avg = real[sel].mean()
        print(f"Top {int((1-q)*100):>2d} % des predictions : {sel.sum():>4d} cas, "
              f"rendement moyen reel {avg*100:+.3f} %  "
              f"(apres frais {((avg - FEE_ROUND_TRIP))*100:+.3f} %)")
print(f"Reference (toutes les bougies) : rendement moyen reel {real.mean()*100:+.3f} %")