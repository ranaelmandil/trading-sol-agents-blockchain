r"""Phase C - etape 1 : features STATIONNAIRES + cibles (sans fuite du futur).
Lire   : database/sol_prepared.csv   (cree par preprocessing.py)
Ecrire : database/sol_prepared_v2.csv
Lancer : .\.venv\Scripts\python.exe models\features_v2.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
HORIZON = 6  # 6 bougies de 4h = 1 jour

FEATURES_V2 = [
    "ret_1", "ret_3", "ret_6", "ret_18",
    "dist_sma10", "dist_sma30", "dist_sma100",
    "range_hl", "body", "vol_20", "vol_ratio",
    "rsi_c", "volume_rel",
]


def build_features(df):
    """Toutes les features utilisent uniquement le present et le passe."""
    c = df["close"]
    df["ret_1"] = c.pct_change(1)
    df["ret_3"] = c.pct_change(3)
    df["ret_6"] = c.pct_change(6)
    df["ret_18"] = c.pct_change(18)
    df["dist_sma10"] = c / c.rolling(10).mean() - 1
    df["dist_sma30"] = c / c.rolling(30).mean() - 1
    df["dist_sma100"] = c / c.rolling(100).mean() - 1
    df["range_hl"] = (df["high"] - df["low"]) / c
    df["body"] = (c - df["open"]) / df["open"]
    df["vol_20"] = df["ret_1"].rolling(20).std()
    df["vol_ratio"] = df["vol_20"] / df["ret_1"].rolling(100).std()
    df["rsi_c"] = (df["rsi"] - 50) / 50            # centre autour de 0
    df["volume_rel"] = np.log((df["volume"] + 1) / (df["volume"].rolling(30).mean() + 1))
    return df


def build_targets(df):
    df["target_return"] = c1 = df["close"].shift(-1) / df["close"] - 1
    df["target_up"] = (c1 > 0).astype(int)
    df["target_6"] = df["close"].shift(-HORIZON) / df["close"] - 1  # rendement a 1 jour
    return df


def purge_boundaries(df, n=HORIZON):
    """Retire les n dernieres lignes de train et validation : leur cible a
    horizon n regarde dans l'ensemble suivant (fuite aux frontieres)."""
    drop = []
    for s in ["train", "validation"]:
        drop += df.index[df["split"] == s][-n:].tolist()
    return df.drop(index=drop)


if __name__ == "__main__":
    df = pd.read_csv(BASE_DIR / "database" / "sol_prepared.csv")
    df = build_features(df)
    df = build_targets(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=FEATURES_V2 + ["target_return", "target_6"])
    df = purge_boundaries(df).reset_index(drop=True)
    out = BASE_DIR / "database" / "sol_prepared_v2.csv"
    df.to_csv(out, index=False)

    print("FEATURES V2 CREEES")
    print("Lignes :", len(df), "|", df["split"].value_counts().to_dict())
    print("\nCORRELATION feature -> rendement futur a 1 jour (target_6)")
    print("(|valeur| > 0.03 = signal faible ; > 0.06 = interessant)")
    rows = []
    for f in FEATURES_V2:
        r = {"feature": f}
        for s in ["train", "validation"]:
            d = df[df["split"] == s]
            r[s] = round(d[f].corr(d["target_6"]), 3)
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nFichier cree :", out)