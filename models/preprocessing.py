
from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. CHEMINS DES FICHIERS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "database"

INPUT_FILE = DATA_DIR / "SOL_USDT_4h.csv"
OUTPUT_FILE = DATA_DIR / "sol_prepared.csv"


def prepare_data():

    print("Chargement du dataset SOL/USDT...")

    # ==========================================
    # 2. CHARGEMENT DES DONNEES
    # ==========================================

    df = pd.read_csv(INPUT_FILE)

    print("Nombre de lignes initial :", len(df))
    print("Colonnes :", df.columns.tolist())

    # Conversion des dates
    df["datetime"] = pd.to_datetime(
        df["datetime"],
        utc=True,
        errors="coerce"
    )

    # Conversion des valeurs numeriques
    columns = ["open", "high", "low", "close", "volume"]

    for col in columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # ==========================================
    # 3. NETTOYAGE DES DONNEES
    # ==========================================

    # Supprimer les valeurs manquantes
    df = df.dropna(subset=["datetime"] + columns)

    # Trier chronologiquement
    df = df.sort_values("datetime")

    # Supprimer les dates dupliquees
    df = df.drop_duplicates(subset=["datetime"])

    # Verifier la coherence des prix
    valid = (
        (df["low"] > 0)
        & (df["high"] >= df[["open", "close", "low"]].max(axis=1))
        & (df["low"] <= df[["open", "close"]].min(axis=1))
        & (df["volume"] >= 0)
    )

    df = df.loc[valid].copy()

    # Supprimer les bougies non terminees
    now = pd.Timestamp.now(tz="UTC")

    df = df[
        df["datetime"] + pd.Timedelta(hours=4) <= now
    ].copy()

    # ==========================================
    # 4. INDICATEURS TECHNIQUES
    # ==========================================

    # Rendement sur 4 heures
    df["return"] = df["close"].pct_change()

    # Moyennes mobiles
    df["sma_10"] = df["close"].rolling(10).mean()
    df["sma_30"] = df["close"].rolling(30).mean()

    # Volatilite
    df["volatility"] = (
        df["return"].rolling(20).std()
    )

    # RSI sur 14 periodes
    delta = df["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["rsi"] = 100 - (100 / (1 + rs))

    df.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "rsi"
    ] = 100

    df.loc[
        (avg_loss == 0) & (avg_gain == 0),
        "rsi"
    ] = 50

    # ==========================================
    # 5. VARIABLE CIBLE DU DEEP LEARNING
    # ==========================================

    # Rendement de la prochaine bougie 4H
    df["target_return"] = (
        df["close"].shift(-1) / df["close"] - 1
    )

    # Supprimer les lignes incompletes
    df = df.dropna().reset_index(drop=True)

    # ==========================================
    # 6. SEPARATION CHRONOLOGIQUE
    # ==========================================

    n = len(df)

    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    df["split"] = "test"

    df.loc[
        :train_end - 1,
        "split"
    ] = "train"

    df.loc[
        train_end:val_end - 1,
        "split"
    ] = "validation"

    # ==========================================
    # 7. SAUVEGARDE
    # ==========================================

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nPRETRAITEMENT TERMINE !")

    print("Nombre total :", len(df))

    print(
        "Train :",
        (df["split"] == "train").sum()
    )

    print(
        "Validation :",
        (df["split"] == "validation").sum()
    )

    print(
        "Test :",
        (df["split"] == "test").sum()
    )

    print("\nFichier cree :", OUTPUT_FILE)


if __name__ == "__main__":
    prepare_data()
