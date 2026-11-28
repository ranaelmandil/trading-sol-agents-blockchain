r"""Phase C - etape 2 : LSTM / GRU v2 (features stationnaires, cible a 1 jour).

Lancer (depuis la racine du projet) :
    .\.venv\Scripts\python.exe models\train_lstm_v2.py            -> LSTM, resultats sur VALIDATION
    .\.venv\Scripts\python.exe models\train_lstm_v2.py --model gru -> GRU
    ... --final   -> affiche en plus le resultat sur le TEST (a faire UNE SEULE FOIS, a la fin)

Regle : on regle tout sur la validation. Le test ne sert qu'a l'evaluation finale.
"""
import argparse
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

SEQ_LENGTH = 30          # 30 bougies de 4h = 5 jours d'historique
EPOCHS = 40
BATCH_SIZE = 64
SEED = 42
TARGET = "target_6"      # rendement a 1 jour (6 bougies)
FEATURES = [
    "ret_1", "ret_3", "ret_6", "ret_18",
    "dist_sma10", "dist_sma30", "dist_sma100",
    "range_hl", "body", "vol_20", "vol_ratio",
    "rsi_c", "volume_rel",
]


def prepare_data(df):
    """Normalise (scaler ajuste sur le TRAIN seulement) et cree les sequences."""
    train_mask = (df["split"] == "train").to_numpy()

    scaler = StandardScaler().fit(df.loc[train_mask, FEATURES])
    X_all = np.clip(scaler.transform(df[FEATURES]), -5, 5)   # limite les valeurs extremes

    y_raw = df[TARGET].to_numpy(dtype=np.float64)
    t_mean = y_raw[train_mask].mean()
    t_std = y_raw[train_mask].std()
    y_all = (y_raw - t_mean) / t_std                          # cible centree-reduite (train)

    # sequence i = lignes [i-SEQ+1 ... i] ; elle est associee a la cible de la ligne i
    X_seq = sliding_window_view(X_all, SEQ_LENGTH, axis=0).transpose(0, 2, 1)
    X_seq = np.ascontiguousarray(X_seq, dtype=np.float32)
    idx = np.arange(SEQ_LENGTH - 1, len(df))
    y_seq = y_all[idx].astype(np.float32)
    split = df["split"].to_numpy()[idx]
    return X_seq, y_seq, idx, split, scaler, t_mean, t_std


def build_model(kind):
    from tensorflow.keras import Input, regularizers
    from tensorflow.keras.layers import GRU, LSTM, Dense, Dropout
    from tensorflow.keras.models import Sequential

    Rnn = LSTM if kind == "lstm" else GRU
    model = Sequential([
        Input(shape=(SEQ_LENGTH, len(FEATURES))),
        Rnn(32, kernel_regularizer=regularizers.l2(1e-4)),
        Dropout(0.3),
        Dense(16, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="huber")
    return model


def report(name, pred_ret, real_ret, fee_round_trip=0.002):
    """Metriques sur un ensemble. pred_ret / real_ret : rendements a 1 jour (en unites reelles)."""
    mae = np.mean(np.abs(real_ret - pred_ret))
    rmse = np.sqrt(np.mean((real_ret - pred_ret) ** 2))
    base_mae = np.mean(np.abs(real_ret))
    base_rmse = np.sqrt(np.mean(real_ret ** 2))
    corr = np.corrcoef(pred_ret, real_ret)[0, 1]
    ratio = pred_ret.std() / real_ret.std()
    dir_acc = np.mean((pred_ret > np.median(pred_ret)) == (real_ret > np.median(real_ret)))
    print(f"\n===== {name} =====")
    print(f"MAE  modele : {mae:.5f}   | reference rendement nul : {base_mae:.5f}")
    print(f"RMSE modele : {rmse:.5f}   | reference rendement nul : {base_rmse:.5f}")
    print(f"Correlation prediction/reel   : {corr:+.4f}   (> 0.05 = signal)")
    print(f"Ratio ecart-type pred/reel    : {ratio:.3f}    (proche de 0 = modele constant = MAUVAIS)")
    print(f"Precision directionnelle      : {dir_acc*100:.1f} %  (hasard ~ 50 %)")
    for q in (0.7, 0.9):
        sel = pred_ret > np.quantile(pred_ret, q)
        avg = real_ret[sel].mean()
        print(f"Top {int((1-q)*100):>2d} % des predictions : rdmt reel moyen a 1 jour {avg*100:+.3f} %"
              f"  (apres frais {(avg-fee_round_trip)*100:+.3f} %)")
    print(f"Toutes les bougies            : rdmt reel moyen a 1 jour {real_ret.mean()*100:+.3f} %")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lstm", "gru"], default="lstm")
    ap.add_argument("--final", action="store_true", help="afficher aussi le TEST (une seule fois)")
    args = ap.parse_args()

    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping
    random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

    df = pd.read_csv(BASE_DIR / "database" / "sol_prepared_v2.csv")
    X, y, idx, split, scaler, t_mean, t_std = prepare_data(df)
    tr, va, te = split == "train", split == "validation", split == "test"
    print(f"Sequences -> train {tr.sum()} | validation {va.sum()} | test {te.sum()}")

    model = build_model(args.model)
    model.fit(
        X[tr], y[tr], validation_data=(X[va], y[va]),
        epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True, verbose=1,
        callbacks=[EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)],
    )

    # predictions (remises en rendement reel a 1 jour)
    pred = model.predict(X, verbose=0).flatten() * t_std + t_mean
    real = df[TARGET].to_numpy()[idx]

    report(f"{args.model.upper()} v2 - VALIDATION", pred[va], real[va])
    if args.final:
        report(f"{args.model.upper()} v2 - TEST (evaluation finale)", pred[te], real[te])

    # sauvegardes
    name = f"{args.model}_v2"
    model.save(MODEL_DIR / f"{name}.keras")
    joblib.dump({"scaler": scaler, "features": FEATURES, "seq_length": SEQ_LENGTH,
                 "target": TARGET, "target_mean": t_mean, "target_std": t_std},
                MODEL_DIR / f"scaler_{name}.pkl")
    keep = [c for c in ["datetime", "open", "high", "low", "close", "volume",
                        "sma_10", "sma_30", "split", "target_return", TARGET] if c in df.columns]
    out = df.iloc[idx][keep].copy()
    out["predicted_return_6"] = pred
    out_path = BASE_DIR / "database" / f"predictions_{name}.csv"
    out.to_csv(out_path, index=False)
    print(f"\nModele : models/{name}.keras | Predictions : {out_path.name}")


if __name__ == "__main__":
    main()