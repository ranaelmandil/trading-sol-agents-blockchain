
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import joblib

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "database" / "sol_prepared.csv"
MODEL_DIR = BASE_DIR / "models"

SEQ_LENGTH = 60
EPOCHS = 30
BATCH_SIZE = 32

FEATURES = [
    "return",
    "volume",
    "sma_10",
    "sma_30",
    "volatility",
    "rsi"
]

np.random.seed(42)
tf.random.set_seed(42)

# ==========================================
# 2. CHARGEMENT DES DONNEES
# ==========================================

print("Chargement des donnees preparees...")

df = pd.read_csv(DATA_FILE)
df["datetime"] = pd.to_datetime(df["datetime"], utc=True)

train_mask = df["split"] == "train"

# Normalisation uniquement sur le train
scaler = StandardScaler()
scaler.fit(df.loc[train_mask, FEATURES])

X_scaled = scaler.transform(df[FEATURES])

# Cible : rendement futur
y_values = df["target_return"].to_numpy(dtype=np.float32)

# ==========================================
# 3. CREATION DES SEQUENCES
# ==========================================

def create_sequences(X, y, sequence_length):
    X_seq = []
    y_seq = []
    indices = []

    for i in range(sequence_length - 1, len(X)):
        # Informations disponibles jusqu'a i
        X_seq.append(X[i - sequence_length + 1:i + 1])
        y_seq.append(y[i])
        indices.append(i)

    return (
        np.array(X_seq, dtype=np.float32),
        np.array(y_seq, dtype=np.float32),
        np.array(indices)
    )


X, y, indices = create_sequences(
    X_scaled, y_values, SEQ_LENGTH
)

splits = df.iloc[indices]["split"].to_numpy()

X_train = X[splits == "train"]
y_train = y[splits == "train"]

X_val = X[splits == "validation"]
y_val = y[splits == "validation"]

X_test = X[splits == "test"]
y_test = y[splits == "test"]
test_indices = indices[splits == "test"]

print("Train :", X_train.shape)
print("Validation :", X_val.shape)
print("Test :", X_test.shape)

# ==========================================
# 4. CONSTRUCTION DU MODELE LSTM
# ==========================================

print("\nConstruction du modele LSTM...")

model = Sequential([
    Input(shape=(SEQ_LENGTH, len(FEATURES))),

    LSTM(64, return_sequences=True),
    Dropout(0.2),

    LSTM(32),
    Dropout(0.2),

    Dense(16, activation="relu"),
    Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

model.summary()

# ==========================================
# 5. ENTRAINEMENT
# ==========================================

print("\nDebut de l'entrainement...")

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=False,
    callbacks=[early_stop],
    verbose=1
)

# ==========================================
# 6. EVALUATION SUR LE TEST
# ==========================================

print("\nEvaluation sur les donnees de test...")

predictions = model.predict(
    X_test, verbose=0
).flatten()

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

# Reference simple : rendement predit = 0
baseline_mae = mean_absolute_error(
    y_test, np.zeros_like(y_test)
)
baseline_rmse = np.sqrt(
    mean_squared_error(y_test, np.zeros_like(y_test))
)

print("\nRESULTATS DU LSTM")
print("MAE :", round(mae, 6))
print("RMSE :", round(rmse, 6))

print("\nREFERENCE RENDEMENT NUL")
print("MAE :", round(baseline_mae, 6))
print("RMSE :", round(baseline_rmse, 6))

# ==========================================
# 7. SAUVEGARDE DU MODELE
# ==========================================

model.save(MODEL_DIR / "lstm_model.keras")

joblib.dump(
    scaler,
    MODEL_DIR / "scaler.pkl"
)

# Sauvegarde des predictions pour le backtest
results = df.iloc[test_indices][[
    "datetime",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "target_return"
]].copy()

results["predicted_return"] = predictions

results.to_csv(
    BASE_DIR / "database" / "lstm_predictions.csv",
    index=False
)

print("\nModele sauvegarde !")
print("Fichier : models/lstm_model.keras")
print("Scaler : models/scaler.pkl")
print("Predictions : database/lstm_predictions.csv")
print("\nENTRAINEMENT TERMINE !")
