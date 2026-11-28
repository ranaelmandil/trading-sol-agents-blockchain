"""Agent 1 - PREVISION : fournit la prevision de rendement du modele GRU/LSTM.

Les previsions ont ete calculees avec models/train_lstm_v2.py (chaque prevision n'utilise
que le passe) et sont lues dans database/predictions_<modele>.csv.
"""
import pandas as pd


class PredictionAgent:
    AGENT_ID = "AGENT_1_PREVISION"

    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def get_prediction(self, t: int) -> float:
        """Rendement prevu a 1 jour, calcule a la cloture de la bougie t."""
        return float(self.df.loc[t, "predicted_return_6"])