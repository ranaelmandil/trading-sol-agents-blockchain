"""Metriques de performance (Phase A).
SOL/USDT en 4h : 6 bougies/jour x 365 jours = 2190 periodes par an.
"""
import numpy as np

PERIODS_PER_YEAR = 6 * 365


def max_drawdown(equity):
    """Perte maximale depuis un sommet (valeur negative, ex: -0.35 = -35%)."""
    equity = np.asarray(equity, dtype=float)
    peak = np.maximum.accumulate(equity)
    return float((equity / peak - 1).min())


def sharpe_ratio(equity, periods_per_year=PERIODS_PER_YEAR):
    """Sharpe annualise (taux sans risque = 0)."""
    equity = np.asarray(equity, dtype=float)
    returns = equity[1:] / equity[:-1] - 1
    std = returns.std(ddof=1)
    if std == 0 or np.isnan(std):
        return 0.0
    return float(returns.mean() / std * np.sqrt(periods_per_year))


def compute_metrics(equity, trades, initial_capital, total_fees,
                    periods_per_year=PERIODS_PER_YEAR):
    """equity : valeur du portefeuille a chaque bougie.
    trades : liste de dicts avec la cle 'pnl' (un par aller-retour achat->vente).
    """
    equity = np.asarray(equity, dtype=float)
    final_value = float(equity[-1])
    total_return = final_value / initial_capital - 1
    years = len(equity) / periods_per_year
    annualized = (final_value / initial_capital) ** (1 / years) - 1 if years > 0 and final_value > 0 else -1.0

    n_trades = len(trades)
    wins = sum(1 for t in trades if t["pnl"] > 0)
    win_rate = wins / n_trades if n_trades > 0 else 0.0

    return {
        "valeur_finale": round(final_value, 2),
        # frais deja deduits de la valeur finale (V_T - V_0 = profit net apres frais)
        "profit_net": round(final_value - initial_capital, 2),
        "frais_totaux": round(float(total_fees), 2),
        "rendement_total_%": round(total_return * 100, 2),
        "rendement_annualise_%": round(annualized * 100, 2),
        "max_drawdown_%": round(max_drawdown(equity) * 100, 2),
        "sharpe": round(sharpe_ratio(equity, periods_per_year), 2),
        "nb_trades": n_trades,
        "taux_reussite_%": round(win_rate * 100, 1),
    }