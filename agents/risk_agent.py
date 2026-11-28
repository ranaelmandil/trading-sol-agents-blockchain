"""Agent 3 - GESTION DU RISQUE : valide, limite ou bloque les decisions de l'agent strategie."""


class RiskAgent:
    AGENT_ID = "AGENT_3_RISQUE"

    def __init__(self, max_exposure=1.0, stop_loss=0.10, cooldown_bars=6, min_order=10.0):
        self.max_exposure = max_exposure    # part max du portefeuille investie (1.0 = 100 %)
        self.stop_loss = stop_loss          # None = desactive ; 0.10 = vente si -10 % vs prix d'achat
        self.cooldown_bars = cooldown_bars  # attente (en bougies) apres un stop-loss
        self.min_order = min_order          # ordre minimal en USDT
        self.last_stop_bar = -10**9

    def review(self, signal, portfolio, price, bar_index):
        """Retourne (action, fraction, raison)."""
        invested = portfolio.qty > 0

        # 1) stop-loss : prioritaire sur tout
        if invested and self.stop_loss is not None:
            avg_cost = portfolio.entry_value / portfolio.qty
            if price <= avg_cost * (1 - self.stop_loss):
                self.last_stop_bar = bar_index
                return "SELL", 1.0, "stop-loss"

        # 2) achat : verifier cooldown, exposition et tresorerie
        if signal == "BUY":
            if bar_index - self.last_stop_bar < self.cooldown_bars:
                return "HOLD", 0.0, "cooldown apres stop-loss"
            total = portfolio.value(price)
            allowed = self.max_exposure * total - portfolio.qty * price
            spend = min(portfolio.cash, allowed)
            if spend < self.min_order:
                return "HOLD", 0.0, "tresorerie ou exposition insuffisante"
            return "BUY", spend / portfolio.cash, "achat valide"

        # 3) vente demandee par la strategie
        if signal == "SELL" and invested:
            return "SELL", 1.0, "signal de vente"

        return "HOLD", 0.0, "aucune action"