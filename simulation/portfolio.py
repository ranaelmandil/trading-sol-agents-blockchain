r"""Phase B - etape 2 : portefeuille virtuel (capital fictif, long uniquement).

Test rapide : .\.venv\Scripts\python.exe -m simulation.portfolio
"""


class Portfolio:
    def __init__(self, initial_capital=10_000.0, fee_rate=0.001):
        self.initial_capital = float(initial_capital)
        self.fee_rate = fee_rate          # 0,1 % par achat ou vente
        self.cash = float(initial_capital)
        self.qty = 0.0                    # quantite de SOL detenue
        self.total_fees = 0.0
        self.entry_value = 0.0            # argent investi dans la position ouverte
        self.closed_trades = []           # un dict {"pnl": ...} par aller-retour

    def value(self, price):
        """Valeur totale du portefeuille au prix donne."""
        return self.cash + self.qty * price

    def buy(self, price, fraction=1.0):
        """Achete avec `fraction` du cash disponible. Retourne l'evenement, ou None."""
        spend = self.cash * min(max(fraction, 0.0), 1.0)
        if spend <= 0:
            return None
        before = self.value(price)
        fee = spend * self.fee_rate
        bought = (spend - fee) / price
        self.cash -= spend
        self.qty += bought
        self.total_fees += fee
        self.entry_value += spend
        return self._event("ACHAT", bought, price, fee, before)

    def sell(self, price, fraction=1.0):
        """Vend `fraction` de la position. Retourne l'evenement, ou None."""
        sold = self.qty * min(max(fraction, 0.0), 1.0)
        if sold <= 0:
            return None
        before = self.value(price)
        gross = sold * price
        fee = gross * self.fee_rate
        proceeds = gross - fee
        share = sold / self.qty                      # part de la position vendue
        invested_part = self.entry_value * share
        self.cash += proceeds
        self.qty -= sold
        self.entry_value -= invested_part
        self.total_fees += fee
        self.closed_trades.append({"pnl": proceeds - invested_part})
        return self._event("VENTE", sold, price, fee, before)

    def _event(self, action, quantity, price, fee, value_before):
        return {
            "action": action,
            "quantite": quantity,
            "prix": price,
            "frais": fee,
            "valeur_avant": value_before,
            "valeur_apres": self.value(price),
        }


if __name__ == "__main__":
    p = Portfolio(10_000)
    print("Depart            :", p.value(100.0))
    print(p.buy(100.0))
    print("Prix monte a 110  :", round(p.value(110.0), 2))
    print(p.sell(110.0))
    print("Cash final        :", round(p.cash, 2), "| frais totaux :", round(p.total_fees, 2))
    print("Trades termines   :", p.closed_trades)