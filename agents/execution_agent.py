"""Agent 4 - EXECUTION ET TRACABILITE : execute l'ordre virtuel, met a jour le portefeuille,
et transmet l'evenement au registre blockchain (si fourni)."""


class ExecutionAgent:
    AGENT_ID = "AGENT_4_EXECUTION"

    def __init__(self, portfolio, ledger=None):
        self.portfolio = portfolio
        self.ledger = ledger        # objet avec une methode add_block(dict) (etape blockchain)

    def execute(self, action, fraction, price, timestamp, prediction, signal, reason):
        if action == "BUY":
            event = self.portfolio.buy(price, fraction)
        elif action == "SELL":
            event = self.portfolio.sell(price, fraction)
        else:
            return None
        if event is None:
            return None
        event.update({
            "datetime": str(timestamp),
            "agent_id": self.AGENT_ID,
            "prevision": prediction,
            "signal": signal,
            "raison": reason,
        })
        if self.ledger is not None:
            self.ledger.add_block(event)
        return event