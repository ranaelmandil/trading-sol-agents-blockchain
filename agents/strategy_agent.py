"""Agent 2 - STRATEGIE : transforme la prevision en signal ACHAT / VENTE / CONSERVATION."""


class StrategyAgent:
    AGENT_ID = "AGENT_2_STRATEGIE"

    def __init__(self, threshold=0.004):
        self.threshold = threshold      # 0,004 = +0,40 % de rendement prevu a 1 jour

    def decide(self, prediction: float, in_position: bool) -> str:
        wants_position = prediction > self.threshold
        if wants_position and not in_position:
            return "BUY"
        if not wants_position and in_position:
            return "SELL"
        return "HOLD"