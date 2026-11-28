r"""Tableau de bord Streamlit : prevision, operations, portefeuille, indicateurs, blockchain.

Lancer (depuis la racine du projet) :
    .\.venv\Scripts\python.exe -m streamlit run siteweb\dashboard.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from blockchain import Blockchain
from simulation.backtest import THRESHOLD, run_backtest
from simulation.baselines import INITIAL_CAPITAL, simulate_long_only
from simulation.metrics import compute_metrics

STOP_LOSS = 0.10
DB = ROOT / "database"

st.set_page_config(page_title="Investissement simule SOL/USDT", layout="wide")
st.title("Investissement simule : agents autonomes + blockchain")
st.caption("Simulation academique, capital fictif. Actif : SOL/USDT, bougies de 4 h. "
           "Modele GRU, seuil 0,40 %, stop-loss 10 %, frais 0,1 %.")

# --- choix de la periode : le test n'apparait qu'apres main.py --final -------------------
splits = ["validation"] + (["test"] if (DB / "ledger_test.json").exists() else [])
split = st.sidebar.selectbox("Periode analysee", splits)
if "test" not in splits:
    st.sidebar.info("La periode TEST apparait apres l'evaluation finale (main.py --final).")

# --- calculs ----------------------------------------------------------------------------
metrics, equity, events, data = run_backtest(split, threshold=THRESHOLD, stop_loss=STOP_LOSS)
dates = pd.to_datetime(data["datetime"], utc=True)
n = len(data)

curves = {"Agents (GRU)": equity}
rows = {"Agents (GRU)": metrics}
refs = {
    "Buy and Hold": [1] * n,
    "Croisement SMA 10/30": (data["sma_10"] > data["sma_30"]).astype(int).tolist(),
    "Cash": [0] * n,
}
for name, sig in refs.items():
    eq, tr, fees = simulate_long_only(data, sig)
    curves[name] = eq
    rows[name] = compute_metrics(eq, tr, INITIAL_CAPITAL, fees)


def drawdown(eq):
    s = pd.Series(eq)
    return (s / s.cummax() - 1) * 100


# --- indicateurs cles -------------------------------------------------------------------
st.subheader(f"Indicateurs - {split} ({dates.iloc[0].date()} -> {dates.iloc[-1].date()})")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Profit net (USDT)", f"{metrics['profit_net']:,.0f}")
c2.metric("Rendement total", f"{metrics['rendement_total_%']:.1f} %")
c3.metric("Max drawdown", f"{metrics['max_drawdown_%']:.1f} %")
c4.metric("Sharpe", f"{metrics['sharpe']:.2f}")
c5.metric("Trades / reussite", f"{metrics['nb_trades']} / {metrics['taux_reussite_%']:.0f} %")

tab1, tab2, tab3, tab4 = st.tabs(["Portefeuille", "Prix et operations", "Previsions", "Blockchain"])

with tab1:
    fig = go.Figure()
    for name, eq in curves.items():
        fig.add_trace(go.Scatter(x=dates, y=eq, name=name, mode="lines"))
    fig.update_layout(title="Valeur du portefeuille (USDT)", yaxis_title="USDT", hovermode="x unified")
    st.plotly_chart(fig)

    fig = go.Figure()
    for name in ("Agents (GRU)", "Buy and Hold"):
        fig.add_trace(go.Scatter(x=dates, y=drawdown(curves[name]), name=name, mode="lines"))
    fig.update_layout(title="Drawdown (% sous le dernier sommet)", yaxis_title="%", hovermode="x unified")
    st.plotly_chart(fig)

    st.dataframe(pd.DataFrame(rows).T)

with tab2:
    ev = pd.DataFrame(events)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=data["close"], name="Prix SOL (cloture)", mode="lines"))
    if not ev.empty:
        ev["t"] = pd.to_datetime(ev["datetime"], utc=True)
        for action, symbol, color in (("ACHAT", "triangle-up", "green"), ("VENTE", "triangle-down", "red")):
            sub = ev[ev["action"] == action]
            fig.add_trace(go.Scatter(x=sub["t"], y=sub["prix"], name=action, mode="markers",
                                     marker=dict(symbol=symbol, size=9, color=color)))
    fig.update_layout(title="Prix de SOL et operations des agents", yaxis_title="USDT")
    st.plotly_chart(fig)
    if not ev.empty:
        st.dataframe(ev[["datetime", "agent_id", "prevision", "signal", "action", "quantite",
                         "prix", "frais", "valeur_avant", "valeur_apres", "raison"]])

with tab3:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=data["target_6"] * 100, name="Rendement reel a 1 jour (%)",
                             mode="lines", opacity=0.35))
    fig.add_trace(go.Scatter(x=dates, y=data["predicted_return_6"] * 100, name="Prevision du GRU (%)",
                             mode="lines"))
    fig.add_hline(y=THRESHOLD * 100, line_dash="dash", annotation_text="seuil d'achat")
    fig.update_layout(title="Prevision du GRU et rendement reel a 1 jour", yaxis_title="%")
    st.plotly_chart(fig)

with tab4:
    st.write("Chaque ordre execute est enregistre dans un registre de blocs lies par des empreintes "
             "SHA-256. Modifier un bloc invalide toute la suite de la chaine.")
    ledger_path = DB / f"ledger_{split}.json"
    if not ledger_path.exists():
        st.warning("Registre introuvable : lance d'abord main.py.")
    else:
        chain = Blockchain.load_json(ledger_path)
        ok, msg = chain.verify()
        (st.success if ok else st.error)(msg)

        if st.checkbox("Simuler une falsification (sur une copie en memoire)"):
            tampered = Blockchain.load_json(ledger_path)
            tampered.chain[min(5, len(tampered.chain) - 1)]["data"]["quantite"] = 999999.0
            ok2, msg2 = tampered.verify()
            (st.success if ok2 else st.error)("Apres modification d'un bloc : " + msg2)

        table = pd.DataFrame([{
            "bloc": b["index"], "horodatage": b["timestamp"],
            "decision (datetime)": b["data"].get("datetime"),
            "agent": b["data"].get("agent_id"),
            "signal": b["data"].get("signal"), "action": b["data"].get("action"),
            "quantite": b["data"].get("quantite"), "valeur avant": b["data"].get("valeur_avant"),
            "valeur apres": b["data"].get("valeur_apres"),
            "hash": b["hash"][:16] + "...", "hash precedent": b["previous_hash"][:16] + "...",
        } for b in chain.chain])
        st.dataframe(table)