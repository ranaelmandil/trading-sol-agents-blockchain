r"""Phase D : registre blockchain local (chaine de blocs liee par des empreintes SHA-256).

Chaque bloc contient : index, horodatage reel, donnees de la decision, hash du bloc precedent
et son propre hash. Modifier un seul caractere d'un bloc passe change son hash et casse la chaine.

Utilisation :
    .\.venv\Scripts\python.exe blockchain.py                              -> demo de falsification
    .\.venv\Scripts\python.exe blockchain.py database\ledger_test.json    -> verifier un registre
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def _default(o):
    """Convertit les types numpy en types Python pour le JSON."""
    return o.item() if hasattr(o, "item") else str(o)


def compute_hash(index, timestamp, data, previous_hash):
    payload = json.dumps(
        {"index": index, "timestamp": timestamp, "data": data, "previous_hash": previous_hash},
        sort_keys=True, default=_default, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Blockchain:
    def __init__(self):
        self.chain = []
        self._add({"type": "GENESIS", "message": "Debut du registre - simulation d investissement SOL/USDT"}, "0" * 64)

    def _add(self, data, previous_hash):
        index = len(self.chain)
        timestamp = datetime.now(timezone.utc).isoformat()
        data = json.loads(json.dumps(data, default=_default))   # copie propre (types Python)
        block = {
            "index": index,
            "timestamp": timestamp,
            "data": data,
            "previous_hash": previous_hash,
            "hash": compute_hash(index, timestamp, data, previous_hash),
        }
        self.chain.append(block)
        return block

    def add_block(self, data):
        """Ajoute une decision / transaction au registre."""
        return self._add(data, self.chain[-1]["hash"])

    def verify(self):
        """Retourne (True, message) si la chaine est intacte, sinon (False, bloc fautif)."""
        for i, b in enumerate(self.chain):
            expected = compute_hash(b["index"], b["timestamp"], b["data"], b["previous_hash"])
            if b["hash"] != expected:
                return False, f"Bloc {i} MODIFIE : son empreinte ne correspond plus a son contenu"
            if i > 0 and b["previous_hash"] != self.chain[i - 1]["hash"]:
                return False, f"Bloc {i} : le lien avec le bloc precedent est casse"
        return True, f"Registre INTEGRE ({len(self.chain)} blocs, empreinte finale {self.chain[-1]['hash'][:16]}...)"

    def export_json(self, path):
        Path(path).write_text(json.dumps(self.chain, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_json(cls, path):
        bc = cls.__new__(cls)
        bc.chain = json.loads(Path(path).read_text(encoding="utf-8"))
        return bc


def demo():
    bc = Blockchain()
    for i in range(3):
        bc.add_block({"datetime": f"2026-01-0{i+1} 08:00:00", "agent_id": "AGENT_4_EXECUTION",
                      "action": "ACHAT", "quantite": 10.5 + i, "prix": 100.0 + i,
                      "valeur_avant": 10000.0, "valeur_apres": 9990.0})
    print("1) Registre d'origine   :", bc.verify()[1])
    bc.chain[2]["data"]["quantite"] = 9999.0          # falsification volontaire
    print("2) Apres falsification  :", bc.verify()[1])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ok, msg = Blockchain.load_json(sys.argv[1]).verify()
        print(("OK  : " if ok else "ALERTE : ") + msg)
    else:
        demo()