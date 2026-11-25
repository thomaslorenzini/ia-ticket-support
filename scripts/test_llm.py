"""Vérifie que la clé fonctionne et mesure un appel.

Lancement, depuis la racine du dépôt :
    .venv/bin/python scripts/test_llm.py

Deux appels : un texte simple, puis une sortie structurée (schéma Pydantic)
sur un ticket inventé. Le schéma ci-dessous n'est qu'un exemple de test :
le vrai schéma du projet se conçoit après avoir lu les tickets (roadmap, étape 2).
"""

import sys
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  # package dans src/, utilisable sans « pip install -e . »
from ia_ticket_support.llm import MODELE, cout_dollars, creer_client  # noqa: E402


class FicheTest(BaseModel):
    type_probleme: Literal["billing", "bug", "access", "outage", "how_to", "other"]
    ton: Literal["neutral", "polite", "frustrated", "angry"]
    urgence_exprimee: Literal["low", "medium", "high"]


TICKET = """Subject: Charged twice!!
Body: Hi, I was billed two times for my premium subscription this month.
I need this fixed ASAP, it's the second time this happens."""


def main() -> None:
    client = creer_client()
    print(f"Modèle : {MODELE}\n")

    # 1. Appel texte simple
    debut = time.perf_counter()
    reponse = client.messages.create(
        model=MODELE,
        max_tokens=200,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": "Réponds en une phrase : qu'est-ce qu'un jeu de test ?"}],
    )
    duree = time.perf_counter() - debut
    texte = next((b.text for b in reponse.content if b.type == "text"), "")
    print("1. Appel texte")
    print(f"   réponse      : {texte}")
    print(f"   arrêt        : {reponse.stop_reason}")
    print(f"   tokens       : {reponse.usage.input_tokens} envoyés, {reponse.usage.output_tokens} produits")
    print(f"   durée / coût : {duree:.2f} s / {cout_dollars(reponse.usage):.6f} $\n")

    # 2. Sortie structurée (le principe du TP6, avec le SDK anthropic)
    debut = time.perf_counter()
    reponse = client.messages.parse(
        model=MODELE,
        max_tokens=1000,
        output_config={"effort": "low"},
        system="Tu analyses des tickets de support client. Remplis la fiche à partir du ticket.",
        messages=[{"role": "user", "content": f"<ticket>\n{TICKET}\n</ticket>"}],
        output_format=FicheTest,
    )
    duree = time.perf_counter() - debut
    print("2. Sortie structurée")
    if reponse.stop_reason == "refusal":
        print("   le modèle a refusé de répondre")
    else:
        print(f"   fiche        : {reponse.parsed_output.model_dump()}")
    print(f"   arrêt        : {reponse.stop_reason}")
    print(f"   tokens       : {reponse.usage.input_tokens} envoyés, {reponse.usage.output_tokens} produits")
    print(f"   durée / coût : {duree:.2f} s / {cout_dollars(reponse.usage):.6f} $")


if __name__ == "__main__":
    main()
