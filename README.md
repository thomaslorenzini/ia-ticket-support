# Tri automatique de tickets de support

Projet du module d'IA (BUT 3) — sujet 5 : **classification × sorties structurées**.
Un LLM transforme un ticket rédigé librement en fiche structurée ; un classifieur entraîné sur ces fiches prédit le service destinataire. L'application compare cette approche à un LLM qui classe seul.

> 🚧 En construction. Feuille de route : [roadmap.md](roadmap.md) · Consignes : [projet-cours-utile/Projet.md](projet-cours-utile/Projet.md)

## Installation

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env    # puis renseigner ANTHROPIC_API_KEY dans .env
```

Vérifier la clé :

```bash
python scripts/test_llm.py
```

## Lancer l'application

*À compléter.*

## Données

*À compléter :* [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (Hugging Face), licence **CC BY-NC 4.0** (usage non commercial). Version et échantillon utilisés à préciser.

## Rôle de chaque notion

*À compléter.*

## Résultats des expériences

*À compléter.* LLM utilisé : `claude-haiku-5-5` (Anthropic), date des extractions à préciser.

## Limites

*À compléter.*
