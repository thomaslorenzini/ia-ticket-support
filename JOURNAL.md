# Journal du projet

Ce fichier garde la trace de **ce qui a été fait, pourquoi, et ce que ça a donné**. Il sert à préparer le README, l'exposé et les réponses au jury (« pourquoi ce choix ? »).

Convention : **Fait** = mesuré ou vérifié · **Hypothèse** = à vérifier · **Choix** = décision prise, avec sa justification.

---

## 2026-11-19 — Mise en place

### Choix du LLM : Claude Haiku 5.5 (`claude-haiku-5-5`) par l'API Anthropic

- **Pourquoi :**
  - l'offre gratuite de Mistral n'autorisait pas de clé d'API sur notre compte (plan « Free ») ;
  - Gemini en gratuit est limité à environ 20 requêtes par jour (`Fournisseurs_LLM.md`) ;
  - Haiku est peu cher, rapide, et gère les sorties structurées.
- **Écarts avec le cours (TP6) :**
  - SDK `anthropic` au lieu de `openai` ;
  - `client.messages.parse(..., output_format=Schema)` au lieu de `client.chat.completions.parse(..., response_format=Schema)` ;
  - **pas de `temperature`** : Haiku 5.5 la refuse (erreur 400). La stabilité vient de la sortie structurée (`Literal`), d'un `effort` à `low` et du cache des fiches.
- **Réflexion (`effort`) :** réglée à `low`. Pour une extraction simple, raisonner davantage coûte des tokens pour un gain incertain (TP6 §5.1). Comparer `low` et `medium` est une piste d'expérience.
- **Plan B pour la soutenance :** Ollama en local avec `ministral-3:3b` (16 Go de RAM suffisent), ou des exemples dont la réponse est déjà en cache.
- **Pas de fine-tuning :** ce n'est pas la notion évaluée, et un LLM fine-tuné ferait le travail du classifieur, ce qui fausserait la comparaison.

### Environnement et premier appel

- Python 3.12 dans `.venv/` ; dépendances dans `requirements.txt`.
- Clé dans `.env`, exclu par `.gitignore` ; modèle publiable dans `.env.example`.
- **Fait :** appel de test (`scripts/test_llm.py`) : sortie structurée correcte en 2 s.
- **Fait (limites de débit du compte) :** 4 000 requêtes, 2 M de tokens envoyés et 400 000 tokens produits **par minute**. Le débit n'est pas une contrainte pour ce projet.

---

## 2026-11-19 — Exploration des données

### Le jeu de données

Source : [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets), licence CC BY-NC 4.0. Fichiers bruts dans `data/raw/`, exclus de git.

- **Fait :** le dépôt contient 3 fichiers :

  | Fichier | Tickets | Services | Priorités | Langues |
  |---|---|---|---|---|
  | `aa_dataset-tickets-multi-lang-5-2-50-version.csv` (version 5) | 28 587 | 10 | 3 | en, de |
  | `dataset-tickets-multi-lang-4-20k.csv` (version 4) | 20 000 | 10 | 3 | en, de |
  | `dataset-tickets-german_normalized_50_5_2.csv` | 13 178 | 42 | 5 | de |

  Les « 52 services » affichés par Hugging Face sont la somme de 10 et de 42 : c'était un mélange de fichiers.
- **Choix :** fichier version 5, **tickets en anglais uniquement** (16 338 tickets), cible = **service** (`queue`).
- **Fait :**
  - services déséquilibrés : Technical Support 29 %, General Inquiry 1,4 % ;
  - tickets d'environ 400 caractères en moyenne ;
  - 16 % sans sujet ;
  - aucun doublon exact.
- **Fait (lecture de tickets) :** les tickets sont **synthétiques**. Ce sont des entreprises qui écrivent au sujet de leurs systèmes (analyse de données, sécurité, intégrations SaaS), pas des particuliers.
- **Fait :** **les étiquettes sont bruitées.** Exemples lus :
  - une faille de sécurité d'hôpital envoyée aux Ressources humaines ;
  - une intégration Magento envoyée aux Retours et échanges ;
  - une stratégie marketing envoyée au Service client.

### Découverte majeure : les paraphrases

- **Fait :** pour chaque ticket anglais, on a calculé la similarité cosinus TF-IDF avec son plus proche voisin :
  - médiane : 0,79 ;
  - **46 % des tickets ont un voisin à plus de 0,8, et ce voisin a le même service dans 100 % des cas.**

  Le générateur a produit plusieurs reformulations d'un même ticket.
- **Pourquoi c'est grave :** si une paraphrase est en entraînement et l'autre en test, le modèle *reconnaît* le ticket au lieu de *généraliser*. C'est une **fuite de données** (TP2 §3.1).
- **Fait (mesure de la fuite)**, avec TF-IDF + régression logistique sur le service :

  | Découpage | Exactitude | F1 macro |
  |---|---|---|
  | baseline (classe majoritaire) | 0,29 | 0,04 |
  | aléatoire (naïf) | 0,53 | 0,54 |
  | par groupe de paraphrases, seuil 0,5 | 0,38 | 0,35 |
  | par groupe de paraphrases, seuil 0,6 | 0,33 | 0,28 |
  | par groupe de paraphrases, seuil 0,7 | 0,35 | 0,32 |

  → Le score honnête du texte brut est d'environ **0,30 de F1 macro**, pas 0,54.
- **Fait (autres cibles, découpage naïf, donc gonflé) :** F1 macro de 0,63 pour la priorité et 0,87 pour le type.

### Construction de l'échantillon (`scripts/preparer_echantillon.py`)

- **Choix :** les paraphrases sont regroupées par composantes connexes du graphe « similarité > 0,7 », ce qui donne 9 570 familles.
  - **Pourquoi 0,7 :** à 0,5, les paraphrases s'enchaînent en un groupe géant de 3 940 tickets ; à 0,7, le plus gros groupe fait 57 tickets et les paraphrases restent bien captées (99 % de même service).
- **Choix :** **un seul ticket par famille**, puis un échantillon de **2 000 tickets** stratifié sur le service, découpé **60 / 20 / 20** (1 200 en entraînement, 400 en validation, 400 en test), avec `random_state=42`.
  - **Pourquoi 2 000 :** un compromis entre coût et temps des appels LLM d'un côté, et nombre d'exemples par service de l'autre (consignes, annexe).
- **Règle :** les prompts se mettent au point sur `valid`. Le jeu `test` ne sert qu'une fois, à la fin, pour toutes les approches.
- **Limite :** General Inquiry n'a que 6 tickets en test et Human Resources 8. Leurs scores seront très imprécis.
- Résultat : `data/echantillon.csv`.

---

## 2026-11-19 — Schéma v0 et diagnostic sur 200 tickets de validation

### Schéma v0 et prompt (`src/llm.py`)

- 7 champs : `produit`, `type_probleme`, `nature`, `urgence_exprimee`, `ton`, `portee_impact`, `mentionne_argent`.
  - Le sujet impose produit, type de problème, ton et urgence ; les autres champs ont été ajoutés.
- **Choix :**
  - tous les champs sont des `Literal` ou des `bool`, pour obtenir des catégories propres pour le `OneHotEncoder` ;
  - chaque champ a une valeur de secours (`other`, `unknown`, `none_or_unclear`) pour ne pas forcer le modèle à inventer (TP6 §6.2) ;
  - **aucun champ ne nomme un service** : sinon le classifieur recopierait le LLM et la comparaison avec le LLM seul n'aurait plus de sens ;
  - les valeurs de `nature` reprennent les 4 valeurs de la colonne `type`, ce qui permet d'évaluer ce champ sans annotation.
- **Prompt :** un rôle, des consignes précises, le ticket entre balises `<ticket>`, une protection contre l'injection, et zero-shot, sans exemples (TP6 §5). Le few-shot est réservé à une expérience.
- **Extraction (`scripts/extraire_fiches.py`) :**
  - 5 appels en parallèle ;
  - sauvegarde après chaque ticket ;
  - reprise automatique si l'extraction est interrompue ;
  - fiches enregistrées dans `data/fiches_<version>_<split>.csv`.

### Résultats (200 premiers tickets de `valid`)

- **Fait :** 200 tickets en 42 s, 0 erreur, **0,037 $**. Environ 1 460 tokens envoyés et 77 produits par ticket.
  - Le prompt pèse plus lourd que prévu, à cause du schéma et de ses descriptions.
  - Le coût réel est d'environ **0,000185 $ par ticket**, soit environ 0,65 $ pour 3 500 appels.
- **Fait :** utilité des champs, mesurée par l'information mutuelle avec le service :

  | Champ | Info. mutuelle | Constat |
  |---|---|---|
  | `type_probleme` | 0,36 | le plus utile ; `billing_or_payment` va 5 fois sur 5 vers Billing |
  | `produit` | 0,19 | utile ; `data_system` = 36 % |
  | `nature` | 0,11 | 68 % d'accord avec la colonne `type` ; confond incident et problem, change et request |
  | `mentionne_argent` | 0,10 | rare (8 % de vrai) |
  | `portee_impact` | 0,10 | 61 % de `unknown` |
  | `urgence_exprimee` | 0,08 | presque aucun lien avec la `priority` réelle |
  | `ton` | 0,02 | **inutile** : 57 % poli, 42 % neutre, 0 frustré ou en colère (textes synthétiques lisses) |

- **Fait :** classifieurs entraînés sur ces seules 200 fiches, en validation croisée sur 5 plis :

  | Approche | Exactitude | F1 macro |
  |---|---|---|
  | baseline | 0,26 | 0,04 |
  | fiche v0 + LR | 0,18 | 0,16 |
  | TF-IDF + LR | 0,21 | 0,16 |

  → **Non concluant** : 160 tickets d'entraînement pour 10 services, c'est trop peu. Fait notable quand même : avec si peu de données, la fiche fait jeu égal avec le texte brut. C'est une piste pour l'expérience « combien d'exemples étiquetés faut-il ? ».

### Pistes pour la v1 (non appliquées)

- **`ton` :** à garder, puisque le sujet l'impose, mais son inutilité est un résultat à présenter.
- **`nature` :** préciser les définitions :
  - *problem* = la cause de fond d'incidents répétés ;
  - *change* = la modification d'un système existant ;
  - *request* = une demande d'information ou de service.
- **`portee_impact` :** à supprimer, ou à simplifier en `bool`.
- **`type_probleme` :** `how_to_or_information` (22 %) et `security_or_data_breach` (18 %) sont dispersés sur tous les services. Un découpage plus fin est à étudier.
- **Prochaine étape :** extraire les 1 200 tickets d'entraînement, entraîner sur ces fiches et évaluer sur `valid`, pour décider des champs à partir d'une mesure fiable.

---

## 2026-11-19 — Schéma v1 figé et toutes les extractions Haiku

Objectif : faire **en une fois tout ce qui demande la clé d'API**, pour que la suite du projet puisse se faire sans clé, à partir des fichiers.

### Schéma v1 (`src/llm.py`, `FicheTicket`)

Changements par rapport à la v0, d'après le diagnostic sur 200 tickets :

- **`portee_impact` → `impact_large: bool`** (« plusieurs personnes, une équipe ou toute l'organisation touchées ? »).
  - **Pourquoi :** en v0, il valait `unknown` dans 61 % des cas.
  - **Fait :** en v1, il vaut vrai dans 40 % des cas sur les 50 premiers tickets : le champ est maintenant informatif.
- **`type_probleme`** :
  - `how_to_or_information` (22 % des tickets en v0, dispersé sur tous les services) est séparé en **`product_question`** (caractéristiques, compatibilité, conditions d'un produit) et **`technical_guidance`** (aide ou tutoriel pour utiliser ou configurer) ;
  - ajout de **`data_or_reporting_issue`**, car beaucoup de tickets parlent d'analyse de données ;
  - les nouvelles valeurs sont définies dans la `description` du champ.
- **`nature` : essai raté, retour à la formulation v0.**
  - Une définition plus détaillée de *problem* (« persiste malgré des tentatives de résolution ») a fait chuter l'accord avec la colonne `type` de **78 % à 62 %**, mesuré sur les mêmes 50 tickets. Presque tous les tickets synthétiques disent avoir « déjà essayé » quelque chose, donc tout partait en *problem*.
  - Avec la formulation v0 : 82 % sur ces 50 tickets.
  - **Leçon :** une consigne « plus précise » n'est pas forcément meilleure. Elle se mesure.
- **`ton`** : gardé, puisque le sujet l'impose, même s'il est presque inutile (voir v0).
- La v0 est conservée sous le nom `FicheTicketV0`, pour pouvoir reproduire le diagnostic.

### Les trois tâches LLM (`TACHES` dans `src/llm.py`)

| Tâche | Rôle | Prompt |
|---|---|---|
| `fiche` | **approche A** : Haiku remplit la fiche, le classifieur décidera | zero-shot (rôle, règles, balises `<ticket>`, protection contre l'injection) |
| `fiche_fewshot` | **expérience générative** : même fiche, avec 3 exemples résolus | les 3 exemples viennent du jeu **d'entraînement** (id_source 432, 758, 495), fiches remplies à la main |
| `service` | **approche B** : Haiku choisit seul le service | uniquement le **nom** des 10 services, sans description inventée par nous, pour ne pas fausser la comparaison |

Réglages communs : `claude-haiku-5-5`, `effort="low"`, pas de `temperature` (refusée par le modèle), 25 appels en parallèle.

### Extractions réalisées (`scripts/extraire_fiches.py`)

| Fichier | Contenu | Tickets | Erreurs | Coût |
|---|---|---|---|---|
| `data/fiches_v1_train.csv` | fiches zero-shot | 1 200 | 0 | 0,235 $ |
| `data/fiches_v1_valid.csv` | fiches zero-shot | 400 | 0 | 0,079 $ |
| `data/fiches_v1_test.csv` | fiches zero-shot | 400 | 0 | 0,078 $ |
| `data/fiches_v1_fewshot_valid.csv` | fiches few-shot | 400 | 0 | 0,104 $ |
| `data/fiches_v1_valid_stabilite.csv` | 2e extraction des 50 premiers tickets de valid | 50 | 0 | 0,010 $ |
| `data/service_llm_valid.csv` | approche B | 400 | 0 | 0,030 $ |
| `data/service_llm_test.csv` | approche B | 400 | 0 | 0,030 $ |

- **Fait :** l'ensemble a pris **environ 3 minutes** et coûté **0,57 $** (environ 0,64 $ en comptant les essais v0 et v1).
- **Fait :** 1 735 tokens envoyés en moyenne par fiche (le schéma v1 est plus long que la v0), et environ 2 900 en few-shot.

### Premiers résultats, sans entraînement, sur VALID uniquement

Le jeu **test n'a pas été regardé** : il ne sert qu'une fois, à la fin, pour toutes les approches.

- **Stabilité sans température** : sur 50 tickets extraits deux fois, **82 % des fiches sont strictement identiques**. Par champ, l'accord va de 94 % (`urgence_exprimee`) à 100 % (`mentionne_argent`).
  - → C'est la réponse chiffrée à « pourquoi pas température 0 ? ».
- **`nature` contre la colonne `type`** sur les 400 tickets de validation : **69 % en zero-shot, 68 % en few-shot**.
  - → Les 3 exemples n'aident pas ce champ.
  - ⚠️ Le 82 % mesuré sur les 50 premiers tickets était trop optimiste. Avec 50 tickets, un écart de quelques points n'est pas significatif (TP6 §7.1).
- **Approche B (LLM seul)** sur VALID : **exactitude de 0,29, F1 macro de 0,20**.
  - Pour comparaison : baseline 0,04 et TF-IDF environ 0,30 (découpage par groupes, mesuré plus haut).
  - Haiku envoie **la moitié des tickets (202 sur 400) vers Technical Support**, et presque jamais vers Returns and Exchanges (2) ou Human Resources (1).
  - Sans connaître les conventions de ce support, il range par défaut dans le service le plus « technique ».

### Ce qui n'a PAS été fait (volontairement)

- **Aucun classifieur entraîné** sur les fiches, et aucune évaluation sur le jeu test : c'est la suite, sans clé.

---

## 2026-11-25 — Passage à Streamlit et structure du code

- **Choix : Streamlit plutôt que Flask.**
  - **Pourquoi :** l'esthétique n'est pas notée et la partie web « n'est pas ce qui est évalué » (consignes). Streamlit affiche directement fiches, probabilités et graphiques en Python, sans API ni JavaScript.
- **Choix : un seul package, `src/ia_ticket_support/`** (`llm.py`, `features.py`), importé par les scripts et par l'application. Les prompts et la préparation des données évalués sont ainsi exactement ceux qui sont déployés.
- `pyproject.toml` est la source unique des dépendances (Python ≥ 3.12, `anthropic`, `pydantic`) ; `requirements.txt` y renvoie.
- L'application a un **mode démo sans clé** (tickets de validation déjà extraits) : il sert aussi de plan B le jour de la soutenance.

---

## 2026-11-25 — Premiers classifieurs (approches A et C), mesurés sur VALID

Script : `scripts/entrainer_classifieur.py`. Entraînement sur les 1 200 tickets de train, mesure sur les 400 de valid. **Test n'est toujours pas utilisé.**

### Modèles

- **A, fiche + régression logistique :** chaque champ de la fiche passe par un `OneHotEncoder` (catégories ; une valeur inconnue donne une ligne de zéros).
- **A, fiche + arbre de profondeur 4 :** pas pour le score, **pour l'exposé** : au plus 16 feuilles, lisible à voix haute (`resultats/arbre_A.txt`).
- **C, TF-IDF + régression logistique :** sujet + corps, unigrammes et bigrammes, `sublinear_tf`, mots vides anglais retirés, `min_df=2`.
- **B :** réponses du LLM déjà en cache (`data/service_llm_valid.csv`).
- Seul réglage : `class_weight` (`None` ou `balanced`), choisi sur valid d'après la F1 macro. **Règle d'égalité :** un écart de F1 macro inférieur à 0,02 est du bruit sur 400 tickets ; on départage alors par l'exactitude.

### Résultats sur VALID (`resultats/valid_etape1.csv`)

| Approche | Modèle | Réglage | Exactitude | F1 macro | F1 pondérée |
|---|---|---|---|---|---|
| 0 | baseline (classe majoritaire) | | 0,292 | 0,045 | 0,132 |
| **A** | **fiche + LR** | **`class_weight=None`** | **0,372** | **0,195** | **0,308** |
| A | fiche + LR | `balanced` | 0,205 | 0,201 | 0,222 |
| A | fiche + arbre (prof. 4) | `balanced` | 0,282 | 0,166 | 0,219 |
| C | TF-IDF + LR | `None` | 0,355 | 0,170 | 0,288 |
| **C** | **TF-IDF + LR** | **`balanced`** | **0,342** | **0,262** | **0,342** |
| B | LLM seul (Haiku) | | 0,292 | 0,199 | 0,255 |

En gras : les modèles enregistrés (`models/classifieur.joblib` pour A, `models/tfidf.joblib` pour C, et `models/arbre.joblib`).

### Ce qu'on en tire (provisoire : valid, 400 tickets)

- **Fait :** A (0,195) et B (0,199) sont **à égalité** en F1 macro ; C fait mieux (0,262). L'écart de C, environ 6 points, est à confirmer sur test, avec des intervalles de confiance.
- **Fait :** `class_weight=balanced` **ne sert à rien pour A** (+0,006 de F1 macro) mais fait **chuter l'exactitude de 0,37 à 0,21**. Pour C, il apporte +0,09 de F1 macro pour −0,01 d'exactitude.
  - **Hypothèse :** une fiche n'a qu'un petit nombre de combinaisons possibles. Beaucoup de tickets de services différents ont **la même fiche** ; repondérer les classes rares fait alors basculer des fiches entières vers ces classes, sans les reconnaître mieux. Le texte, plus riche, permet au contraire de vraiment repérer des tickets rares.
- **Fait :** A sans repondération envoie **256 tickets sur 400 vers Technical Support** et ne prédit jamais General Inquiry, Human Resources ni Returns and Exchanges. B avait le même travers (202 sur 400).
- **Fait :** ce que A sait faire, c'est **Billing and Payments** (précision 0,77) : `mentionne_argent` et `type_probleme=billing_or_payment` sont des signaux nets. C'est aussi la première coupure de l'arbre.
- **Hypothèse à tester :** la fiche à 7 champs **perd de l'information** par rapport au texte. La courbe d'apprentissage (F1 en fonction du nombre de tickets d'entraînement) dira si la fiche garde un avantage quand les exemples sont rares.

---

## 2026-11-25 — Notebook d'exploration : les chiffres du 19 novembre rendus reproductibles

Constat : plusieurs chiffres clés du journal (fuite par paraphrases, information mutuelle, stabilité, accord de `nature`) venaient d'essais **non conservés**. Aucun fichier du dépôt ne permettait de les recalculer.
`notebooks/01_exploration.ipynb` les recalcule sans appel au LLM (environ 45 s), et sert de support visuel pour l'exposé.

### Ce qui se retrouve à l'identique (fait)

- Paraphrases : similarité médiane avec le plus proche voisin **0,79** ; **46 %** des tickets ont un voisin à plus de 0,8.
- Seuils de regroupement : 9 570 groupes à 0,7 (plus gros groupe : 57) ; groupe géant de 3 940 tickets à 0,5.
- Information mutuelle de la v0 (200 tickets) : mêmes valeurs (`type_probleme` 0,36, `produit` 0,19, `ton` 0,02).
- Stabilité : **82 %** de fiches identiques ; accord `nature` / `type` : **69 %** en zero-shot, **68 %** en few-shot.

### Ce qui diffère, et pourquoi

- **« Même service dans 100 % des cas » → en réalité 99,5 %.** Correction mineure, conclusion inchangée.
- **Le tableau de la fuite ne se reproduit pas au centième**, car le modèle TF-IDF du 19 novembre n'a pas été conservé. Avec le modèle de l'approche C (bigrammes, `class_weight=balanced`) :

  | Découpage | Exactitude | F1 macro |
  |---|---|---|
  | baseline | 0,29 | 0,05 |
  | aléatoire (naïf) | 0,56 | 0,58 |
  | par groupe, seuil 0,5 | 0,39 | 0,36 |
  | par groupe, seuil 0,6 | 0,34 | 0,30 |
  | par groupe, seuil 0,7 | 0,37 | 0,34 |

  → **Le constat tient** : environ 0,58 en aléatoire contre 0,30 à 0,36 par groupe. Les chiffres à citer désormais sont ceux du notebook.
- **Nouveau (fait) :** en relâchant la régularisation (`C=10`), la F1 macro passe de 0,58 à **0,71** en découpage aléatoire, mais seulement de 0,34 à 0,35 par groupe. Avec une fuite, on aurait aussi **choisi le mauvais modèle** : celui qui mémorise le mieux. C'est un bon exemple pour l'exposé.

### Fiches v1, sur les 1 200 tickets d'entraînement (fait)

- Information mutuelle : `type_probleme` 0,28, `mentionne_argent` 0,12, `produit` 0,12, `nature` 0,05, `urgence_exprimee` 0,03, **`impact_large` 0,02**, **`ton` 0,01**.
  - `impact_large`, créé en v1 pour remplacer `portee_impact`, est **informatif** (40 % de vrai) **mais presque sans lien avec le service**.
  - Les valeurs v0 (sur 200 tickets) et v1 (sur 1 200) ne se comparent pas directement : l'information mutuelle estimée sur peu de données est biaisée vers le haut.
- `ton` : 2 % de « frustrated » en v1 (0 en v0), toujours aucun « angry ».

---

## 2026-11-25 — Préparation de l'annotation à la main

Script : `scripts/preparer_annotation.py` · mode d'emploi : `data/annotations/README.md`.

- **Rappel des consignes (fait) :** une expérience mesurée sur la partie générative est obligatoire ; l'annotation à la main n'en est qu'**un exemple** (« par exemple sur un jeu de cas annotés à la main »). On a déjà une expérience sans annotation : `nature` contre la colonne `type`, zero-shot 69 % contre few-shot 68 % sur 400 tickets. Elle n'évalue qu'un champ sur 7, et contre une étiquette synthétique : l'annotation la complète.
- **Choix : 30 tickets obligatoires, 30 facultatifs.**
  - **Pourquoi :** avec 30 tickets, une justesse d'environ 70 % a une marge d'environ ±16 points ; avec 60, d'environ ±12. Doubler le travail ne gagne que 4 points de précision. 30 suffisent pour des ordres de grandeur par champ, l'accord entre annotateurs et la lecture des erreurs ; la comparaison zero-shot / few-shot repose, elle, sur les 400 tickets du champ `nature`.
  - Les 60 tickets sont tirés une fois pour toutes (valid, graine 42) : le lot 2 s'ajoute sans rien régénérer. Le lot 1 couvre 8 services sur 10, les deux lots les 10.
- **Choix : les deux annotateurs annotent les mêmes tickets**, séparément, pour mesurer leur accord (kappa de Cohen). Les désaccords sont ensuite tranchés ensemble pour obtenir la référence.
- **Choix : ni la fiche du LLM ni le service réel dans les fichiers**, pour éviter de recopier le LLM (biais d'ancrage) ou de choisir `type_probleme` d'après le service.
- **Choix : mêmes définitions que le LLM.** L'onglet « consigne » reprend les descriptions du schéma et les règles du prompt. `ton` n'a pas de définition, pour les humains comme pour le LLM.
- **Choix : Excel avec listes déroulantes** : seules les valeurs du schéma sont acceptées, donc pas de faute de frappe à nettoyer. Les listes sont dans un onglet caché, car Excel limite une liste écrite en ligne à 255 caractères et celle de `type_probleme` les dépasse. Dépendance ajoutée : `openpyxl`.

---

## 2026-11-25 — Réglage par validation croisée, XGBoost et importance des champs (sur TRAIN et VALID)

Script : `scripts/entrainer_classifieur.py` (réécrit) ; modèles dans `src/ia_ticket_support/modeles.py`. **Test n'est toujours pas utilisé.**

### Démarche (cours TP2 §6, TP3 §6 et §8)

- **Hyperparamètres choisis par validation croisée à 5 plis sur train** (`GridSearchCV`, critère : F1 macro). L'échantillon ne garde qu'un ticket par famille de paraphrases, donc les plis ne partagent pas de quasi-copies.
- **Grilles :**
  - régression logistique (A et C) : `C` de 0,01 à 100 et `class_weight` ;
  - arbre : profondeur de 2 à illimitée, `min_samples_leaf` et `class_weight` ;
  - XGBoost : nombre d'arbres, profondeur et taux d'apprentissage.
  - Un premier passage donnait `C=10` au bord de la grille : grilles élargies, l'optimum est maintenant à l'intérieur.
- **Choix du modèle final de A sur valid**, avec la règle d'égalité (écart de F1 macro < 0,02) : à égalité, on préfère le plus simple et le plus lisible, d'abord la régression logistique, puis l'arbre, puis XGBoost.
- Ce réglage remplace la règle du 25 novembre (choix de `class_weight` sur valid) ; `resultats/valid_etape1.csv` est conservé pour l'historique.

### Résultats

| Approche | Modèle | Meilleurs paramètres (CV) | F1 macro CV (train) | Exactitude valid | F1 macro valid |
|---|---|---|---|---|---|
| 0 | baseline | | | 0,292 | 0,045 |
| **A** | **fiche + régression logistique** | `C=10`, pas de repondération | 0,216 ± 0,020 | **0,378** | **0,210** |
| A | fiche + arbre | profondeur 12, `min_samples_leaf=5` | 0,215 ± 0,011 | 0,332 | 0,223 |
| A | fiche + XGBoost | 300 arbres, profondeur 4, taux 0,1 | 0,220 ± 0,028 | 0,342 | 0,219 |
| **C** | **TF-IDF + régression logistique** | `C=10`, `class_weight=balanced` | 0,270 ± 0,022 | 0,325 | **0,255** |
| B | LLM seul | | | 0,292 | 0,199 |

En gras : les modèles enregistrés (`models/classifieur.joblib` pour A, `models/tfidf.joblib` pour C ; l'arbre réglé est dans `models/arbre.joblib`).

- **Fait :** les trois modèles de A sont **à égalité** (0,21 à 0,22 de F1 macro, en CV comme sur valid, avec des écarts-types d'environ 0,02). **XGBoost n'apporte rien de significatif.** On garde donc la régression logistique : la plus simple, et la meilleure exactitude.
  - → **La limite vient de la fiche, pas du modèle.** Un modèle plus puissant ne tire pas plus d'information de 7 champs catégoriels : c'est un argument clé pour l'exposé.
- **Fait :** le réglage ne change presque rien. A passe de 0,195 à 0,210 sur valid, et C de 0,262 à 0,255 (dans le bruit). La CV a préféré `C=10` pour C, ce qui fait un peu moins bien sur valid : c'est normal, la CV porte sur 1 200 tickets et valid sur 400.
- **Fait :** l'écart entre A et C se maintient : environ 0,05 en CV comme sur valid.
- **L'arbre réglé est profond (12 niveaux) : il n'est plus lisible en entier.** `resultats/arbre_A.txt` n'en affiche que les 4 premiers niveaux. Pour l'exposé, un arbre de profondeur 3 ou 4 resterait plus parlant ; il perd peu (voir la grille en CV).

### Importance des champs de A (permutation sur valid, 30 répétitions) — `resultats/importance_A.csv`

| Champ | Baisse de F1 macro quand on mélange le champ |
|---|---|
| `type_probleme` | **0,086** ± 0,012 |
| `nature` | 0,022 ± 0,009 |
| `urgence_exprimee` | 0,017 ± 0,011 |
| `mentionne_argent` | 0,011 ± 0,007 |
| `produit` | 0,002 ± 0,008 |
| `impact_large` | −0,006 ± 0,013 |
| `ton` | −0,006 ± 0,006 |

- **Fait :** `type_probleme` porte l'essentiel du modèle. **`ton` et `impact_large` ne servent à rien** : les mélanger ne fait pas baisser le score. Ça confirme l'information mutuelle du notebook 01.
- **Attention à la lecture de `produit` :** son information mutuelle avec le service était de 0,12, mais son importance est presque nulle. **Hypothèse :** `produit` est redondant avec `type_probleme`. Quand on mélange un champ, le modèle compense avec l'autre : l'importance par permutation **sous-estime les champs corrélés**.

---

## 2026-11-25 — ÉVALUATION FINALE SUR TEST (faite une seule fois)

Script : `scripts/evaluer_test.py` ; résultats dans `resultats/test/`. Les modèles étaient figés **avant** (commit `aa97da2`) : réglés sur train, choisis sur valid. Rien n'a été modifié après avoir vu le test. Le script refuse désormais de se relancer, sauf avec `--forcer`.

### Scores (400 tickets de test)

| Approche | Exactitude | F1 macro | F1 pondérée |
|---|---|---|---|
| baseline (classe majoritaire) | 0,292 | 0,045 | 0,132 |
| **A** · LLM → fiche → régression logistique | **0,370** | 0,253 | 0,317 |
| **B** · LLM seul (Haiku) | 0,305 | 0,219 | 0,273 |
| **C** · TF-IDF → régression logistique | 0,355 | **0,277** | **0,346** |

### Lecture (faits, puis hypothèses)

- **Fait :** les trois approches battent nettement la baseline (F1 macro de 0,22 à 0,28 contre 0,05).
- **Fait :** l'ordre est le même qu'en validation croisée et sur valid : **C ≥ A ≥ B en F1 macro**. Mais les écarts sont petits : **C − A = 0,024** et **A − B = 0,034** sur test.
  - Sur 400 tickets, des écarts de 2 à 3 points sont de l'ordre du bruit (TP6 §7.1). **On ne peut pas affirmer sur ce seul test que C bat A**, ni que A bat B. Ce qui est solide, c'est que l'ordre se répète sur trois mesures indépendantes (CV sur train, valid, test).
  - L'écart entre A et C était de 0,045 sur valid et de 0,024 sur test : il varie, ce qui confirme qu'il est mal mesuré sur 400 tickets.
- **Fait (exactitude) :** A est le plus exact (0,37), parce qu'il mise sur Technical Support, la classe majoritaire : 246 prédictions sur 400 pour 117 vrais tickets.
- **Fait (B) :** le LLM seul **ne prédit jamais Customer Service** (59 tickets réels) et envoie **77 tickets vers Sales and Pre-Sales** (12 réels) ainsi que 192 vers Technical Support. Il ne connaît pas les conventions de ce support : c'est l'argument principal pour entraîner un classifieur.
- **Fait (par service, F1) :**
  - les trois approches réussissent **Billing and Payments** (0,66 à 0,74) et **Service Outages and Maintenance** (0,48 à 0,67) : les services au vocabulaire le plus marqué ;
  - aucune ne trouve **General Inquiry** (6 tickets) ni **Human Resources** (8 tickets) : F1 nulle partout ;
  - **Technical Support, IT Support et Product Support** se confondent massivement (voir `confusion_A.png`) : des noms proches et des tickets semblables.
- **Hypothèse :** le plafond bas commun aux trois approches vient surtout des étiquettes bruitées et des services qui se recouvrent, plus que des modèles.

### Ce qui n'a pas été fait

- **Pas d'intervalle de confiance** (bootstrap) : il quantifierait le bruit évoqué plus haut. Ce n'est pas demandé par les consignes ; c'est une piste si le temps le permet.

---

## Passage de relais : ce qui reste à faire, sans clé d'API

Tout ce qui suit se fait à partir des fichiers `data/*.csv` :

1. **Approche A : classifieur sur les fiches** — *fait le 25 novembre : régression logistique, arbre et XGBoost réglés en validation croisée, importance des champs par permutation (voir plus haut) ; SHAP non fait*
   - entraîner sur `fiches_v1_train.csv` avec les colonnes de `FicheTicket` et la cible `queue` d'`echantillon.csv`, jointure sur `id_source` ;
   - comparer régression logistique, arbre et XGBoost, et régler les hyperparamètres sur valid ou en validation croisée ;
   - regarder l'importance des variables et SHAP.
2. **Approche C : TF-IDF + régression logistique** sur le texte de `echantillon.csv`, même découpage. — *fait le 25 novembre*
3. **Évaluation finale, une seule fois, sur test** : baseline, A, B (`service_llm_test.csv`) et C. Mesures : F1 macro, exactitude, matrices de confusion. — *faite le 25 novembre (voir plus haut)*
4. **Expérience générative** — *faite : 30 tickets annotés par Thomas et par Lïam séparément, accord et justesse du LLM par rapport à chacun mesurés par `scripts/mesurer_annotation.py` (résultats dans le README) ; désaccords non mis en commun*
   - annoter à la main 30 tickets de valid (60 s'il reste du temps), à deux, séparément ;
   - mesurer la justesse champ par champ de `fiches_v1_valid.csv` (zero-shot) et de `fiches_v1_fewshot_valid.csv` (few-shot).
5. **Application Streamlit** — *faite le 25 novembre : onglet démo sans clé (tickets de valid déjà extraits) et onglet nouveau ticket avec clé ; page « Expériences » non faite : les résultats sont dans le README et dans `resultats/`.*

**Si le schéma ou un prompt change**, il faut ré-extraire, donc une clé (environ 3 minutes, environ 0,60 $).
