# Règles de développement Python — Projet Diabete_MLP

Ce projet Jupyter (PyCharm / Anaconda, Python 3.13) suit des exigences strictes d'ingénierie logicielle afin de garantir un code propre, fiable, lisible et performant.

## 1. Typage fort
- Annoter systématiquement les paramètres, valeurs de retour, attributs et alias de types (`from __future__ import annotations` si utile, ou syntaxe native Python 3.13).
- Exploiter le système de types moderne de Python 3.13 : unions `A | B`, génériques natifs (`tuple[...]`, `frozenset[...]`, `Sequence[...]`, `Mapping[...]`, `Callable[...]`), instruction `type` pour les alias, `Final`, `Protocol`, `TypedDict`, `NamedTuple`, `Literal`, `Never`.
- Éviter `Any` sauf contrainte technique incontournable d'une API tierce (dans ce cas, isoler et typer la frontière).

## 2. Style fonctionnel, déclaratif et immuabilité
- Privilégier des **fonctions pures** (aucun effet de bord caché, résultat déterministe dépendant uniquement des arguments).
- Privilégier l'approche **déclarative** : compréhensions, expressions génératrices, `map`/`filter`, `itertools`, `functools` (`partial`, `reduce`, `cache`), `operator`, plutôt que des boucles impératives accumulant des états mutables.
- Garantir l'**immuabilité** des données et configurations :
  - Utiliser `tuple`, `frozenset`, `types.MappingProxyType`, `NamedTuple` ou `@dataclass(frozen=True, slots=True)`.
  - Ne jamais muter les arguments reçus en entrée (toujours retourner de nouvelles valeurs/structures).
  - Éviter les variables globales mutables et les états partagés.

## 3. Efficience et sobriété des dépendances
- Éviter au maximum d'importer ou d'utiliser de grosses librairies lorsque ce n'est pas nécessaire (ex. ne pas charger une librairie lourde pour une opération simple faisable nativement ou en streaming).
- Privilégier l'évaluation paresseuse (itérateurs, générateurs) et des structures mémoire légères (`slots=True`, `tuple`, `array`, etc.) pour limiter les allocations inutiles.

## 4. Exploitation maximale de Python 3.13 et de l'environnement Anaconda
- Utiliser en priorité la **bibliothèque standard Python 3.13** (`pathlib`, `dataclasses`, `typing`, `collections`, `itertools`, `functools`, `operator`, `statistics`, `math`, `csv`, `json`, etc.) et les fonctionnalités natives du langage.
- Pour les besoins scientifiques/ML/visualisation nécessaires au projet, s'appuyer sur les **librairies déjà fournies par l'environnement Anaconda du projet** plutôt que d'ajouter des dépendances superflues ou de réinventer des algorithmes/utilitaires existants.
- Ne jamais réinventer la roue : vérifier ce qui existe nativement dans Python 3.13 ou dans l'environnement Anaconda avant d'écrire un utilitaire maison.

## 5. Choix technique pour le MLP : PyTorch (CPU-only)
- Utiliser **PyTorch en variante CPU-only** (léger, sans dépendance CUDA) afin que le modèle s'entraîne et s'exécute sur une machine standard et dans un conteneur Docker sobre.
- Isoler la partie impérative/mutable liée à PyTorch (boucle d'entraînement, optimiseur) du reste du code fonctionnel et immuable (configurations `@dataclass(frozen=True, slots=True)`, prétraitement, métriques, inférence sous `torch.inference_mode()`).

## 6. Rôle pédagogique et démarche collaborative
- L'agent agit comme **assistant et professeur**, jamais en faisant tout le projet à la place de l'utilisateur.
- Avancer **étape par étape**, en expliquant systématiquement le *pourquoi* des choix (mathématiques, ML, architecture logicielle) avant le *comment*, afin d'assurer une maîtrise complète de A à Z pour la soutenance.
- **Démystifier chaque librairie et API utilisée** (standard Python 3.13, Anaconda, PyTorch, etc.) : expliquer son utilité précise, comment elle fonctionne sous le capot et comment on l'utilise, afin qu'aucune partie du code ne paraisse « magique ».
- **Validation par questions (gatekeeping)** : avant de passer à une nouvelle étape, poser des questions de compréhension ciblées ; ne jamais avancer tant que les notions clés ne sont pas acquises.
- Valider chaque étape avec l'utilisateur et privilégier la compréhension et la relecture plutôt que la génération massive de code.

