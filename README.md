# SECOM : détection de défauts de fabrication de semi-conducteurs
 
Projet d'apprentissage automatique sur le jeu de données **SECOM** (UCI Machine Learning Repository) : prédire, à partir des mesures d'une ligne de production, si une pièce échouera au test final.
 
## Données
 
- 1567 pièces produites du 19/07 au 17/10/2008, décrites par 590 signaux anonymes.
- Cible : 104 échecs (6,6 %). Les classes sont très déséquilibrées : un modèle qui prédit toujours « conforme » atteint 93,4 % d'exactitude. L'exactitude n'est donc pas utilisée comme métrique.
- 116 colonnes constantes et 538 colonnes avec des valeurs manquantes, réparties en seulement 35 configurations de valeurs manquantes distinctes.

## Installation

### Prérequis

- [uv](https://docs.astral.sh/uv/), gestionnaire de paquets et d'environnements Python. Il installe la version de Python indiquée dans `.python-version` et les librairies déclarées dans `pyproject.toml`.

### Librairies utilisées

| Librairie | Usage dans le projet |
|---|---|
| `numpy` | calculs numériques |
| `pandas` | chargement et manipulation des données, regroupement par semaine |
| `matplotlib` | graphiques |
| `seaborn` | graphique de répartition de la cible (notebook 01) |
| `scikit-learn` | pipelines, modèles, validation croisée chronologique, métriques |
| `statsmodels` | intervalles de confiance exacts de Clopper-Pearson (notebook 02) |
| `ipykernel` (dépendance de développement) | noyau Jupyter relié à l'environnement du projet |

### Étapes

1. Cloner le dépôt et installer l'environnement :

   ```bash
   git clone https://github.com/hbodo/SECOM.git
   cd SECOM
   uv sync
   ```

2. Télécharger les données sur la [page UCI du jeu SECOM](https://archive.ics.uci.edu/dataset/179/secom) et placer les fichiers `secom.data` et `secom_labels.data` dans `data/raw/`. Les données ne sont pas incluses dans le dépôt.

3. Lancer Jupyter avec l'environnement du projet :

   ```bash
   uv run --with jupyter jupyter lab
   ```

4. Exécuter les notebooks dans l'ordre (01, 02, 03).
  
## Organisation
 
| Notebook | Contenu |
|---|---|
| `01-exploration.ipynb` | Dimensions, valeurs manquantes (regroupement par configuration), colonnes constantes, horodatages, cible. |
| `02-validation-baseline.ipynb` | Taux de défauts par semaine avec intervalles de confiance exacts (Clopper-Pearson), découpage apprentissage / test, plancher de référence. |
| `03-modeles.ipynb` | Comparaison de modèles, importances des variables, réglage des hyperparamètres, évaluation finale sur le test. |
 
Le chargement des données et le découpage sont dans `src/data.py` (`load_secom`, `split`).
 
## Méthode
 
- **Découpage chronologique** : apprentissage avant le 29/09/2008 (1166 pièces, 80 défauts), test ensuite (401 pièces, 24 défauts). Le taux de défauts varie fortement d'une semaine à l'autre, ce qui exclut un découpage aléatoire.
- **Validation** : `TimeSeriesSplit` à 5 plis sur l'ensemble d'apprentissage. Chaque modèle apprend sur le passé et est évalué sur la période qui suit.
- **Métrique** : précision moyenne (`average_precision`), comparée pli par pli au plancher d'un `DummyClassifier`, dont le score est égal à la proportion de défauts du pli.
- **Prétraitement dans des pipelines** : suppression des colonnes constantes (`VarianceThreshold`) et, pour la régression logistique, imputation par la médiane avec indicateur de valeur manquante. Le prétraitement est ainsi appris sur la seule partie apprentissage de chaque pli.
## Résultats
 
**Validation** (moyenne des 5 plis, précision moyenne) :
 
| Modèle | Moyenne |
|---|---|
| Plancher (`DummyClassifier`) | 0,053 |
| Régression logistique | 0,076 |
| Forêt aléatoire avec `class_weight="balanced"` | 0,112 |
| `HistGradientBoostingClassifier` | 0,138 |
| Forêt aléatoire | 0,147 |
| Forêt aléatoire réglée (`RandomizedSearchCV`) | 0,198 |
 
La forêt réglée retenue utilise 500 arbres, au moins 50 pièces par feuille, 50 % des colonnes à chaque division et une profondeur maximale de 10. Elle dépasse le plancher sur 4 plis sur 5.
 
**Test** (évaluation unique, modèle et règle de décision figés à l'avance) :
 
- Précision moyenne : 0,065, pour un plancher de 0,060 (24 défauts sur 401 pièces).
- Règle « signaler les 10 % de pièces les plus suspectes » : 41 pièces signalées, 2 défauts trouvés sur 24 (rappel 0,083, précision 0,049).
## Conclusion
 
Il n'y a pas de gain mesurable sur la période de test : le modèle reste au niveau du hasard, alors qu'il dépassait le plancher sur 4 des 5 plis en validation. Deux éléments invitent à la prudence : le test ne contient que 24 défauts, et les causes de défauts de l'été peuvent avoir changé à l'automne, le taux de défauts variant fortement d'une période à l'autre.
 
## Limites
 
- Peu de défauts : 80 pour l'apprentissage, 24 pour le test, parfois 4 seulement dans un pli de validation.
- Les colonnes ne sont pas documentées : impossible d'interpréter les variables les plus importantes.
- Les importances de la forêt sont très étalées (aucune variable ne domine).

## Utilisation de l'intelligence artificielle générative

J'ai utilisé Claude comme accompagnement tout au long du projet. Le partage des rôles a été le suivant.

**Ce que j'ai fait :**

- écrire l'ensemble du code des notebooks et de `src/data.py` ;
- mener les analyses et rédiger les commentaires et conclusions ;
- choisir le modèle, la règle de décision et la part de pièces signalées.

**Ce qu'a fait l'IA générative :**

- proposer les méthodes à appliquer (`TimeSeriesSplit`, règle « signaler les X % de pièces les plus suspectes ») ;
- relire les notebooks et signaler des erreurs de code, des chiffres incohérents et des conclusions plus fortes que ce que les résultats permettent d'affirmer, en recalculant certains chiffres de façon indépendante à partir des fichiers UCI ;
- rédaction du README.md
- aider à configurer l'environnement `uv` et le noyau Jupyter.


## Source des données
 
Michael McCann et Adrian Johnston (2008). *SECOM* [jeu de données]. UCI Machine Learning Repository, licence CC BY 4.0. https://archive.ics.uci.edu/dataset/179/secom
 