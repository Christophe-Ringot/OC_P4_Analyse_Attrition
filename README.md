# Analyse de l'attrition : comprendre et anticiper les démissions

![Python](https://img.shields.io/badge/Python-3.11.9-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.3-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.0-189FDD)
![SHAP](https://img.shields.io/badge/SHAP-interprétabilité-FF0051)
![Seaborn](https://img.shields.io/badge/Seaborn-0.13-4C72B0)
![Poetry](https://img.shields.io/badge/Poetry-2.x-60A5FA?logo=poetry&logoColor=white)

Modèle de classification qui **estime le risque de démission de chaque employé** et
explique les facteurs qui l'influencent. Le projet couvre le rapprochement de
trois sources RH, la création de variables, la comparaison de modèles sur des
classes déséquilibrées, le choix du seuil de décision et l'interprétation globale
et individuelle des prédictions.

> Projet 4 de la formation **AI Engineer** d'OpenClassrooms.
> Le scénario (ESN TechNova Partners) est pédagogique.

## Sommaire

- [Contexte](#contexte)
- [Résultats](#résultats)
- [Démarche](#démarche)
- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Limites](#limites)
- [Pistes d'amélioration](#pistes-damélioration)

## Contexte

TechNova Partners, ESN spécialisée dans le conseil en transformation digitale,
subit un turnover plus élevé que d'habitude. Le département RH veut dépasser les
intuitions recueillies auprès des démissionnaires et obtenir une vision objective,
avec deux attentes :

1. **identifier les causes probables** des départs ;
2. **repérer les employés à risque** pour agir avant la démission.

Trois extraits de données sont fournis, pour 1 470 employés :

| Fichier               | Contenu                                                                  |
| --------------------- | ------------------------------------------------------------------------ |
| `extrait_sirh.csv`    | âge, poste, salaire, ancienneté, situation familiale                      |
| `extrait_eval.csv`    | notes d'évaluation, satisfaction, heures supplémentaires, augmentation    |
| `extrait_sondage.csv` | formation, déplacements, distance, promotion, **départ de l'entreprise** |

Les départs concernent **16,1 % des employés** (237 sur 1 470). Avec un tel
déséquilibre, un modèle qui prédirait « personne ne part » aurait raison 84 fois
sur 100 sans rien apporter : l'accuracy n'est donc pas utilisée.

## Résultats

Manquer un départ coûte plus cher que s'intéresser à tort à un employé qui reste.
La métrique principale est donc le **F2**, qui combine précision et rappel en
donnant plus de poids au rappel (la part des départs détectés).

### Comparaison des modèles

Moyennes en validation croisée à 5 plis, au seuil de décision par défaut :

| Modèle                    | F2        | Précision | Rappel    | Stabilité (CV) |
| ------------------------- | --------- | --------- | --------- | -------------- |
| Référence naïve           | 0,16      | 0,17      | 0,16      | 20,4 %         |
| **Régression logistique** | **0,650** | **0,423** | **0,753** | **4,4 %**      |
| XGBoost                   | 0,458     | 0,671     | 0,426     | 11,7 %         |
| Random Forest             | 0,222     | 0,827     | 0,189     | 37,4 %         |

Le CV (coefficient de variation) mesure la dispersion du F2 entre les plis : plus
il est faible, plus le modèle est stable.

### Après ajustement du seuil et optimisation

Scores sur le jeu de test (294 employés, dont 47 départs), chaque modèle utilisant
le seuil qui maximise son F2 :

| Modèle                     | F2        | Précision | Rappel    |
| -------------------------- | --------- | --------- | --------- |
| **Random Forest optimisé** | **0,653** | **0,325** | **0,872** |
| Régression logistique      | 0,641     | 0,387     | 0,766     |
| Random Forest initial      | 0,615     | 0,302     | 0,830     |
| XGBoost                    | 0,504     | 0,417     | 0,532     |

- **Le Random Forest optimisé est retenu** : il détecte **41 départs sur 47**, le
  meilleur rappel, avec un seuil de 0,38.
- **La contrepartie** : environ deux alertes sur trois concernent un employé qui
  reste. Le modèle sert à orienter l'attention des RH, pas à décider.
- **L'optimisation a surtout stabilisé le modèle** : son CV passe de 37,4 % à
  15,5 %.
- **La régression logistique reste très proche**, plus simple et plus stable : elle
  montre qu'une grande partie du signal est linéaire.
- **Un modèle allégé suffit** : avec 60 % des variables, le F2 reste à 0,655.

### Facteurs associés aux départs

![Analyse SHAP globale](docs/images/shap_beeswarm.png)

Chaque point est un employé. À droite, la variable augmente le risque estimé ; à
gauche, elle le réduit. La couleur indique si la valeur est élevée (rouge) ou
faible (bleu).

| Facteur                                       | Effet sur le risque estimé            | Levier RH à étudier                           |
| --------------------------------------------- | ------------------------------------- | --------------------------------------------- |
| Heures supplémentaires                        | nettement plus élevé                  | charge de travail, compensation               |
| Pas de participation au plan d'épargne (PEE)  | plus élevé                            | information et accès au PEE                   |
| Revenu mensuel faible                         | plus élevé                            | politique salariale                           |
| Employés jeunes ou peu expérimentés           | plus élevé                            | parcours d'intégration, perspectives          |
| Peu d'ancienneté ou responsable récent        | plus élevé                            | suivi des premières années et des changements |

### Expliquer un cas individuel

![Explication SHAP pour un employé](docs/images/shap_waterfall.png)

Pour cet employé, le risque estimé atteint 0,61, au-dessus du seuil de 0,38. Les
heures supplémentaires, la faible expérience et l'arrivée récente l'augmentent ;
l'âge et la participation au PEE le réduisent. Les valeurs affichées à gauche sont
celles après transformation logarithmique.

<details>
<summary>Autres graphiques : comparaison, optimisation, importance, réduction des variables</summary>

![Comparaison des modèles en validation croisée](docs/images/comparaison_modeles.png)

![Random Forest avant et après optimisation](docs/images/random_forest_optimise.png)

![Dix variables les plus importantes](docs/images/importance_variables.png)

![Réduction du nombre de variables](docs/images/reduction_variables.png)

</details>

## Démarche

```mermaid
flowchart TB
    A[SIRH] --> D[Jointure interne<br/>1 470 employés]
    B[Évaluations] --> D
    C[Sondage] --> D
    D --> E[Nettoyage<br/>et contrôles qualité]
    E --> F[Création de 6 variables]
    F --> G[Séparation stratifiée 80 / 20<br/>et prétraitement]
    G --> H[Comparaison de 4 modèles<br/>validation croisée]
    H --> I[Ajustement du seuil<br/>F2 maximal]
    I --> J[Random Forest<br/>GridSearchCV]
    J --> K[Interprétation SHAP<br/>globale et individuelle]
```

1. **Rapprochement des sources** : l'identifiant employé est reconstruit dans
   chaque fichier, puis une jointure interne réunit les trois. Aucun employé n'est
   perdu.
2. **Nettoyage et contrôles** : conversion des pourcentages et des réponses oui /
   non, recherche de doublons, de salaires négatifs et d'incohérences de dates.
   Aucune anomalie trouvée, aucun revenu hors norme (méthode IQR x 3).
3. **Création de variables** : expérience rapportée à l'âge, revenu par année
   d'expérience, mobilité interne, satisfaction combinée, et deux termes au carré.
4. **Prétraitement** : transformation logarithmique, normalisation pour la
   régression logistique, encodage one-hot des catégories.
5. **Déséquilibre des classes** : séparation stratifiée et pondération de la classe
   minoritaire (`class_weight`, `scale_pos_weight`).
6. **Seuil de décision** : 50 seuils testés par modèle pour maximiser le F2.
7. **Optimisation** : 72 combinaisons d'hyperparamètres en validation croisée
   stratifiée, soit 360 entraînements.
8. **Interprétation** : importance native du Random Forest, SHAP global
   (beeswarm) et individuel (waterfall).

## Structure du projet

```
.
├── main.ipynb                # notebook complet : données, modèles, interprétation
├── data/
│   ├── extrait_sirh.csv      # données administratives
│   ├── extrait_eval.csv      # évaluations annuelles
│   └── extrait_sondage.csv   # sondage et indicateur de départ
├── docs/images/              # figures de ce README, issues du notebook
├── pyproject.toml            # dépendances
└── poetry.lock               # versions figées
```

## Installation

### Prérequis

| Outil                                                        | Version           | Utilité                   |
| ------------------------------------------------------------ | ----------------- | ------------------------- |
| [Python](https://www.python.org/downloads/release/python-3119/) | 3.11.9 exactement | exécuter le notebook      |
| [Poetry](https://python-poetry.org/docs/#installation)       | 2.x               | installer les dépendances |
| VS Code (extension Jupyter) ou équivalent                    | récent            | ouvrir le notebook        |

Les données sont incluses dans le dépôt et aucun GPU n'est nécessaire.

### 1. Cloner le dépôt

```bash
git clone https://github.com/Christophe-Ringot/OC_P4_Analyse_Attrition.git
cd OC_P4_Analyse_Attrition
```

### 2. Installer les dépendances

```bash
poetry install --no-root
```

## Utilisation

Ouvrir `main.ipynb` avec l'environnement créé par Poetry comme noyau, puis exécuter
toutes les cellules dans l'ordre. La recherche d'hyperparamètres est l'étape la
plus longue.

Les résultats sont conservés dans le notebook et consultables sur GitHub sans rien
exécuter.

## Limites

- **Scores de test optimistes** : les seuils de décision ont été choisis sur le jeu
  de test lui-même. Il faudrait les fixer sur un jeu de validation, puis mesurer
  une seule fois sur le test.
- **Peu de départs** : 47 dans le jeu de test, un écart de quelques employés suffit
  à faire bouger les scores.
- **Association ne veut pas dire cause** : SHAP décrit ce que le modèle utilise, pas
  ce qui provoque une démission. Les leviers RH doivent être confirmés sur le
  terrain.
- **Usage sensible** : le modèle exploite l'âge, le genre et la situation familiale.
  Un usage réel demanderait une analyse des biais, un cadre RGPD et une décision
  toujours humaine.

## Pistes d'amélioration

- Choisir le seuil en validation croisée et réserver le test à la mesure finale.
- Optimiser aussi la régression logistique et XGBoost pour une comparaison à armes
  égales.
- Tester le rééquilibrage des classes par sur-échantillonnage (SMOTE).
- Mesurer l'effet du retrait des variables sensibles sur les performances.
- Chiffrer le coût d'un départ manqué et d'une fausse alerte avec les RH.

## Auteur

**Christophe Ringot** : [GitHub](https://github.com/Christophe-Ringot) ·
[Hugging Face](https://huggingface.co/christophe-ringot)
