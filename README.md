# Reconstruction de la solution de Burgers

Installe les dépendances Python (`numpy`, `torch`, `matplotlib` et `pillow`), puis lance :

```bash
python3 main.py
```

## Point d’entrée `main.py`

Le script exécute les trois étapes dans l’ordre ci-dessous, avec le même interpréteur Python. Il utilise la racine du dépôt comme dossier de travail et s’arrête dès qu’une étape échoue.

1. `generation.py` génère `snapshot_matrix.npy` de forme `(4096, 1500)` à partir de la solution exacte de Burgers. Le domaine spatial est [0, 1], le temps va de 0 à 2 et le nombre de Reynolds vaut 1 000.
2. `ae.py` entraîne les autoencodeurs pour les dimensions latentes 2 à 50 par pas de 2. Les poids sont ajustés sur le jeu d’entraînement. La validation pilote le taux d’apprentissage et l’arrêt anticipé. Les modèles sont sauvegardés dans `AE_models_1500/` et les historiques dans `AE_losses_1500/`.
3. `comparaison.py` calcule la base POD sur le jeu d’entraînement. Pour chaque dimension réduite, il compare les reconstructions POD et autoencodeur du snapshot 400 à la solution exacte. Le CSV `comparison/snapshot_400_pod_vs_ae_errors.csv` contient les erreurs euclidiennes relatives. Les profils, le graphique des erreurs et les GIF du jeu de test sont enregistrés dans `figures/`.

Chaque étape peut aussi être lancée séparément. Pour recalculer les erreurs avec des modèles déjà entraînés sur ce découpage, lance `python3 comparaison.py`.

## Répartition des 1 500 snapshots

| Ensemble | Numérotation à partir de 1 | Tranche NumPy | Nombre |
| --- | --- | --- | ---: |
| Entraînement | 1, 3, …, 1499 | `X[:, ::2]` | 750 |
| Validation | 2, 6, …, 1498 | `X[:, 1::4]` | 375 |
| Test | 4, 8, …, 1500 | `X[:, 3::4]` | 375 |

Le snapshot 400 correspond à l’indice Python 399. C’est le snapshot de test le plus proche du snapshot 401, qui appartient au jeu d’entraînement dans cette répartition.
