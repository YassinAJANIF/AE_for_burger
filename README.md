# Reconstruction de la solution de Burgers

Exécuter depuis la racine du dépôt.

```bash
python3 generation.py
python3 ae.py
python3 comparaison.py
```

- `generation.py` échantillonne la solution exacte sur 4 096 points dans [0, 1] et 1 000 instants dans [0, 2], avec un nombre de Reynolds de 1 000. La sortie est `snapshot_matrix.npy` de forme `(4096, 1000)`.
- Les 500 snapshots pairs (indices NumPy 1, 3, …) sont réservés à l'apprentissage. La POD utilise les 500. Pour l'autoencodeur, un snapshot sur cinq de ce groupe sert à la validation (400 pour ajuster les poids, 100 pour l'arrêt anticipé).
- Les 500 snapshots impairs (indices NumPy 0, 2, …) sont réservés au test. Le 401ᵉ snapshot correspond à l'indice NumPy 400.
- `ae.py` entraîne les modèles pour les dimensions latentes 2 à 50 par pas de 2, puis enregistre les modèles dans `AE_models_even/` et les historiques dans `AE_losses_even/`. Relancer l'entraînement pour obtenir les modèles de ce découpage.
- `comparaison.py` projette le snapshot exact 500 dans la base POD et le passe dans l'autoencodeur. Le CSV `comparison/snapshot_401_pod_vs_ae_errors.csv` contient les erreurs relatives en norme euclidienne pour chaque dimension. Une cellule `nan` indique un modèle absent. Le dossier `figures/` contient les courbes d'erreur, les profils du snapshot 401 et les GIFs sur les snapshots de test.
