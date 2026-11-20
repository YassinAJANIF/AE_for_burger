## Génération du jeu de données

Le script `generation.py` génère le jeu de données de référence à partir de la solution exacte de l'équation de Burgers.

* **Espace :** 2048 points sur `[0, 1]`
* **Temps :** 1000 instants sur `[0, 2]`
* **Paramètre :** `Rnum = 1000`
* **Sortie :** `snapshot_matrix.npy` de taille `(2048, 1000)`

Le fichier `snapshot_matrix.npy` est ensuite utilisé comme entrée par les autres scripts du projet.

## Entraînement des Autoencoders

Le script `ae.py` entraîne plusieurs **autoencoders denses** à partir de `snapshot_matrix.npy`.
Les données sont séparées en **80 % entraînement / 20 % validation**, puis un modèle est entraîné pour chaque dimension latente de `2` à `50` (pas de `2`).
L'entraînement utilise **Adam**, une perte **MSE**, un scheduler de learning rate et un **early stopping**.
Les modèles entraînés sont sauvegardés dans `AE_models/` et les courbes de loss dans `AE_losses/`.
Les principaux paramètres modifiables sont `latent_dims`, `num_epochs`, `patience` et `learning_rate`.

### Exécution

```bash
python3 ae.py
```
## Comparaison POD / Autoencoder

Le script `comparaison.py` compare la **POD (Proper Orthogonal Decomposition)** et les **Autoencoders** en termes d'erreur de reconstruction.
Il charge les snapshots depuis `snapshot_matrix.npy` ainsi que les modèles entraînés présents dans `AE_models/`.
Pour chaque dimension réduite de `2` à `50` (pas de `2`), il calcule l'erreur relative de reconstruction de la POD et de l'Autoencoder.
Les erreurs sont calculées avec la norme de Frobenius :

```text
||X - X_reconstructed|| / ||X||
```

Les résultats sont sauvegardés dans `comparison/pod_vs_ae_errors.csv`.
Des GIFs comparant la solution originale et la reconstruction AE sont générés pour les dimensions `2, 10, 20, 30 et 50`.
La comparaison des erreurs POD / AE est également représentée sur un graphique en échelle logarithmique.
Les figures sont sauvegardées aux formats **PDF** et **PNG** dans le dossier `figures/`, avec les GIFs.
Si un modèle AE est absent, la dimension correspondante est ignorée pour l'AE et l'erreur est indiquée comme `N/A`.

### Fichiers nécessaires

```text
snapshot_matrix.npy
AE_models/dense_autoencoder_complete_latent_*.pth
```

### Exécution

```bash
python3 comparaison.py
```
## Ordre d'exécution

Les scripts doivent être exécutés dans l'ordre suivant :

```text
1. generation.py
        ↓
2. ae.py
        ↓
3. comparaison.py
```

1. **`generation.py`** — génère `snapshot_matrix.npy`, utilisé comme donnée d'entrée.
2. **`ae.py`** — entraîne les Autoencoders à partir des snapshots et sauvegarde les modèles dans `AE_models/`.
3. **`comparaison.py`** — compare les Autoencoders avec la POD et enregistre le CSV dans `comparison/` et les figures dans `figures/`.

Chaque étape dépend donc des fichiers générés par l'étape précédente.

