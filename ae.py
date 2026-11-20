
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Entraînement des autoencodeurs denses pour Burgers 1D.

- Utilisation du GPU CUDA si disponible
- Architecture dense avec activations ELU
- Dimensions latentes : 2, 4, ..., 50
- Entraînement et validation
- Early stopping
- Sauvegarde du meilleur modèle
- Sauvegarde des courbes de pertes
"""

import os
import time
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 1. Configuration GPU / CPU
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70, flush=True)
print("CONFIGURATION PYTORCH", flush=True)
print("=" * 70, flush=True)

print("Version PyTorch :", torch.__version__, flush=True)
print("Device utilisé :", device, flush=True)

if device.type == "cuda":
    print("GPU :", torch.cuda.get_device_name(0), flush=True)
    print("CUDA :", torch.version.cuda, flush=True)
else:
    print("ATTENTION : entraînement sur CPU", flush=True)


# ============================================================
# 2. Définition de l'autoencodeur
# ============================================================

class DenseAutoencoder(nn.Module):

    def __init__(self, input_dim, latent_dim):

        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ELU(),

            nn.Linear(1024, 512),
            nn.ELU(),

            nn.Linear(512, 256),
            nn.ELU(),

            nn.Linear(256, 128),
            nn.ELU(),

            nn.Linear(128, 64),
            nn.ELU(),

            nn.Linear(64, latent_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ELU(),

            nn.Linear(64, 128),
            nn.ELU(),

            nn.Linear(128, 256),
            nn.ELU(),

            nn.Linear(256, 512),
            nn.ELU(),

            nn.Linear(512, 1024),
            nn.ELU(),

            nn.Linear(1024, input_dim),
        )

    def forward(self, x):

        encoded = self.encoder(x)
        decoded = self.decoder(encoded)

        return decoded


# ============================================================
# 3. Chargement des snapshots
# ============================================================

all_snapshots = np.load("snapshot_matrix.npy")

print(
    "Shape originale :", all_snapshots.shape,
    flush=True
)

# Format : (nombre_snapshots, nombre_points_spatiaux)
all_snapshots = torch.tensor(
    all_snapshots.T,
    dtype=torch.float32
)

print(
    "Shape pour PyTorch :", all_snapshots.shape,
    flush=True
)


# ============================================================
# 4. Découpage entraînement / validation
# ============================================================

# Numérotation des snapshots à partir de 1 :
#
# Train : 1, 3, 5, 7, ...
# Val   : 2, 6, 10, 14, ...
#
# Les autres snapshots ne sont pas utilisés ici.

train_data = all_snapshots[::2]
val_data = all_snapshots[1::4]

train_dataset = TensorDataset(train_data, train_data)
val_dataset = TensorDataset(val_data, val_data)

print(
    f"Entraînement : {len(train_data)} snapshots",
    flush=True
)

print(
    f"Validation : {len(val_data)} snapshots",
    flush=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False
)


# ============================================================
# 5. Paramètres généraux
# ============================================================

input_dim = all_snapshots.shape[1]

latent_dims = range(2, 51, 2)

num_epochs = 1000
patience = 30
learning_rate = 1e-3

os.makedirs("AE_models_1500", exist_ok=True)
os.makedirs("AE_losses_1500", exist_ok=True)


# ============================================================
# 6. Fonction d'entraînement
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    latent_dim,
    num_epochs,
    patience
):

    best_val_loss = float("inf")
    patience_counter = 0
    best_model_state = None

    train_losses = []
    val_losses = []

    start_time = time.perf_counter()

    for epoch in range(num_epochs):

        # ----------------------------------------------------
        # Entraînement
        # ----------------------------------------------------

        model.train()
        train_loss = 0.0

        for data, _ in train_loader:

            # Transfert des données vers GPU
            data = data.to(device)

            optimizer.zero_grad()

            outputs = model(data)

            loss = criterion(outputs, data)

            loss.backward()

            optimizer.step()

            train_loss += loss.item() * data.size(0)

        train_loss /= len(train_loader.dataset)

        train_losses.append(train_loss)

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        model.eval()
        val_loss = 0.0

        with torch.no_grad():

            for data, _ in val_loader:

                # Transfert vers GPU
                data = data.to(device)

                outputs = model(data)

                loss = criterion(outputs, data)

                val_loss += loss.item() * data.size(0)

        val_loss /= len(val_loader.dataset)

        val_losses.append(val_loss)

        # ----------------------------------------------------
        # Scheduler
        # ----------------------------------------------------

        scheduler.step(val_loss)

        print(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Latent dim = {latent_dim} "
            f"Train Loss = {train_loss:.8e} "
            f"Val Loss = {val_loss:.8e}",
            flush=True
        )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            patience_counter = 0

            # Sauvegarder les meilleurs poids sur CPU
            best_model_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        else:

            patience_counter += 1

            if patience_counter >= patience:

                print(
                    f"Early stopping "
                    f"(latent_dim = {latent_dim})",
                    flush=True
                )

                break

    # --------------------------------------------------------
    # Restauration du meilleur modèle
    # --------------------------------------------------------

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    print(
        f"Meilleure validation "
        f"(latent dim = {latent_dim}) : "
        f"{best_val_loss:.8e}",
        flush=True
    )

    print(
        f"Temps d'entraînement : {elapsed:.2f} s",
        flush=True
    )

    # --------------------------------------------------------
    # Sauvegarde des pertes
    # --------------------------------------------------------

    np.save(
        f"AE_losses_1500/train_losses_latent_{latent_dim}.npy",
        np.array(train_losses)
    )

    np.save(
        f"AE_losses_1500/val_losses_latent_{latent_dim}.npy",
        np.array(val_losses)
    )

    return train_losses, val_losses


# ============================================================
# 7. Entraînement des autoencodeurs
# ============================================================

criterion = nn.MSELoss()

for latent_dim in latent_dims:

    print("\n" + "=" * 70, flush=True)

    print(
        f"ENTRAÎNEMENT AUTOENCODEUR "
        f"AVEC LATENT DIM = {latent_dim}",
        flush=True
    )

    print("=" * 70, flush=True)

    # Nouveau modèle transféré sur GPU
    model = DenseAutoencoder(
        input_dim,
        latent_dim
    ).to(device)

    # Vérification du device du modèle
    print(
        "Device du modèle :",
        next(model.parameters()).device,
        flush=True
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.1,
        patience=5
    )

    # Entraînement
    train_model(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        latent_dim,
        num_epochs=num_epochs,
        patience=patience
    )

    # --------------------------------------------------------
    # Sauvegarde du modèle complet
    # --------------------------------------------------------

    # Déplacer le modèle vers CPU pour la sauvegarde
    model = model.cpu()

    model_filename = (
        f"AE_models_1500/"
        f"dense_autoencoder_complete_latent_{latent_dim}.pth"
    )

    torch.save(model, model_filename)

    print(
        f"Modèle sauvegardé : {model_filename}",
        flush=True
    )

    # Libérer les références aux objets
    del model, optimizer, scheduler

    if device.type == "cuda":
        torch.cuda.empty_cache()


print("\n" + "=" * 70, flush=True)
print("TOUS LES AUTOENCODEURS ONT ÉTÉ ENTRAÎNÉS", flush=True)
print("=" * 70, flush=True)

