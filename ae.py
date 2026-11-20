
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os

# Définition du modèle Autoencoder
class DenseAutoencoder(nn.Module):

    def __init__(self, input_dim, latent_dim):

        super(DenseAutoencoder, self).__init__()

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

            nn.Linear(64,128),
            nn.ELU(),

            nn.Linear(128,256),
            nn.ELU(),

            nn.Linear(256,512),
            nn.ELU(),

            nn.Linear(512,1024),
            nn.ELU(),

            nn.Linear(1024, input_dim),
        )

    def forward(self, x):

        encoded = self.encoder(x)
        decoded = self.decoder(encoded)

        return decoded

# Chargement des snapshots
all_snapshots = np.load("snapshot_matrix.npy")

print("Shape originale :", all_snapshots.shape)

all_snapshots = torch.tensor(all_snapshots.T, dtype=torch.float32)

print("Shape pour PyTorch :", all_snapshots.shape)

# Création du dataset
# Snapshots pairs (numérotation à partir de 1) réservés au développement.
train_pool = all_snapshots[1::2]
val_mask = torch.arange(len(train_pool)) % 5 == 4
train_data = train_pool[~val_mask]
val_data = train_pool[val_mask]

train_dataset = TensorDataset(train_data, train_data)
val_dataset = TensorDataset(val_data, val_data)
print(f"Entraînement : {len(train_data)}, validation : {len(val_data)}")

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)


# Paramètres généraux

input_dim = all_snapshots.shape[1]

# Choix du nombre de modèle a entrainer
latent_dims = range(2, 51, 2)

# Nombre d'epoch
num_epochs = 1000
patience = 30

learning_rate = 1e-3

# Dossiers de sauvegarde
os.makedirs("AE_models_even", exist_ok=True)

os.makedirs("AE_losses_even", exist_ok=True)

# Fonction d'entraînement
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, latent_dim, num_epochs, patience):

    best_val_loss = float('inf')
    patience_counter = 0
    
    best_model_state = None

    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):
        # Entraînement
        model.train()

        train_loss = 0.0

        for data, _ in train_loader:

            optimizer.zero_grad()

            outputs = model(data)

            loss = criterion(outputs, data)

            loss.backward()

            optimizer.step()

            train_loss += (loss.item() * data.size(0))

        train_loss /= len(train_loader.dataset)

        train_losses.append(train_loss)

        # Validation
        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for data, _ in val_loader:

                outputs = model(data)

                loss = criterion(outputs, data)

                val_loss += (loss.item() * data.size(0))

        val_loss /= len(val_loader.dataset)

        val_losses.append(val_loss)

        # Scheduler
        scheduler.step(val_loss)


        print(f"Epoch [{epoch+1}/{num_epochs}] "
            f"Latent dim = {latent_dim} "
            f"Train Loss = {train_loss:.8e} "
            f"Val Loss = {val_loss:.8e}"
        )

        # Early stopping
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            patience_counter = 0

            best_model_state = {key: value.cpu().clone()
                for key, value in model.state_dict().items()
            }

        else:
            patience_counter += 1
            if patience_counter >= patience:

                print(f"Early stopping "
                    f"(latent_dim = {latent_dim})")

                break

    # Restauration du meilleur modèle
    if best_model_state is not None:

        model.load_state_dict(best_model_state)

    print(f"Meilleure validation "
        f"(latent dim = {latent_dim}) : "
        f"{best_val_loss:.8e}")

    # Sauvegarde des losses
    np.save(f"AE_losses_even/train_losses_latent_{latent_dim}.npy", np.array(train_losses))

    np.save(f"AE_losses_even/val_losses_latent_{latent_dim}.npy", np.array(val_losses))

    return train_losses, val_losses

# Entraînement des différents Autoencoders
criterion = nn.MSELoss()

for latent_dim in latent_dims:

    print("\n")
    print("=" * 70)
    print(f"ENTRAÎNEMENT AUTOENCODEUR "
        f"AVEC LATENT DIM = {latent_dim}")
    print("=" * 70)
    
    # Nouveau modèle
    model = DenseAutoencoder(input_dim, latent_dim)

    # Nouvel optimiseur
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Nouveau scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)

    # Entraînement
    train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, latent_dim, num_epochs=num_epochs, patience=patience)

    # Sauvegarde du modèle
    model_filename = (f"AE_models_even/"
        f"dense_autoencoder_complete_latent_{latent_dim}.pth")

    torch.save(model, model_filename)
    print(f"Modèle sauvegardé : {model_filename}")
    print("\n")
    print("=" * 70)
    print("TOUS LES AUTOENCODEURS ONT ÉTÉ ENTRAÎNÉS")
    print("=" * 70)


