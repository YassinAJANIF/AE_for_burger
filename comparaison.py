import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import os

from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.pyplot as plt


def create_combined_gif(x, tsteps, original_snapshot, autoencoder_reconstructed, latent_dim):

    fig, ax = plt.subplots(figsize=(10, 6))

    # Limites des axes
    ax.set_xlim(x[0], x[-1])

    # Même échelle pour les deux courbes
    ymin = min(original_snapshot.min(), autoencoder_reconstructed.min())
    ymax = max(original_snapshot.max(), autoencoder_reconstructed.max())

    margin = 0.05 * (ymax - ymin)
    ax.set_ylim(ymin - margin, ymax + margin)

    # Courbes initiales
    line_original, = ax.plot(x, original_snapshot[:, 0], 'b-', label='Original')
    line_autoencoder, = ax.plot(x, autoencoder_reconstructed[:, 0], 'r--', label=f'Autoencoder (r={latent_dim})')

    ax.set_xlabel('x')
    ax.set_ylabel('u(x,t)')
    ax.legend()
    ax.grid(True)

    # Fonction de mise à jour
    def update(frame):

        line_original.set_ydata(original_snapshot[:, frame])
        line_autoencoder.set_ydata(autoencoder_reconstructed[:, frame])

        ax.set_title(f'Comparaison au temps t = {tsteps[frame]:.4f}')

        return line_original, line_autoencoder

    # Création de l'animation
    ani = FuncAnimation(fig, update, frames=len(tsteps), blit=True)

    # Sauvegarde
    filename = os.path.join(FIGURES_FOLDER, f"test_1500_ae_reconstruction_latent_{latent_dim}.gif")

    ani.save(filename, writer=PillowWriter(fps=10))
    plt.close(fig)
    print(f"GIF sauvegardé : {filename}")

# Paramètres
SNAPSHOT_FILE = "snapshot_matrix.npy"
AE_FOLDER = "AE_models_1500"
TARGET_SNAPSHOT = 400
TARGET_INDEX = TARGET_SNAPSHOT - 1
OUTPUT_FOLDER = "comparison"
FIGURES_FOLDER = "figures"

# Dimensions réduites à comparer :
dimensions = list(range(2, 51, 2))
gif_dimensions = [2, 10, 20, 30, 50]

# Création du dossier de résultats
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(FIGURES_FOLDER, exist_ok=True)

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
X = np.load(SNAPSHOT_FILE)

print("================================================")
print("DONNEES")
print("================================================")

print("Shape de snapshot_matrix :", X.shape)

x = np.linspace(0.0, 1.0, X.shape[0])

tsteps = np.linspace(0.0, 2.0, X.shape[1])
X_train = X[:, ::2]
X_test = X[:, 3::4]
x_ref = X_test[:, TARGET_INDEX // 4]
target_time = tsteps[TARGET_INDEX]

# Fonction de calcul de l'erreur
def reconstruction_error(X, X_reconstructed):
    """
    Erreur relative de reconstruction :

        ||X - X_reconstructed||_2
        -------------------------
               ||X||_2
    """
    numerator = np.linalg.norm(X - X_reconstructed, ord=2)

    denominator = np.linalg.norm(X, ord=2)

    return numerator / denominator

# Calcul de la POD
print("\n")
print("================================================")
print("CALCUL DE LA POD")
print("================================================")

# SVD :
U, S, Vt = np.linalg.svd(X_train, full_matrices=False)

print("Shape U :", U.shape)
print("Shape S :", S.shape)
print("Shape Vt:", Vt.shape)

# Erreurs POD
pod_errors = []
pod_profiles = {}

print("\nErreurs POD :")

for r in dimensions:

    # Les r premiers modes
    U_r = U[:, :r]

    # Projection des snapshots sur les r modes
    coefficients = U_r.T @ x_ref

    # Reconstruction
    X_pod = U_r @ coefficients

    # Erreur
    error = reconstruction_error(x_ref, X_pod)
    if r in gif_dimensions:
        pod_profiles[r] = X_pod
    pod_errors.append(error)

    print(f"r = {r:2d}  " 
            f"erreur POD = {error:.8e}")

X_torch = torch.tensor(X_test.T, dtype=torch.float32)

# Calcul des erreurs AE
ae_errors = []
ae_profiles = {}

print("\n")
print("================================================")
print("AUTOENCODEURS")
print("================================================")

for r in dimensions:

    model_file = os.path.join(AE_FOLDER, f"dense_autoencoder_complete_latent_{r}.pth")

    print(f"\nDimension latente r = {r}")

    # Vérification du fichier
    if not os.path.exists(model_file):

        print(f"  Modèle absent : {model_file}")
        ae_errors.append(np.nan)

        continue


    # Chargement du modèle
    model = torch.load(model_file, map_location="cpu", weights_only=False)
    model.eval()

    # Reconstruction des snapshots
    with torch.no_grad():
        X_ae_torch = model(X_torch)

    # Conversion numpy
    X_ae = X_ae_torch.numpy().T
    
    if r in gif_dimensions:
        create_combined_gif(x, tsteps[3::4], X_test, X_ae, r)

    x_ae = X_ae[:, TARGET_INDEX // 4]

    # Calcul erreur
    error = reconstruction_error(x_ref, x_ae)
    ae_errors.append(error)
    if r in gif_dimensions:
        ae_profiles[r] = x_ae

    print(f"  erreur AE = {error:.8e}")

# Profils du snapshot testé
for r, x_pod in pod_profiles.items():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, x_ref, color="black", linewidth=2, label="Solution exacte")
    pod_error = reconstruction_error(x_ref, x_pod)
    ax.plot(x, x_pod, color="blue", linestyle="--",
            label=f"POD (r={r}), erreur relative = {pod_error:.2e}")
    if r in ae_profiles:
        x_ae = ae_profiles[r]
        ae_error = reconstruction_error(x_ref, x_ae)
        ax.plot(x, x_ae, color="red", linestyle="-.",
                label=f"Autoencodeur (r={r}), erreur relative = {ae_error:.2e}")
    ax.set(xlabel="Coordonnée spatiale x", ylabel="Amplitude u(x, t)",
           title=f"Snapshot 400 à t = {target_time:.4f}")
    ax.legend(loc="best", fontsize="small")
    fig.savefig(os.path.join(FIGURES_FOLDER, f"snapshot_400_rank_{r}.pdf"),
                bbox_inches="tight")
    plt.close(fig)

# Sauvegarde des résultats numériques
results = np.column_stack((dimensions, pod_errors, ae_errors))

np.savetxt(os.path.join(OUTPUT_FOLDER, "snapshot_400_pod_vs_ae_errors.csv"), results, delimiter=",", header="dimension,POD,AE", comments="")

print("\n")
print("Résultats sauvegardés dans :")
print(os.path.join(OUTPUT_FOLDER, "snapshot_400_pod_vs_ae_errors.csv"))

# Affichage du tableau
print("\n")
print("================================================")
print("COMPARAISON")
print("================================================")

print(f"{'Dim.':>6} "
    f"{'POD':>15} "
    f"{'AE':>15}")

for r, pod_error, ae_error in zip(dimensions, pod_errors,ae_errors):
    if np.isnan(ae_error):
        ae_string = "N/A"

    else:
        ae_string = f"{ae_error:.8e}"

    print(f"{r:6d} "
        f"{pod_error:15.8e} "
        f"{ae_string:>15}")

# Figure comparative
plt.figure(figsize=(9, 6))

# POD
plt.semilogy(dimensions, pod_errors, color="blue", linestyle="--", marker="o", linewidth=2, label="POD")

# Autoencoder
plt.semilogy(dimensions, ae_errors, marker="s", linewidth=2, label="Autoencoder")

plt.xlabel("Dimension réduite")
plt.ylabel("Erreur relative de reconstruction")
plt.title("Erreur de reconstruction du snapshot 400")
plt.xticks(dimensions)
plt.grid(True,which="both", linestyle="--", linewidth=0.5)
plt.legend()
plt.tight_layout()

# Sauvegarde de la figure
figure_file = os.path.join(FIGURES_FOLDER, "snapshot_400_pod_vs_ae_error.pdf")
plt.savefig(figure_file, format="pdf")

# Également en PNG
plt.savefig(os.path.join(FIGURES_FOLDER, "snapshot_400_pod_vs_ae_error.png"), dpi=300)
plt.close()

print("\n")
print("================================================")
print("TERMINÉ")
print("================================================")

print(f"Figure : {figure_file}")


