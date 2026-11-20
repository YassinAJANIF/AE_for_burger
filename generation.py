import numpy as np

# Paramètres
PULSE_WIDTH = 2.0e-4  # Conservé pour compatibilité avec l'exemple d'impulsion
PULSE_SHIFT = 1.0e-1  # Conservé pour compatibilité avec l'exemple d'impulsion
SPEED = 1000.0        # Nombre de Reynolds de la solution exacte
FINAL_TIME = 2.0
N_TIME_SAMPLES = 1000
N_SPACE_SAMPLES = 2**12

Rnum = SPEED
x = np.linspace(0.0, 1.0, num=N_SPACE_SAMPLES)
tsteps = np.linspace(0.0, FINAL_TIME, num=N_TIME_SAMPLES)


# ------------------------------------------------------------------
# Solution exacte du problème de Burgers
# ------------------------------------------------------------------
def exact_solution(t):
    t0 = np.exp(Rnum / 8.0)

    return (x / (t + 1)) / (
        1.0
        + np.sqrt((t + 1) / t0)
        * np.exp(Rnum * (x * x) / (4.0 * t + 4))
    )


# ------------------------------------------------------------------
# Génération de la matrice des snapshots
# ------------------------------------------------------------------
snapshot_matrix = np.zeros((len(x), len(tsteps)))

for i, t in enumerate(tsteps):
    snapshot_matrix[:, i] = exact_solution(t)


# ------------------------------------------------------------------
# Sauvegarde
# ------------------------------------------------------------------
np.save("snapshot_matrix.npy", snapshot_matrix)

print("Matrice des snapshots générée.")
print("Taille :", snapshot_matrix.shape)
print("Fichier : snapshot_matrix.npy")
