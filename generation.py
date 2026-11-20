import numpy as np

# Paramètres
Rnum = 1000.0

# Maillage spatial : 2048 points entre 0 et 1
x = np.linspace(0.0, 1.0, num=2048)

# 200 instants entre t = 0 et t = 2
ntsteps = 1000
tsteps = np.linspace(0.0, 2.0, num=ntsteps)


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
