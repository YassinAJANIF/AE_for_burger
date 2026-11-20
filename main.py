"""Génère les données, entraîne les autoencodeurs et compare les reconstructions."""

from pathlib import Path
import subprocess
import sys


def main():
    """Exécute les trois scripts depuis la racine du dépôt."""
    root = Path(__file__).resolve().parent
    steps = (
        ("generation.py", "Génération des snapshots"),
        ("ae.py", "Entraînement des autoencodeurs"),
        ("comparaison.py", "Comparaison POD et autoencodeurs"),
    )

    for index, (script, description) in enumerate(steps, start=1):
        print(f"[{index}/{len(steps)}] {description}", flush=True)
        result = subprocess.run([sys.executable, str(root / script)], cwd=root)
        if result.returncode:
            print(f"Échec de {script} (code {result.returncode}).", file=sys.stderr)
            return result.returncode

    return 0


if __name__ == "__main__":
    sys.exit(main())
