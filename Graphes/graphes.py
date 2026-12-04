import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

dossier_graphes = Path(__file__).resolve().parent
sys.path.append(str(dossier_graphes.parent))

import validation
import validation_sklearn
from preparation import X_train_std, y_train, X_val_std, y_val
from modele import initialiser_parametres, calculer_scores, softmax, calculer_perte, calculer_gradients

TOUS_LES = 50
NB_VALEURS_C = 17


def pertes_au_fil_des_iterations(pas, nb_iterations_max):
    W, b = initialiser_parametres(nb_pixels=X_train_std.shape[1], nb_classes=10)
    iterations, pertes = [], []
    for iteration in range(1, nb_iterations_max + 1):
        probabilites = softmax(calculer_scores(X_train_std, W, b))
        gradient_W, gradient_b = calculer_gradients(X_train_std, probabilites, y_train)
        W = W - pas * gradient_W
        b = b - pas * gradient_b
        if iteration % TOUS_LES == 0:
            proba_val = softmax(calculer_scores(X_val_std, W, b))
            iterations.append(iteration)
            pertes.append(calculer_perte(proba_val, y_val))
    return iterations, pertes


plt.figure()
for pas in validation.pas_possibles:
    iterations, pertes = pertes_au_fil_des_iterations(pas, max(validation.iterations_possibles))
    plt.plot(iterations, pertes, label=f"pas = {pas}")
plt.ylim(0.09, 0.16)
plt.xlabel("Nombre d'itérations")
plt.ylabel("Perte de validation (entropie croisée)")
plt.title("Modèle maison : influence du pas et du nombre d'itérations")
plt.legend()
plt.tight_layout()
plt.savefig(dossier_graphes / "parametres_maison.png", dpi=150)

C_min, C_max = min(validation_sklearn.C_possibles), max(validation_sklearn.C_possibles)
C_testes = np.logspace(np.log10(C_min), np.log10(C_max), NB_VALEURS_C)
pertes_sk = []
for C in C_testes:
    modele = LogisticRegression(C=C, max_iter=1000).fit(X_train_std, y_train)
    pertes_sk.append(log_loss(y_val, modele.predict_proba(X_val_std)))

plt.figure()
plt.plot(C_testes, pertes_sk, marker="o", markersize=4)
plt.xscale("log")
plt.xlabel("C (échelle log) : C petit = régularisation forte")
plt.ylabel("Perte de validation (entropie croisée)")
plt.title("scikit-learn : influence de la régularisation C")
plt.tight_layout()
plt.savefig(dossier_graphes / "parametres_sklearn.png", dpi=150)

plt.show()
