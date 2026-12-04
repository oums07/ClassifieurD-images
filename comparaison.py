import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, precision_score, recall_score

from preparation import X_train, X_train_std, y_train, X_test, X_test_std, y_test
from modele import entrainer, calculer_scores, softmax

# Réglages issus de validation.py et validation_sklearn.py
PAS = 1.5
NB_ITERATIONS = 750
C = 10

W, b, _ = entrainer(X_train_std, y_train, pas=PAS, nb_iterations=NB_ITERATIONS, afficher=False)
scores_maison = calculer_scores(X_test_std, W, b)
proba_maison = softmax(scores_maison)
pred_maison = proba_maison.argmax(axis=1)

modele_sk = LogisticRegression(C=C, max_iter=1000)
modele_sk.fit(X_train_std, y_train)
proba_sk = modele_sk.predict_proba(X_test_std)
pred_sk = modele_sk.predict(X_test_std)

#print("Dimensions :", proba_maison.shape, pred_maison.shape, pred_sk.shape)

nb_desaccords = (pred_maison != pred_sk).sum()
print("Nombre d'images où les deux modèles diffèrent :", nb_desaccords)

exactitude_maison = (pred_maison == y_test).mean()
exactitude_sk = (pred_sk == y_test).mean()
print(f"Exactitude maison  : {exactitude_maison:.2%} ({(pred_maison == y_test).sum()} / {len(y_test)} images)")
print(f"Exactitude sklearn : {exactitude_sk:.2%} ({(pred_sk == y_test).sum()} / {len(y_test)} images)")


def matrice_confusion(vrai, pred, nb_classes=10):
    M = np.zeros((nb_classes, nb_classes), dtype=int)
    for v, p in zip(vrai, pred):
        M[v, p] += 1
    return M


M_maison = matrice_confusion(y_test, pred_maison)
M_sk = matrice_confusion(y_test, pred_sk)
print("\nMatrice de confusion maison (lignes = vrai, colonnes = prédit) :\n", M_maison)
print("\nMatrice de confusion sklearn :\n", M_sk)


print("Exactitude retrouvée avec la matrice :", np.trace(M_maison) / M_maison.sum())

for nom, M in [("maison", M_maison), ("sklearn", M_sk)]:
    print(f"\nErreurs du modèle {nom} :")
    for i in range(10):
        for j in range(10):
            if i != j and M[i, j] > 0:
                print(f"  vrai {i} prédit {j} : {M[i, j]} image(s)")


fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay(M_maison).plot(ax=axes[0], colorbar=True, cmap="Blues")
axes[0].set_title("Modèle from scratch")
ConfusionMatrixDisplay(M_sk).plot(ax=axes[1], colorbar=True, cmap="Purples")
axes[1].set_title("scikit-learn")
for ax in axes:
    ax.set_xlabel("Chiffre prédit")
    ax.set_ylabel("Vrai chiffre")
plt.tight_layout()
plt.savefig("matrices_confusion.png", dpi=150)
#plt.show()


def scores_par_chiffre(M):
    bonnes = np.diag(M)
    nb_predits = M.sum(axis=0)
    nb_vrais = M.sum(axis=1)
    return bonnes / nb_predits, bonnes / nb_vrais


precision_m, rappel_m = scores_par_chiffre(M_maison)
precision_s, rappel_s = scores_par_chiffre(M_sk)
print("\nChiffre | précision maison | rappel maison | précision sklearn | rappel sklearn")
for c in range(10):
    print(f"   {c}    |      {precision_m[c]:.1%}      |    {rappel_m[c]:.1%}     |      {precision_s[c]:.1%}       |    {rappel_s[c]:.1%}")


if np.allclose(precision_m, precision_score(y_test, pred_maison, average=None)):
    print("\nPrécisions identiques à sklearn")
else:
    print("\nPrécisions différentes de sklearn")

if np.allclose(rappel_m, recall_score(y_test, pred_maison, average=None)):
    print("Rappels identiques à sklearn")
else:
    print("Rappels différents de sklearn")


erreurs = np.where(pred_maison != y_test)[0]
print("\nNombre d'erreurs du modèle maison :", len(erreurs))

fig, axes = plt.subplots(2, 8, figsize=(16, 4.8))
for ax, i in zip(axes.flat, erreurs):
    ax.imshow(X_test[i].reshape(8, 8), cmap="gray", vmin=0, vmax=16)
    v, p = y_test[i], pred_maison[i]
    ax.set_title(f"vrai {v} -> prédit {p}\nP({v})={proba_maison[i, v]:.0%}  P({p})={proba_maison[i, p]:.0%}", fontsize=9)
    ax.axis("off")
for ax in list(axes.flat)[len(erreurs):]:
    ax.axis("off")
plt.tight_layout()
plt.savefig("erreurs_maison.png", dpi=120)
plt.show()

for i in np.where(pred_maison != pred_sk)[0]:
    print(f"Image {i} : vrai {y_test[i]}, maison {pred_maison[i]}, sklearn {pred_sk[i]}, "
          f"proba maison max = {proba_maison[i].max():.0%}")


coef_sk = modele_sk.coef_
lim = max(np.abs(W).max(), np.abs(coef_sk).max())

fig, axes = plt.subplots(2, 10, figsize=(16, 4))
for c in range(10):
    for ligne, (poids, nom) in enumerate([(W[:, c], "maison"), (coef_sk[c], "sklearn")]):
        ax = axes[ligne, c]
        im = ax.imshow(poids.reshape(8, 8), cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(f"{nom} : {c}", fontsize=9)
        ax.axis("off")
fig.colorbar(im, ax=axes, shrink=0.8, label="poids")
plt.savefig("coefficients.png", dpi=120)
plt.show()

pixels_constants = X_train.std(axis=0) == 0
print("\nPixels constants :", pixels_constants.sum(), "| poids maximal sur ces pixels :", np.abs(W[pixels_constants]).max())
print("Somme des poids d'un pixel sur les 10 chiffres (max) :", np.abs(W.sum(axis=1)).max())
print("Poids le plus fort en valeur absolue : maison", np.abs(W).max().round(2), "| sklearn", np.abs(coef_sk).max().round(2))