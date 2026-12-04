"""
Comparaison du modèle maison et de scikit learn sur le jeu de test
FRITSCHY Mathéo
"""

import numpy as np
from sklearn.linear_model import LogisticRegression


from preparation import X_train_std, y_train, X_test_std, y_test
from modele import entrainer, calculer_scores, softmax

# Réglages issus de validation.py et validation_sklearn.py) :

PAS = 50              # pas de la descente de gradient (cours 1, Définition 2.1)
NB_ITERATIONS = 1000
C = 10               # sklearn : C = 1/λ, régularisation ridge (cours 3, 4.1). C grand = régularisation faible

# Modèle maison
W, b, _ = entrainer(X_train_std, y_train, pas=PAS, nb_iterations=NB_ITERATIONS, afficher=False)
scores_maison = calculer_scores(X_test_std, W, b)
proba_maison = softmax(scores_maison)
pred_maison = proba_maison.argmax(axis=1)

# Modèle scikit learn
modele_sk = LogisticRegression(C=C, max_iter=1000)
modele_sk.fit(X_train_std, y_train)
proba_sk = modele_sk.predict_proba(X_test_std)
pred_sk = modele_sk.predict(X_test_std)

# Dimensions des différentes prédictions
#print("Dimensions :", proba_maison.shape, pred_maison.shape, pred_sk.shape)

nb_desaccords = (pred_maison != pred_sk).sum()
print("Nombre d'images où les deux modèles diffèrent :", nb_desaccords)

# EXACTITUDE (taux de bonnes prédictions = nombre d'images bien classées / nombre total d'images)
# (pred == y_test) donne un tableau de True/False de forme (360,) ;
# "Score" du TD 5 (exercice 2, question 6)
exactitude_maison = (pred_maison == y_test).mean()  # tableaux de True/False de forme (360,)
exactitude_sk = (pred_sk == y_test).mean()
print(f"Exactitude maison  : {exactitude_maison:.2%} ({(pred_maison == y_test).sum()} / {len(y_test)} images)")
print(f"Exactitude sklearn : {exactitude_sk:.2%} ({(pred_sk == y_test).sum()} / {len(y_test)} images)")
# 1 image = 1/360 = 0,28 point de pourcentage.

# MATRICE DE CONFUSION (hors cours mais bon repère visuel pour le poster)
# M[i, j], diagonales = bonnes réponses, hors diagonales = erreurs

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def matrice_confusion(vrai, pred, nb_classes=10):
    M = np.zeros((nb_classes, nb_classes), dtype=int)  # tableau 10x10 rempli de 0
    for v, p in zip(vrai, pred):                        # zip parcourt les deux tableaux en parallèle : (vrai, prédit) image par image
        M[v, p] += 1                                    # une image de plus dans la case (ligne = vrai, colonne = prédit)
    return M


M_maison = matrice_confusion(y_test, pred_maison)
M_sk = matrice_confusion(y_test, pred_sk)
print("\nMatrice de confusion maison (lignes = vrai, colonnes = prédit) :\n", M_maison)
print("\nMatrice de confusion sklearn :\n", M_sk)

# Vérifications :
# - notre matrice « à la main » doit être identique à celle calculée par sklearn ;
# - trace (somme de la diagonale) / somme totale = bonnes réponses / total = exactitude.
print("\nIdentique à sklearn :", np.array_equal(M_maison, confusion_matrix(y_test, pred_maison)))
print("Exactitude retrouvée avec la matrice :", np.trace(M_maison) / M_maison.sum())

# Liste des erreurs (cases hors diagonale non nulles), plus lisible que la matrice entière
for nom, M in [("maison", M_maison), ("sklearn", M_sk)]:
    print(f"\nErreurs du modèle {nom} :")
    for i in range(10):
        for j in range(10):
            if i != j and M[i, j] > 0:
                print(f"  vrai {i} prédit {j} : {M[i, j]} image(s)")

# Affichage des deux matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay(M_maison).plot(ax=axes[0], colorbar=False, cmap="Greens")
axes[0].set_title("Modèle maison")
ConfusionMatrixDisplay(M_sk).plot(ax=axes[1], colorbar=True, cmap="Purples")
axes[1].set_title("scikit-learn")
for ax in axes:
    ax.set_xlabel("Chiffre prédit")
    ax.set_ylabel("Vrai chiffre")
plt.tight_layout()
plt.savefig("matrices_confusion.png", dpi=150)  # image réutilisable sur le poster
#plt.show()


# SCORES PAR CHIFFRE (hors cours : précision et rappel, lus dans la matrice)
# précision et "rappel"
from sklearn.metrics import precision_score, recall_score


def scores_par_chiffre(M):
    bonnes = np.diag(M)
    nb_predits = M.sum(axis=0)     # somme de chaque colonne = nb d'images prédites c
    nb_vrais = M.sum(axis=1)       # somme de chaque ligne = nb de vrais c
    return bonnes / nb_predits, bonnes / nb_vrais


precision_m, rappel_m = scores_par_chiffre(M_maison)
precision_s, rappel_s = scores_par_chiffre(M_sk)
print("\nChiffre | précision maison | rappel maison | précision sklearn | rappel sklearn")
for c in range(10):
    print(f"   {c}    |      {precision_m[c]:.1%}      |    {rappel_m[c]:.1%}     |      {precision_s[c]:.1%}       |    {rappel_s[c]:.1%}")

# Vérification avec les fonctions de sklearn
print("Précisions identiques à sklearn :", end=" ")
if np.allclose(precision_m, precision_score(y_test, pred_maison, average=None)):
    print("Oui")
else:
    print("Non")

print("Rappels identiques à sklearn :", end=" ")
if np.allclose(rappel_m, recall_score(y_test, pred_maison, average=None)):
    print("Oui")
else:
    print("Non")


# AFFICHER LES ERREURS du modèle maison, avec les probabilités
# Pixels NON standardisés (X_test, valeurs 0 à 16) pour l'affichage

from preparation import X_test

erreurs = np.where(pred_maison != y_test)[0]   # renvoie les indices des images mal classées
print("\nNombre d'erreurs du modèle maison :", len(erreurs))

fig, axes = plt.subplots(2, 8, figsize=(16, 4.8))
for ax, i in zip(axes.flat, erreurs):
    ax.imshow(X_test[i].reshape(8, 8), cmap="gray", vmin=0, vmax=16)   # grille 8x8
    v, p = y_test[i], pred_maison[i]
    ax.set_title(f"vrai {v} -> prédit {p}\nP({v})={proba_maison[i, v]:.0%}  P({p})={proba_maison[i, p]:.0%}", fontsize=9)
    ax.axis("off")
for ax in list(axes.flat)[len(erreurs):]:   # cases vides s'il y a moins de 16 erreurs
    ax.axis("off")
plt.tight_layout()
plt.savefig("erreurs_maison.png", dpi=120)
plt.show()

# Images sur lesquelles les deux modèles ne sont pas d'accord
for i in np.where(pred_maison != pred_sk)[0]:
    print(f"Image {i} : vrai {y_test[i]}, maison {pred_maison[i]}, sklearn {pred_sk[i]}, "
          f"proba maison max = {proba_maison[i].max():.0%}")

# INTERPRÉTATION DES COEFFICIENTS APPRIS
# W a la forme (64, 10) : la colonne c contient le poids de chaque pixel dans le score du chiffre c
# rouge = le pixel pousse vers c, bleu = il éloigne de c.

from preparation import X_train

coef_sk = modele_sk.coef_                                   # (10, 64)
lim = max(np.abs(W).max(), np.abs(coef_sk).max())           # même échelle de couleurs pour les 2 modèles

fig, axes = plt.subplots(2, 10, figsize=(16, 4))
for c in range(10):
    for ligne, (poids, nom) in enumerate([(W[:, c], "maison"), (coef_sk[c], "sklearn")]):
        ax = axes[ligne, c]
        im = ax.imshow(poids.reshape(8, 8), cmap="RdBu_r", vmin=-lim, vmax=lim)  # 0 = blanc
        ax.set_title(f"{nom} : {c}", fontsize=9)
        ax.axis("off")
fig.colorbar(im, ax=axes, shrink=0.8, label="poids")
plt.savefig("coefficients.png", dpi=120)
plt.show()

pixels_constants = X_train.std(axis=0) == 0
print("\nPixels constants :", pixels_constants.sum(), "| poids maximal sur ces pixels :", np.abs(W[pixels_constants]).max())
print("Somme des poids d'un pixel sur les 10 chiffres (max) :", np.abs(W.sum(axis=1)).max())
print("Poids le plus fort en valeur absolue : maison", np.abs(W).max().round(2), "| sklearn", np.abs(coef_sk).max().round(2))