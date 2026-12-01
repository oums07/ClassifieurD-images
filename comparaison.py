"""
Comparaison du modèle maison et de scikit learn sur le jeu de test
FRITSCHY Mathéo
"""

import numpy as np
from sklearn.linear_model import LogisticRegression


from preparation import X_train_std, y_train, X_test_std, y_test
from modele import entrainer, calculer_scores, softmax

# Réglages issus de validation.py et validation_sklearn.py) :

PAS = 1              # pas de la descente de gradient (cours 1, Définition 2.1)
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
#print("Formes :", proba_maison.shape, pred_maison.shape, pred_sk.shape)

nb_desaccords = (pred_maison != pred_sk).sum()
print("Nombre d'images où les deux modèles diffèrent :", nb_desaccords)