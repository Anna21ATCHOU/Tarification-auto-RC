"""Ajustement des deux modèles sur le train (paramètres retenus dans les notebooks 02 et 03)."""
from sklearn.linear_model import GammaRegressor
from sklearn.pipeline import Pipeline

from src.features import construire_preparation, modele_frequence

ALPHA_COUT = 1.0   # choisi par validation croisée dans le notebook 03


def ajuster_modeles(train, alpha_cout=ALPHA_COUT):
    """Retourne (modèle de fréquence, modèle de coût moyen), ajustés sur le train uniquement."""
    freq = modele_frequence()
    freq.fit(train, train["ClaimNb"] / train["Exposure"],
             poisson__sample_weight=train["Exposure"])

    sin = train[train["ClaimNb"] > 0]
    cout = Pipeline([
        ("preparation", construire_preparation()),
        ("gamma", GammaRegressor(alpha=alpha_cout, solver="newton-cholesky", max_iter=300)),
    ])
    cout.fit(sin, sin["ClaimAmountCap"] / sin["ClaimNb"], gamma__sample_weight=sin["ClaimNb"])
    return freq, cout
