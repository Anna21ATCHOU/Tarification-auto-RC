"""Préparation des variables et modèle de fréquence (identique au notebook 02)."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (FunctionTransformer, KBinsDiscretizer,
                                   OneHotEncoder, StandardScaler)


def plafonner_bm(x):
    return np.minimum(x, 150)


def construire_preparation():
    return ColumnTransformer([
        ("classes", KBinsDiscretizer(n_bins=10), ["VehAge", "DrivAge"]),
        ("categories", OneHotEncoder(handle_unknown="ignore"),
         ["VehBrand", "VehPower", "VehGas", "Region", "Area"]),
        ("bonus_malus", make_pipeline(FunctionTransformer(plafonner_bm), StandardScaler()), ["BonusMalus"]),
        ("densite", make_pipeline(FunctionTransformer(np.log), StandardScaler()), ["Density"]),
    ])


def noms_variables(prep):
    noms = []
    for var, bornes in zip(["VehAge", "DrivAge"], prep.named_transformers_["classes"].bin_edges_):
        noms += [f"{var} [{a:g} ; {b:g}[" for a, b in zip(bornes[:-1], bornes[1:])]
    noms += list(prep.named_transformers_["categories"].get_feature_names_out())
    noms += ["BonusMalus", "log(Density)"]
    return noms


def modele_frequence():
    return Pipeline([
        ("preparation", construire_preparation()),
        ("poisson", PoissonRegressor(alpha=1e-4, solver="newton-cholesky", max_iter=300)),
    ])
