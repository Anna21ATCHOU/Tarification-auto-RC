"""Chargement et fusion des données French MTPL."""
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def telecharger():
    """Retourne les tables fréquence et sévérité (mises en cache dans data/)."""
    freq = fetch_openml(data_id=41214, as_frame=True, data_home=DATA_DIR).data
    sev = fetch_openml(data_id=41215, as_frame=True, data_home=DATA_DIR).data
    return freq, sev


def fusionner(freq, sev):
    """Une ligne par contrat, sans aucune correction des valeurs."""
    freq, sev = freq.copy(), sev.copy()
    freq["IDpol"] = freq["IDpol"].astype(int)
    sev["IDpol"] = sev["IDpol"].astype(int)

    sev_agg = sev.groupby("IDpol").agg(
        ClaimAmount=("ClaimAmount", "sum"),
        NbMontants=("ClaimAmount", "size"),
    )
    df = freq.set_index("IDpol").join(sev_agg, how="left")
    df[["ClaimAmount", "NbMontants"]] = df[["ClaimAmount", "NbMontants"]].fillna(0)

    for col in ["Area", "VehBrand", "VehGas", "Region"]:
        df[col] = df[col].astype(str).str.strip("'")
    return df
