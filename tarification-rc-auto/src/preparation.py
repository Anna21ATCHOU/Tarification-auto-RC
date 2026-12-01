"""Corrections, séparation train/test et écrêtement (décidés dans le notebook 01)."""
from sklearn.model_selection import train_test_split

from src.data import fusionner, telecharger

SEUIL = 100_000


def corriger(df):
    df = df.copy()
    sans_montant = (df["ClaimNb"] > 0) & (df["ClaimAmount"] == 0)
    df.loc[sans_montant, "ClaimNb"] = 0
    if 4158255 in df.index:  # 2 sinistres déclarés, 1 seul montant
        df.loc[4158255, "ClaimNb"] = 1
    df["ClaimNb"] = df["ClaimNb"].clip(upper=4)
    df["Exposure"] = df["Exposure"].clip(upper=1)
    return df


def preparer():
    """Retourne train, test et la majoration calculée sur le train."""
    df = corriger(fusionner(*telecharger()))
    train, test = train_test_split(df, test_size=0.25, random_state=42)
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["ClaimAmountCap"] = d["ClaimAmount"].clip(upper=SEUIL)
    majoration = train["ClaimAmount"].sum() / train["ClaimAmountCap"].sum()
    return train, test, majoration
