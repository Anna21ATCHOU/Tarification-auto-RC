"""Étape 1 : contrôles avant toute correction."""
from src.data import fusionner, telecharger


def main():
    freq, sev = telecharger()
    df = fusionner(freq, sev)

    print(df.shape)
    print(df.isna().sum())
    print(df[["ClaimNb", "Exposure", "ClaimAmount"]].describe())
    print("Exposition > 1 an :", (df["Exposure"] > 1).sum())
    print("Sinistres déclarés sans montant :",
          ((df["ClaimNb"] > 0) & (df["ClaimAmount"] == 0)).sum())
    print("ClaimNb différent du nombre de montants :",
          (df["ClaimNb"] != df["NbMontants"]).sum())
    print("Fréquence annuelle :", df["ClaimNb"].sum() / df["Exposure"].sum())
    ids = freq["IDpol"].astype(int)
    print("Montants sans contrat associé :",
          (~sev["IDpol"].astype(int).isin(ids)).sum())
    print(df["ClaimAmount"].quantile([0.99, 0.999, 0.9999, 1]))


if __name__ == "__main__":
    main()
