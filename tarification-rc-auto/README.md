# Tarification RC auto : estimation de la prime pure

Estimation du coût annuel attendu des sinistres en responsabilité civile automobile,
sur le portefeuille French Motor Third-Party Liability (OpenML 41214 et 41215).

**Statut : en cours** (étape 1, contrôle des données).

## Démarche

Prime pure annuelle = fréquence annuelle x coût moyen d'un sinistre

- [ ] Chargement, fusion et contrôle des données
- [ ] Analyse exploratoire
- [ ] Modèle de fréquence (GLM Poisson)
- [ ] Modèle de coût moyen (GLM Gamma)
- [ ] Prime pure
- [ ] Validation sur des contrats mis de côté
- [ ] Extensions (Tweedie, gradient boosting)

## Structure

    data/            données locales (non versionnées)
    notebooks/       exploration et graphiques
    scripts/         étapes exécutables
    src/             fonctions réutilisables
    reports/figures/ graphiques exportés

## Installation

    python -m venv .venv
    source .venv/bin/activate      # Windows : .venv\Scripts\activate
    pip install -r requirements.txt
    python -m scripts.01_controle_donnees

Le premier lancement télécharge les données depuis OpenML.
