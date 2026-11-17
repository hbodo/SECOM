""" Chargement de données SECOM """
import pathlib

import pandas as pd

RACINE = pathlib.Path(__file__).parents[1]
DOSSIER_BRUT = RACINE / "data" / "raw"


def load_secom(dossier = None) :
    """ Charge les mesures, la cible et les horodatages 
    Retourne (X, y, horodatages) :
        X           : 1567 x 590 mesures de capteurs
        y           : 1 = echec de test, 0 = reussite
        horodatages : datetime, meme index que X 
    """

    # si un dossier est précisé
    dossier = DOSSIER_BRUT if dossier is None else pathlib.Path(dossier) 

    # chargement des données
    X = pd.read_csv(dossier / "secom.data", sep=r'\s+', header=None)
    etiquettes = pd.read_csv(dossier / "secom_labels.data", sep=" ", header=None)

    # si le nombre d'observations n'est pas cohérent entre les deux dataframes
    if len(X) != len(etiquettes) :
        raise ValueError(
            f"Nombre de lignes different : {len(X)} mesures, {len(etiquettes)} etiquettes"
        )

    # chargement de la cible avec mappage sur 0/1 et renommage de la colonne
    y = etiquettes[0].map({-1:0,1:1}).rename("echec")

    # si il y a des NaN dans y
    if y.isna().any() : 
        raise ValueError("Valeurs de cible inattendues (attendu -1 ou 1)")

    # chargement des horodatages avec conversion et renommage de la colonne
    horodatages = pd.to_datetime(etiquettes[1], dayfirst=True).rename("horodatage")

    return X,y,horodatages


def split(X,y,horodatages,seuil) :
    est_train = horodatages < seuil
    horodatages_train = horodatages[est_train ]
    X_train = X[est_train]
    y_train = y[est_train]
    horodatages_test = horodatages[~est_train]
    X_test = X[~est_train]
    y_test = y[~est_train]

    if len(X_test) + len(X_train) != len(X) :
        raise ValueError("Problème de split")

    return X_train, X_test, y_train, y_test, horodatages_train, horodatages_test 