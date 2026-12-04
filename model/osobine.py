"""Osobine (kolone) koje model rizika vidi, iste pri učenju i pri predviđanju."""

import numpy as np
import pandas as pd

from podaci.formula import VRSTE_VREMENA, je_mrak

KLASE_PUTA = ["trunk", "primary", "secondary", "tertiary", "ostalo"]

OSOBINE_LOKACIJE = ["lokacija_id", "klasa_puta", "broj_traka", "ogranicenje_brzine", "semafor", "skola"]
OSOBINE_VREMENA = ["sat", "dan", "mesec", "mrak", "vreme"]
KOLONE_OSOBINA = OSOBINE_LOKACIJE + OSOBINE_VREMENA


def napravi_osobine(tabela: pd.DataFrame, lokacija_ids: list[int]) -> pd.DataFrame:
    """Tabela samo sa kolonama koje model koristi, u tipovima koje LightGBM razume.

    Očekuje osobine lokacije i kolone: sat, dan, mesec, dan_u_godini, vreme.
    Model NE vidi izmišljenu formulu: samo ono što bi grad stvarno znao
    (gde, kada, kakvo je vreme i kakva je raskrsnica).
    """
    x = pd.DataFrame(index=tabela.index)
    x["lokacija_id"] = pd.Categorical(tabela["lokacija_id"], categories=lokacija_ids)
    x["klasa_puta"] = pd.Categorical(tabela["klasa_puta"].where(
        tabela["klasa_puta"].isin(KLASE_PUTA), "ostalo"), categories=KLASE_PUTA)
    x["broj_traka"] = tabela["broj_traka"].astype(int)
    x["ogranicenje_brzine"] = tabela["ogranicenje_brzine"].astype(int)
    x["semafor"] = tabela["semafor"].astype(int)
    x["skola"] = tabela["skola"].astype(int)
    x["sat"] = tabela["sat"].astype(int)
    x["dan"] = tabela["dan"].astype(int)
    x["mesec"] = tabela["mesec"].astype(int)
    x["mrak"] = np.asarray(je_mrak(tabela["dan_u_godini"], tabela["sat"]), dtype=int)
    x["vreme"] = pd.Categorical(tabela["vreme"], categories=list(VRSTE_VREMENA))
    return x[KOLONE_OSOBINA]


def tabela_za_ucenje(lokacije: pd.DataFrame, vreme: pd.DataFrame, nezgode: pd.DataFrame) -> pd.DataFrame:
    """Svaka lokacija × svaki sat, sa brojem nezgoda koje su se tada desile."""
    sati = vreme[["datum_vreme", "vreme"]].copy()
    sati["datum_vreme"] = pd.to_datetime(sati["datum_vreme"])
    sati["sat"] = sati["datum_vreme"].dt.hour
    sati["dan"] = sati["datum_vreme"].dt.day_of_week
    sati["mesec"] = sati["datum_vreme"].dt.month
    sati["dan_u_godini"] = sati["datum_vreme"].dt.day_of_year
    tabela = sati.merge(lokacije[OSOBINE_LOKACIJE], how="cross")

    nezgode = nezgode.assign(datum_vreme=pd.to_datetime(nezgode["datum_vreme"]).dt.floor("h"))
    broj = nezgode.groupby(["lokacija_id", "datum_vreme"]).size().rename("broj_nezgoda")
    tabela = tabela.merge(broj.reset_index(), on=["lokacija_id", "datum_vreme"], how="left")
    tabela["broj_nezgoda"] = tabela["broj_nezgoda"].fillna(0).astype(int)
    return tabela
