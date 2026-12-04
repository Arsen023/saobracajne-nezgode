"""Izmišljena „prava” formula rizika od nezgoda.

Podaci o nezgodama su izmišljeni: nastaju iz ove formule. Pošto znamo formulu,
kasnije možemo proveriti da li ju je model rizika (LightGBM + SHAP) otkrio.

Očekivani broj nezgoda na jednoj lokaciji u jednom satu je:

    osnovna_stopa × rizik_lokacije × saobracaj(sat, dan) × uticaj_vremena
                  × mrak × skola × nocni_izlazak

Vreme je jedno od: "suvo", "kisa", "magla", "poledica".
Dan u nedelji: 0 = ponedeljak ... 6 = nedelja.
"""

import numpy as np
import pandas as pd

VRSTE_VREMENA = ("suvo", "kisa", "magla", "poledica")

UTICAJ_VREMENA = {"suvo": 1.0, "kisa": 1.8, "magla": 2.2, "poledica": 3.0}
UTICAJ_MRAKA = 1.3
UTICAJ_BEZ_SEMAFORA = 1.4
UTICAJ_BRZINE_PREKO_50 = 1.3
UTICAJ_PO_TRACI = 0.2  # za svaku traku preko 2
UTICAJ_KLASE_PUTA = {"trunk": 1.4, "primary": 1.3, "secondary": 1.1, "tertiary": 1.0}
UTICAJ_OSTALIH_PUTEVA = 0.9
# Skriveni efekti: model ih nema direktno kao kolonu, mora sam da ih otkrije.
UTICAJ_SKOLE = 1.6  # radnim danima 7-8 h i 13-14 h, van letnjeg raspusta
UTICAJ_NOCNOG_IZLASKA = 1.5  # petak i subota od 22 do 2 h

CILJ_NEZGODA_GODISNJE = 1000  # ukupno za sve lokacije, u proseku po godini

# Relativna gustina saobraćaja po satu (0-23), 1.0 = najveća gužva.
SAOBRACAJ_RADNI_DAN = [
    0.10, 0.06, 0.05, 0.05, 0.10, 0.30, 0.70, 1.00, 0.95, 0.70, 0.65, 0.70,
    0.75, 0.75, 0.85, 1.00, 0.95, 0.80, 0.60, 0.45, 0.35, 0.30, 0.22, 0.15,
]
SAOBRACAJ_VIKEND = [
    0.20, 0.15, 0.10, 0.07, 0.06, 0.10, 0.20, 0.35, 0.50, 0.60, 0.70, 0.75,
    0.75, 0.70, 0.65, 0.65, 0.65, 0.65, 0.60, 0.55, 0.50, 0.45, 0.35, 0.28,
]


def rizik_lokacije(lokacije: pd.DataFrame) -> pd.Series:
    """Stalni deo rizika svake lokacije, iz njenih osobina.

    Očekuje kolone: klasa_puta, broj_traka, semafor, ogranicenje_brzine,
    licni_faktor (nasumična „ličnost” lokacije, oko 1.0).
    """
    klasa = lokacije["klasa_puta"].map(UTICAJ_KLASE_PUTA).fillna(UTICAJ_OSTALIH_PUTEVA)
    trake = 1 + UTICAJ_PO_TRACI * (lokacije["broj_traka"] - 2).clip(lower=0)
    semafor = np.where(lokacije["semafor"], 1.0, UTICAJ_BEZ_SEMAFORA)
    brzina = np.where(lokacije["ogranicenje_brzine"] > 50, UTICAJ_BRZINE_PREKO_50, 1.0)
    return klasa * trake * semafor * brzina * lokacije["licni_faktor"]


def saobracaj(sat: pd.Series, dan: pd.Series) -> np.ndarray:
    """Gustina saobraćaja za dati sat i dan u nedelji."""
    radni = np.array(SAOBRACAJ_RADNI_DAN)[sat]
    vikend = np.array(SAOBRACAJ_VIKEND)[sat]
    return np.where(dan >= 5, vikend, radni)


def je_mrak(dan_u_godini: pd.Series, sat: pd.Series) -> np.ndarray:
    """Približno: da li je u Novom Sadu mrak u tom satu (lokalno vreme)."""
    duzina_dana = 12 + 3.3 * np.sin(2 * np.pi * (dan_u_godini - 80) / 365)
    podne = 12.5  # sunce je najviše oko 12:30 po lokalnom vremenu
    izlazak = podne - duzina_dana / 2
    zalazak = podne + duzina_dana / 2
    return (sat < izlazak) | (sat >= zalazak)


def je_skolsko_vreme(sat: pd.Series, dan: pd.Series, mesec: pd.Series) -> np.ndarray:
    """Dolazak u školu i odlazak iz nje, radnim danima van letnjeg raspusta."""
    radni_dan = dan < 5
    nastava = ~mesec.isin([7, 8])
    satnica = sat.isin([7, 13])
    return radni_dan & nastava & satnica


def je_nocni_izlazak(sat: pd.Series, dan: pd.Series) -> np.ndarray:
    """Petak i subota uveče od 22 h, do 2 h posle ponoći."""
    vece = (dan.isin([4, 5])) & (sat >= 22)
    posle_ponoci = (dan.isin([5, 6])) & (sat < 2)
    return vece | posle_ponoci


def relativni_rizik(tabela: pd.DataFrame) -> np.ndarray:
    """Rizik za svaki red (lokacija × sat) bez osnovne stope.

    Očekuje kolone: rizik_lokacije, sat, dan, mesec, dan_u_godini, vreme, skola.
    """
    rizik = tabela["rizik_lokacije"].to_numpy()
    rizik = rizik * saobracaj(tabela["sat"].to_numpy(), tabela["dan"].to_numpy())
    rizik = rizik * tabela["vreme"].map(UTICAJ_VREMENA).to_numpy()
    rizik = rizik * np.where(je_mrak(tabela["dan_u_godini"], tabela["sat"]), UTICAJ_MRAKA, 1.0)
    skolsko = je_skolsko_vreme(tabela["sat"], tabela["dan"], tabela["mesec"]) & tabela["skola"]
    rizik = rizik * np.where(skolsko, UTICAJ_SKOLE, 1.0)
    rizik = rizik * np.where(je_nocni_izlazak(tabela["sat"], tabela["dan"]), UTICAJ_NOCNOG_IZLASKA, 1.0)
    return rizik
