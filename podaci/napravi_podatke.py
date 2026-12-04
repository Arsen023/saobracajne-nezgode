"""Pravi podatke za demo: prave raskrsnice i vreme, izmišljene nezgode.

Pokretanje (iz korena projekta):
    .\\.venv\\Scripts\\python.exe -m podaci.napravi_podatke

Izlaz u data/:
    lokacije.csv  raskrsnice sa osobinama (OpenStreetMap)
    vreme.csv     vreme po satu za 2024. i 2025. godinu (Open-Meteo)
    nezgode.csv   IZMIŠLJENE nezgode, nastale iz podaci/formula.py
    istina_lokacije.csv  izmišljeni rizik svake lokacije (samo za proveru modela)
"""

import sys

import numpy as np
import pandas as pd

from podaci import formula
from podaci.preuzimanje import DATA, nadji_raskrsnice, preuzmi_osm, preuzmi_vreme, tabela_vremena

SEME = 42  # isto seme = isti podaci pri svakom pokretanju

VRSTE_NEZGODA = ["sa materijalnom štetom", "sa povređenim licima", "sa poginulim licima"]
TIPOVI_NEZGODA = [
    "sudar vozila iz istog smera",
    "bočni sudar na raskrsnici",
    "sudar vozila iz suprotnih smerova",
    "naletanje na pešaka",
    "naletanje na biciklistu",
]


def dodaj_licni_faktor(lokacije: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Svaka lokacija dobija i nasumičnu „ličnost” (ono što podaci ne opisuju)."""
    lokacije = lokacije.copy()
    lokacije["licni_faktor"] = np.round(rng.lognormal(mean=0.0, sigma=0.25, size=len(lokacije)), 3)
    lokacije["rizik_lokacije"] = formula.rizik_lokacije(lokacije)
    return lokacije


def tabela_sati(lokacije: pd.DataFrame, vreme: pd.DataFrame) -> pd.DataFrame:
    """Svaka lokacija × svaki sat u godini, sa vremenom i očekivanim brojem nezgoda."""
    sati = vreme[["datum_vreme", "vreme"]].copy()
    sati["sat"] = sati["datum_vreme"].dt.hour
    sati["dan"] = sati["datum_vreme"].dt.day_of_week
    sati["mesec"] = sati["datum_vreme"].dt.month
    sati["dan_u_godini"] = sati["datum_vreme"].dt.day_of_year
    kolone = ["lokacija_id", "rizik_lokacije", "skola", "ogranicenje_brzine"]
    tabela = sati.merge(lokacije[kolone], how="cross")
    relativni = formula.relativni_rizik(tabela)
    godina = len(sati) / (365 * 24)
    stopa = formula.CILJ_NEZGODA_GODISNJE * godina / relativni.sum()
    tabela["ocekivano"] = stopa * relativni
    return tabela


def izmisli_nezgode(tabela: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Za svaki sat i lokaciju „baci kocku” (Poasonova raspodela) koliko je nezgoda."""
    broj = rng.poisson(tabela["ocekivano"].to_numpy())
    nezgode = tabela.loc[tabela.index.repeat(broj)].reset_index(drop=True)

    # Tačan minut unutar sata, da ne budu sve nezgode u pun sat.
    minuti = rng.integers(0, 60, size=len(nezgode))
    nezgode["datum_vreme"] = nezgode["datum_vreme"] + pd.to_timedelta(minuti, unit="min")

    # Teže posledice: veća brzina i mrak.
    tezina = np.where(nezgode["ogranicenje_brzine"] > 50, 1.8, 1.0)
    tezina = tezina * np.where(formula.je_mrak(nezgode["dan_u_godini"], nezgode["sat"]), 1.5, 1.0)
    p_povrede = np.clip(0.25 * tezina, 0, 0.8)
    p_smrt = np.clip(0.01 * tezina, 0, 0.1)
    slucaj = rng.random(len(nezgode))
    nezgode["vrsta"] = np.select(
        [slucaj < p_smrt, slucaj < p_smrt + p_povrede],
        [VRSTE_NEZGODA[2], VRSTE_NEZGODA[1]],
        VRSTE_NEZGODA[0],
    )
    pesak = nezgode["skola"] & formula.je_skolsko_vreme(nezgode["sat"], nezgode["dan"], nezgode["mesec"])
    nasumicni_tip = rng.choice(TIPOVI_NEZGODA, size=len(nezgode), p=[0.35, 0.3, 0.15, 0.12, 0.08])
    nezgode["tip"] = np.where(pesak & (rng.random(len(nezgode)) < 0.5), "naletanje na pešaka", nasumicni_tip)

    nezgode.insert(0, "nezgoda_id", range(1, len(nezgode) + 1))
    return nezgode[["nezgoda_id", "datum_vreme", "lokacija_id", "vreme", "vrsta", "tip"]]


def ispisi_proveru(lokacije: pd.DataFrame, vreme: pd.DataFrame, nezgode: pd.DataFrame) -> None:
    """Kratka provera da podaci imaju smisla."""
    print(f"\nLokacija: {len(lokacije)}, sati vremena: {len(vreme)}, nezgoda: {len(nezgode)}")

    print("\nNezgode na 1.000 sati po vrsti vremena (koliko puta više nego po suvom):")
    sati_po_vremenu = vreme["vreme"].value_counts() * len(lokacije)
    stopa = nezgode["vreme"].value_counts() / sati_po_vremenu * 1000
    for vrsta in formula.VRSTE_VREMENA:
        if vrsta in stopa and not np.isnan(stopa[vrsta]):
            print(f"  {vrsta:<9} {stopa[vrsta]:6.2f}   ({stopa[vrsta] / stopa['suvo']:.1f}×)"
                  f"   sati: {sati_po_vremenu.get(vrsta, 0) // len(lokacije)}")

    print("\nNajrizičnije lokacije (broj nezgoda):")
    po_lokaciji = nezgode["lokacija_id"].value_counts().rename("nezgoda")
    top = lokacije.set_index("lokacija_id").join(po_lokaciji).sort_values("nezgoda", ascending=False)
    for _, red in top.head(5).iterrows():
        print(f"  {red['nezgoda']:4.0f}  {red['naziv']}")

    print("\nVrste nezgoda:")
    for vrsta, broj in nezgode["vrsta"].value_counts().items():
        print(f"  {broj:4d}  {vrsta}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rng = np.random.default_rng(SEME)

    lokacije = nadji_raskrsnice(preuzmi_osm())
    lokacije = dodaj_licni_faktor(lokacije, rng)
    vreme = tabela_vremena(preuzmi_vreme())
    nezgode = izmisli_nezgode(tabela_sati(lokacije, vreme), rng)

    DATA.mkdir(exist_ok=True)
    # „Istina” (ličnost i rizik lokacije) ide u poseban fajl: model rizika
    # ne sme da je vidi, služi samo da proverimo šta je model otkrio.
    istina = ["licni_faktor", "rizik_lokacije"]
    lokacije.drop(columns=istina).to_csv(DATA / "lokacije.csv", index=False)
    lokacije[["lokacija_id", *istina]].to_csv(DATA / "istina_lokacije.csv", index=False)
    vreme.to_csv(DATA / "vreme.csv", index=False)
    nezgode.to_csv(DATA / "nezgode.csv", index=False)
    ispisi_proveru(lokacije, vreme, nezgode)
    print(f"\nSačuvano u {DATA}")


if __name__ == "__main__":
    main()
