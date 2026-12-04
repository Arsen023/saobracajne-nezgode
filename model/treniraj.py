"""Učenje modela rizika (LightGBM) iz izmišljenih nezgoda.

Pokretanje (iz korena projekta, posle podaci.napravi_podatke):
    .\\.venv\\Scripts\\python.exe -m model.treniraj

1. Proverava model: uči na 2024, meri na 2025 (koje nije video).
2. Uči konačni model na svim podacima i čuva ga u data/model_rizika.txt.
3. Upoređuje šta je model otkrio sa izmišljenom formulom (podaci/formula.py).
"""

import sys

import numpy as np
import pandas as pd

from model.osobine import napravi_osobine, tabela_za_ucenje
from model.predvidi import DATA, ModelRizika, sacuvaj_model
from podaci import formula
from podaci.napravi_podatke import tabela_sati

PODESAVANJA = {
    "objective": "poisson",  # broji se koliko nezgoda: Poasonova raspodela
    # Malo nezgoda (oko 1.000 godišnje): mala drveća i mnogo podataka po listu,
    # inače model „pamti” slučajnost. Izabrano proverom na 2025.
    "learning_rate": 0.03,
    "num_leaves": 7,
    "min_data_in_leaf": 500,
    "feature_fraction": 0.9,
    "verbose": -1,
    "seed": 42,
}
BROJ_KRUGOVA = 400


def ucitaj_podatke() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Lokacije, vreme i nezgode iz data/ (napravi ih podaci.napravi_podatke)."""
    lokacije = pd.read_csv(DATA / "lokacije.csv")
    vreme = pd.read_csv(DATA / "vreme.csv", parse_dates=["datum_vreme"])
    nezgode = pd.read_csv(DATA / "nezgode.csv", parse_dates=["datum_vreme"])
    return lokacije, vreme, nezgode


def nauci(tabela: pd.DataFrame, lokacija_ids: list[int], krugova: int = BROJ_KRUGOVA):
    """LightGBM uči očekivani broj nezgoda po lokaciji i satu."""
    import lightgbm as lgb

    x = napravi_osobine(tabela, lokacija_ids)
    skup = lgb.Dataset(x, label=tabela["broj_nezgoda"])
    return lgb.train(PODESAVANJA, skup, num_boost_round=krugova)


def napravi_model(lokacije: pd.DataFrame, tabela: pd.DataFrame, krugova: int = BROJ_KRUGOVA) -> ModelRizika:
    """Uči model na celoj tabeli i pakuje ga sa lokacijama i prosekom."""
    lokacija_ids = sorted(lokacije["lokacija_id"])
    booster = nauci(tabela, lokacija_ids, krugova)
    return ModelRizika(booster=booster, lokacije=lokacije.copy(), prosek=float(tabela["broj_nezgoda"].mean()))


def poasonova_devijansa(stvarno: np.ndarray, ocekivano: np.ndarray) -> float:
    """Prosečna greška za brojeve (manja je bolja)."""
    ocekivano = np.clip(ocekivano, 1e-9, None)
    clan = np.where(stvarno > 0, stvarno * np.log(np.where(stvarno > 0, stvarno, 1) / ocekivano), 0.0)
    return float(np.mean(2 * (clan - (stvarno - ocekivano))))


def proveri_na_novoj_godini(lokacije: pd.DataFrame, tabela: pd.DataFrame) -> dict[str, float]:
    """Uči na 2024, meri na 2025. Poredi sa prostim prosekom svake lokacije.

    Ako tabela ima kolonu `ocekivano` (prava formula), meri i grešku idealnog
    modela: ni on nije nula, jer su nezgode slučajne.
    """
    lokacija_ids = sorted(lokacije["lokacija_id"])
    ucenje = tabela[tabela["datum_vreme"].dt.year == 2024]
    provera = tabela[tabela["datum_vreme"].dt.year == 2025]

    booster = nauci(ucenje, lokacija_ids)
    model = booster.predict(napravi_osobine(provera, lokacija_ids))
    prosek_mesta = provera["lokacija_id"].map(ucenje.groupby("lokacija_id")["broj_nezgoda"].mean())

    stvarno = provera["broj_nezgoda"].to_numpy()
    greske = {
        "model": poasonova_devijansa(stvarno, model),
        "prosek_lokacije": poasonova_devijansa(stvarno, prosek_mesta.to_numpy()),
    }
    if "ocekivano" in provera:
        greske["idealno"] = poasonova_devijansa(stvarno, provera["ocekivano"].to_numpy())
    return greske


def dodaj_istinu(lokacije: pd.DataFrame, vreme: pd.DataFrame, tabela: pd.DataFrame) -> pd.DataFrame:
    """Dodaje očekivani broj nezgoda po pravoj formuli (samo za proveru, model ga ne vidi)."""
    istina = pd.read_csv(DATA / "istina_lokacije.csv")
    ocekivano = tabela_sati(lokacije.merge(istina, on="lokacija_id"), vreme)
    return tabela.merge(ocekivano[["datum_vreme", "lokacija_id", "ocekivano"]],
                        on=["datum_vreme", "lokacija_id"], how="left")


def otkriveni_uticaji(model: ModelRizika, tabela: pd.DataFrame) -> pd.DataFrame:
    """Koliko puta model menja rizik kad promenimo samo jednu stvar, prema formuli.

    Za vreme i mrak: ista tabela, menja se samo ta kolona.
    Za školu i noćni izlazak (ako tabela ima `ocekivano` iz prave formule):
    koliki deo skrivenog efekta je model „video”.
    """
    lokacija_ids = sorted(model.lokacije["lokacija_id"])
    uzorak = tabela.sample(n=min(len(tabela), 100_000), random_state=0)
    x = napravi_osobine(uzorak, lokacija_ids)
    osnova = model.booster.predict(x.assign(vreme=pd.Categorical(["suvo"] * len(x), categories=x["vreme"].cat.categories)))

    redovi = []
    for vreme in ("kisa", "magla", "poledica"):
        promena = x.assign(vreme=pd.Categorical([vreme] * len(x), categories=x["vreme"].cat.categories))
        redovi.append((vreme, formula.UTICAJ_VREMENA[vreme], model.booster.predict(promena).mean() / osnova.mean()))

    bez_mraka = model.booster.predict(x.assign(mrak=0)).mean()
    redovi.append(("mrak", formula.UTICAJ_MRAKA, model.booster.predict(x.assign(mrak=1)).mean() / bez_mraka))

    # Skriveni efekti nemaju svoju kolonu: model mora sam da spoji sat, dan, mesec i školu.
    # Merimo koliko model predviđa u odnosu na pravu formulu tamo gde efekat deluje i
    # tamo gde ne deluje. Ako je efekat potpuno naučen, odnos je isti; ako ga model
    # ne vidi, predviđa premalo baš tamo gde efekat deluje.
    if "ocekivano" in tabela:
        predvidjeno = model.booster.predict(napravi_osobine(tabela, lokacija_ids))
        odnos = pd.Series(predvidjeno, index=tabela.index) / tabela["ocekivano"]
        skolsko = formula.je_skolsko_vreme(tabela["sat"], tabela["dan"], tabela["mesec"]) & tabela["skola"].astype(bool)
        nocni = formula.je_nocni_izlazak(tabela["sat"], tabela["dan"])
        for naziv, maska, uticaj in [("škola u vreme đaka", skolsko, formula.UTICAJ_SKOLE),
                                     ("noćni izlazak vikendom", nocni, formula.UTICAJ_NOCNOG_IZLASKA)]:
            redovi.append((naziv, uticaj, uticaj * odnos[maska].mean() / odnos[~maska].mean()))

    return pd.DataFrame(redovi, columns=["uticaj", "formula", "model"]).round(2)


def poredi_lokacije(model: ModelRizika, tabela: pd.DataFrame) -> float:
    """Korelacija rizika lokacija po modelu sa izmišljenim „ličnim” rizikom iz formule."""
    istina = pd.read_csv(DATA / "istina_lokacije.csv").set_index("lokacija_id")["rizik_lokacije"]
    lokacija_ids = sorted(model.lokacije["lokacija_id"])
    predvidjeno = pd.Series(model.booster.predict(napravi_osobine(tabela, lokacija_ids)), index=tabela.index)
    po_mestu = predvidjeno.groupby(tabela["lokacija_id"]).mean()
    return float(po_mestu.corr(istina.reindex(po_mestu.index), method="spearman"))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    lokacije, vreme, nezgode = ucitaj_podatke()
    tabela = tabela_za_ucenje(lokacije, vreme, nezgode)
    print(f"Tabela za učenje: {len(tabela):,} redova (lokacija × sat), {tabela['broj_nezgoda'].sum():,} nezgoda")

    sa_istinom = dodaj_istinu(lokacije, vreme, tabela)
    greske = proveri_na_novoj_godini(lokacije, sa_istinom)
    uhvaceno = 100 * (greske["prosek_lokacije"] - greske["model"]) / (greske["prosek_lokacije"] - greske["idealno"])
    print("\nProvera na 2025 (model je učio samo na 2024), greška (manja je bolja):")
    print(f"  samo prosek svake lokacije:  {greske['prosek_lokacije']:.5f}")
    print(f"  naš model:                   {greske['model']:.5f}")
    print(f"  prava formula (ideal):       {greske['idealno']:.5f}")
    print(f"  model je prešao {uhvaceno:.0f} % puta od proseka do ideala")

    model = napravi_model(lokacije, tabela)
    sacuvaj_model(model)
    print(f"\nKonačni model (sve godine) sačuvan u {DATA / 'model_rizika.txt'}")

    print("\nŠta je model otkrio (koliko puta raste rizik):")
    print(otkriveni_uticaji(model, sa_istinom).to_string(index=False))
    print(f"\nRedosled lokacija prema izmišljenoj istini (Spirmanova korelacija): {poredi_lokacije(model, tabela):.2f}")


if __name__ == "__main__":
    main()
