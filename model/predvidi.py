"""Predviđanje rizika za sve lokacije u datom satu, u dogovorenom formatu.

    from model.predvidi import predvidi_rizik
    rizici = predvidi_rizik(sat=8, dan=0, vreme="kisa")

Kolone: lokacija_id, naziv, lat, lon, rizik, faktori
(rizik = koliko puta je očekivani broj nezgoda veći od proseka svih lokacija i sati).
"""

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from model.osobine import KOLONE_OSOBINA, napravi_osobine
from podaci.formula import VRSTE_VREMENA, je_skolsko_vreme

DATA = Path(__file__).resolve().parent.parent / "data"
PUTANJA_MODELA = DATA / "model_rizika.txt"
PUTANJA_OPISA = DATA / "model_rizika.json"

KOLONE_RIZIKA = ["lokacija_id", "naziv", "lat", "lon", "rizik", "faktori"]
NAJMANJI_DOPRINOS = 0.05  # manji doprinosi (u log-razmeri) se ne pominju
NAJVISE_FAKTORA = 3

# Koje kolone modela čine jedan faktor koji opisujemo rečima.
GRUPE_FAKTORA = {
    "vreme": ["vreme"],
    "mrak": ["mrak"],
    "doba": ["sat", "dan", "mesec"],
    "skola": ["skola"],
    "semafor": ["semafor"],
    "brzina": ["ogranicenje_brzine"],
    "trake": ["broj_traka"],
    "klasa": ["klasa_puta"],
    "mesto": ["lokacija_id"],
}
OPIS_VREMENA = {"kisa": "kiša", "magla": "magla", "poledica": "poledica"}


@dataclass
class ModelRizika:
    """Naučeni LightGBM model i ono što treba uz njega za predviđanje."""

    booster: object  # lightgbm.Booster
    lokacije: pd.DataFrame  # lokacija_id, naziv, lat, lon i osobine lokacije
    prosek: float  # prosečan broj nezgoda po lokaciji i satu u podacima za učenje


def sacuvaj_model(model: ModelRizika, putanja: Path = PUTANJA_MODELA, opis: Path = PUTANJA_OPISA) -> None:
    """Čuva drveće modela (tekst) i opis (lokacije, prosek) u data/."""
    model.booster.save_model(str(putanja))
    podaci = {"prosek": model.prosek, "lokacije": model.lokacije.to_dict(orient="records")}
    opis.write_text(json.dumps(podaci, ensure_ascii=False, indent=1), encoding="utf-8")


def ucitaj_model(putanja: Path = PUTANJA_MODELA, opis: Path = PUTANJA_OPISA) -> ModelRizika:
    """Učitava sačuvani model. Ako ne postoji, kaže kako da se napravi."""
    import lightgbm as lgb

    if not Path(putanja).exists():
        raise FileNotFoundError(
            f"Nema modela u {putanja}. Pokreni: .\\.venv\\Scripts\\python.exe -m model.treniraj"
        )
    podaci = json.loads(Path(opis).read_text(encoding="utf-8"))
    return ModelRizika(
        booster=lgb.Booster(model_file=str(putanja)),
        lokacije=pd.DataFrame(podaci["lokacije"]),
        prosek=podaci["prosek"],
    )


_ucitan: ModelRizika | None = None


def _podrazumevani_model() -> ModelRizika:
    """Model iz data/, učitan samo jednom."""
    global _ucitan
    if _ucitan is None:
        _ucitan = ucitaj_model()
    return _ucitan


def tabela_trenutka(lokacije: pd.DataFrame, sat: int, dan: int, vreme: str, mesec: int) -> pd.DataFrame:
    """Sve lokacije u jednom satu (za mrak se uzima sredina meseca)."""
    if vreme not in VRSTE_VREMENA:
        raise ValueError(f"Nepoznato vreme {vreme!r}; dozvoljeno: {', '.join(VRSTE_VREMENA)}")
    if not 0 <= sat <= 23 or not 0 <= dan <= 6 or not 1 <= mesec <= 12:
        raise ValueError("sat mora biti 0-23, dan 0-6 (0 = ponedeljak), mesec 1-12")
    tabela = lokacije.copy()
    tabela["sat"] = sat
    tabela["dan"] = dan
    tabela["mesec"] = mesec
    tabela["dan_u_godini"] = date(2025, mesec, 15).timetuple().tm_yday
    tabela["vreme"] = vreme
    return tabela


def opisi_faktor(grupa: str, red: pd.Series) -> str | None:
    """Reči za jedan faktor koji povećava rizik; None ako ga ne treba pominjati."""
    sat, dan = int(red["sat"]), int(red["dan"])
    if grupa == "vreme":
        return OPIS_VREMENA.get(red["vreme"])
    if grupa == "mrak":
        return "mrak" if red["mrak"] else None
    if grupa == "doba":
        skolsko = bool(je_skolsko_vreme(pd.Series([sat]), pd.Series([dan]), pd.Series([red["mesec"]]))[0])
        if skolsko and red["skola"]:
            return "dolazak ili odlazak đaka iz škole"
        if (dan in (4, 5) and sat >= 22) or (dan in (5, 6) and sat < 2):
            return "noćni izlazak vikendom"
        if dan < 5 and 6 <= sat <= 9:
            return "jutarnji špic"
        if dan < 5 and 14 <= sat <= 17:
            return "popodnevni špic"
        return "gust saobraćaj u ovo doba"
    if grupa == "skola":
        return "blizina škole" if red["skola"] else None
    if grupa == "semafor":
        return "raskrsnica bez semafora" if not red["semafor"] else None
    if grupa == "brzina":
        return "veća dozvoljena brzina" if red["ogranicenje_brzine"] > 50 else None
    if grupa == "trake":
        return "širok put sa mnogo traka" if red["broj_traka"] > 2 else None
    if grupa == "klasa":
        return "prometna glavna ulica" if red["klasa_puta"] in ("trunk", "primary") else None
    if grupa == "mesto":
        return "mnogo nezgoda ranije na ovom mestu"
    return None


def faktori_iz_doprinosa(doprinosi: pd.DataFrame, osobine: pd.DataFrame) -> list[str]:
    """Za svaku lokaciju: najveći faktori koji povećavaju rizik, rečima i bez brojeva.

    `doprinosi` su SHAP vrednosti (LightGBM pred_contrib), po jedna kolona za svaku osobinu.
    """
    rezultat = []
    for i in range(len(osobine)):
        red = osobine.iloc[i]
        po_grupi = {g: doprinosi.iloc[i][kolone].sum() for g, kolone in GRUPE_FAKTORA.items()}
        reci = []
        for grupa, vrednost in sorted(po_grupi.items(), key=lambda par: -par[1]):
            if vrednost < NAJMANJI_DOPRINOS or len(reci) == NAJVISE_FAKTORA:
                break
            opis = opisi_faktor(grupa, red)
            if opis and opis not in reci:
                reci.append(opis)
        rezultat.append(", ".join(reci) if reci else "bez izraženih faktora rizika")
    return rezultat


def predvidi_rizik(sat: int, dan: int, vreme: str, mesec: int | None = None,
                   model: ModelRizika | None = None) -> pd.DataFrame:
    """Rizik za sve lokacije u datom satu, od najvećeg ka najmanjem.

    sat 0-23, dan 0-6 (0 = ponedeljak), vreme: suvo, kisa, magla ili poledica,
    mesec 1-12 (podrazumevano tekući mesec).
    """
    model = model or _podrazumevani_model()
    mesec = mesec or date.today().month
    tabela = tabela_trenutka(model.lokacije, sat, dan, vreme, mesec)
    lokacija_ids = sorted(model.lokacije["lokacija_id"])
    x = napravi_osobine(tabela, lokacija_ids)

    ocekivano = model.booster.predict(x)
    doprinosi = pd.DataFrame(model.booster.predict(x, pred_contrib=True)[:, :-1], columns=KOLONE_OSOBINA)

    rezultat = tabela[["lokacija_id", "naziv", "lat", "lon"]].copy()
    rezultat["rizik"] = np.round(ocekivano / model.prosek, 2)
    rezultat["faktori"] = faktori_iz_doprinosa(doprinosi, x.assign(skola=tabela["skola"].astype(bool)))
    return rezultat.sort_values("rizik", ascending=False).reset_index(drop=True)[KOLONE_RIZIKA]
