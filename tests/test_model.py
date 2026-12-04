"""Testovi za model rizika. Rade na malim izmišljenim podacima, bez data/ i bez interneta."""

import re

import numpy as np
import pandas as pd
import pytest

from llm.pisac import KOLONE_RIZIKA as KOLONE_IZ_PISCA, proveri_rizike
from model.osobine import KOLONE_OSOBINA, napravi_osobine, tabela_za_ucenje
from model.predvidi import (KOLONE_RIZIKA, ModelRizika, faktori_iz_doprinosa, predvidi_rizik,
                            sacuvaj_model, ucitaj_model)
from model.treniraj import napravi_model, poasonova_devijansa
from podaci import formula
from podaci.napravi_podatke import dodaj_licni_faktor, izmisli_nezgode, tabela_sati


def lazne_lokacije() -> pd.DataFrame:
    return pd.DataFrame({
        "lokacija_id": [1, 2, 3],
        "naziv": ["A i B", "C i D", "E i F"],
        "lat": [45.25, 45.26, 45.27],
        "lon": [19.83, 19.84, 19.85],
        "klasa_puta": ["primary", "tertiary", "secondary"],
        "broj_traka": [6, 2, 4],
        "ogranicenje_brzine": [60, 40, 50],
        "semafor": [False, True, True],
        "skola": [True, False, False],
    })


def lazno_vreme(dana: int) -> pd.DataFrame:
    sati = pd.date_range("2025-01-01", periods=24 * dana, freq="h")
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "datum_vreme": sati,
        "vreme": rng.choice(formula.VRSTE_VREMENA, size=len(sati), p=[0.6, 0.2, 0.1, 0.1]),
    })


@pytest.fixture(scope="module")
def podaci():
    """Lokacije, vreme i nezgode iz iste formule kao pravi podaci, ali mnogo manje."""
    rng = np.random.default_rng(7)
    lokacije = lazne_lokacije()
    vreme = lazno_vreme(dana=365)
    nezgode = izmisli_nezgode(tabela_sati(dodaj_licni_faktor(lokacije, rng), vreme), rng)
    return lokacije, vreme, nezgode


@pytest.fixture(scope="module")
def model(podaci) -> ModelRizika:
    lokacije, vreme, nezgode = podaci
    return napravi_model(lokacije, tabela_za_ucenje(lokacije, vreme, nezgode), krugova=60)


def test_tabela_za_ucenje_broji_nezgode_po_satu(podaci):
    lokacije, vreme, nezgode = podaci
    tabela = tabela_za_ucenje(lokacije, vreme, nezgode)
    assert len(tabela) == len(lokacije) * len(vreme)
    assert tabela["broj_nezgoda"].sum() == len(nezgode)
    prva = nezgode.iloc[0]
    sat = prva["datum_vreme"].floor("h")
    red = tabela[(tabela["datum_vreme"] == sat) & (tabela["lokacija_id"] == prva["lokacija_id"])]
    assert red["broj_nezgoda"].item() >= 1


def test_napravi_osobine_kolone_i_mrak():
    tabela = lazne_lokacije().iloc[[0, 0]].assign(
        sat=[3, 12], dan=[0, 0], mesec=[6, 6], dan_u_godini=[170, 170], vreme=["suvo", "kisa"])
    x = napravi_osobine(tabela.reset_index(drop=True), [1, 2, 3])
    assert list(x.columns) == KOLONE_OSOBINA
    assert list(x["mrak"]) == [1, 0]  # 3 h noću je mrak, podne nije
    assert list(x["vreme"].cat.categories) == list(formula.VRSTE_VREMENA)


def test_poasonova_devijansa_tacno_je_bolje():
    stvarno = np.array([0, 1, 0, 2])
    assert poasonova_devijansa(stvarno, stvarno + 1e-9) < poasonova_devijansa(stvarno, np.full(4, 0.75))


def test_predvidi_rizik_dogovoreni_format(model):
    rizici = predvidi_rizik(sat=8, dan=0, vreme="kisa", mesec=11, model=model)
    assert list(rizici.columns) == KOLONE_RIZIKA == KOLONE_IZ_PISCA
    assert len(rizici) == 3
    assert list(rizici["rizik"]) == sorted(rizici["rizik"], reverse=True)
    pd.testing.assert_frame_equal(proveri_rizike(rizici).reset_index(drop=True), rizici)


def test_faktori_bez_brojeva(model):
    for sat, dan, vreme in [(8, 0, "kisa"), (23, 5, "magla"), (13, 2, "poledica"), (4, 6, "suvo")]:
        rizici = predvidi_rizik(sat=sat, dan=dan, vreme=vreme, mesec=1, model=model)
        for tekst in rizici["faktori"]:
            assert tekst and not re.search(r"\d", tekst)


def test_losije_vreme_i_spic_povecavaju_rizik(model):
    def ukupno(sat, vreme):
        return predvidi_rizik(sat=sat, dan=1, vreme=vreme, mesec=3, model=model)["rizik"].sum()
    assert ukupno(8, "poledica") > ukupno(8, "suvo")
    assert ukupno(8, "suvo") > ukupno(3, "suvo")


def test_predvidi_rizik_odbija_pogresan_ulaz(model):
    with pytest.raises(ValueError):
        predvidi_rizik(sat=8, dan=0, vreme="sneg", model=model)
    with pytest.raises(ValueError):
        predvidi_rizik(sat=24, dan=0, vreme="suvo", model=model)


def test_faktori_iz_doprinosa_biraju_najvece():
    osobine = pd.DataFrame({
        "lokacija_id": [1], "klasa_puta": ["primary"], "broj_traka": [6], "ogranicenje_brzine": [60],
        "semafor": [0], "skola": [0], "sat": [8], "dan": [0], "mesec": [3], "mrak": [0], "vreme": ["kisa"],
    })
    doprinosi = pd.DataFrame(np.zeros((1, len(KOLONE_OSOBINA))), columns=KOLONE_OSOBINA)
    doprinosi.loc[0, ["vreme", "sat", "semafor", "mrak"]] = [0.6, 0.4, 0.2, -0.3]
    assert faktori_iz_doprinosa(doprinosi, osobine) == ["kiša, jutarnji špic, raskrsnica bez semafora"]

    doprinosi.loc[0, :] = -0.1
    assert faktori_iz_doprinosa(doprinosi, osobine) == ["bez izraženih faktora rizika"]


def test_sacuvaj_i_ucitaj_daju_isto(model, tmp_path):
    sacuvaj_model(model, tmp_path / "m.txt", tmp_path / "m.json")
    ucitan = ucitaj_model(tmp_path / "m.txt", tmp_path / "m.json")
    pre = predvidi_rizik(sat=17, dan=4, vreme="magla", mesec=10, model=model)
    posle = predvidi_rizik(sat=17, dan=4, vreme="magla", mesec=10, model=ucitan)
    pd.testing.assert_frame_equal(pre, posle)


def test_ucitaj_model_bez_fajla_kaze_sta_da_se_pokrene(tmp_path):
    with pytest.raises(FileNotFoundError, match="model.treniraj"):
        ucitaj_model(tmp_path / "nema.txt", tmp_path / "nema.json")
