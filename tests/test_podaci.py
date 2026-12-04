"""Testovi za podatke. Ne koriste internet: OSM i vreme su ovde izmišljeni."""

import numpy as np
import pandas as pd

from podaci import formula
from podaci.napravi_podatke import dodaj_licni_faktor, izmisli_nezgode, tabela_sati
from podaci.preuzimanje import nadji_raskrsnice, normalizuj_ime, tabela_vremena, vrsta_vremena


def test_normalizuj_ime_cirilica_i_latinica_isto():
    assert normalizuj_ime("Булевар ослобођења") == normalizuj_ime("Bulevar oslobođenja")
    assert normalizuj_ime("Футошка улица") == normalizuj_ime("Futoška")
    assert normalizuj_ime("Bulevar kralja Petra I") == "bulevar kralja petra i"


def lazni_osm():
    """Dve ulice koje se seku u čvoru 2, semafor na raskrsnici i škola blizu."""
    return {"elements": [
        {"type": "way", "id": 10, "nodes": [1, 2, 3],
         "tags": {"highway": "primary", "name": "Булевар ослобођења", "lanes": "6"}},
        {"type": "way", "id": 11, "nodes": [4, 2, 5],
         "tags": {"highway": "secondary", "name": "Футошка", "maxspeed": "60"}},
        {"type": "node", "id": 1, "lat": 45.250, "lon": 19.830},
        {"type": "node", "id": 2, "lat": 45.255, "lon": 19.835},
        {"type": "node", "id": 3, "lat": 45.260, "lon": 19.840},
        {"type": "node", "id": 4, "lat": 45.255, "lon": 19.820},
        {"type": "node", "id": 5, "lat": 45.255, "lon": 19.850},
        {"type": "node", "id": 2, "lat": 45.255, "lon": 19.835,
         "tags": {"highway": "traffic_signals"}},
        {"type": "way", "id": 20, "center": {"lat": 45.2560, "lon": 19.8360},
         "tags": {"amenity": "school", "name": "OŠ Primer"}},
    ]}


def test_nadji_raskrsnice_nalazi_zajednicku_tacku_i_osobine():
    lokacije = nadji_raskrsnice(lazni_osm(), [("Bulevar oslobođenja", "Futoška"), ("Futoška", "Nepostojeća")])
    assert len(lokacije) == 1
    red = lokacije.iloc[0]
    assert red["naziv"] == "Bulevar oslobođenja i Futoška"
    assert (red["lat"], red["lon"]) == (45.255, 19.835)
    assert red["klasa_puta"] == "primary"
    assert red["broj_traka"] == 6
    assert red["ogranicenje_brzine"] == 60
    assert bool(red["semafor"]) and bool(red["skola"])


def test_nadji_raskrsnice_preskace_isto_mesto_pod_drugim_imenom():
    osm = lazni_osm()
    # Jevrejska je nastavak Futoške: prolazi kroz istu raskrsnicu.
    osm["elements"].append({"type": "way", "id": 12, "nodes": [2, 6],
                            "tags": {"highway": "secondary", "name": "Јеврејска"}})
    osm["elements"].append({"type": "node", "id": 6, "lat": 45.255, "lon": 19.860})
    parovi = [("Bulevar oslobođenja", "Futoška"), ("Bulevar oslobođenja", "Jevrejska")]
    lokacije = nadji_raskrsnice(osm, parovi)
    assert list(lokacije["naziv"]) == ["Bulevar oslobođenja i Futoška"]


def test_vrsta_vremena_prednost_poledica_kisa_magla():
    tabela = pd.DataFrame({
        "temperatura": [10, 10, 10, -2],
        "padavine_mm": [0, 1.0, 0, 0.5],
        "kisa_mm": [0, 1.0, 0, 0],
        "sneg_cm": [0, 0, 0, 0.3],
        "vlaznost": [60, 99, 99, 99],
        "vetar_kmh": [5, 5, 5, 5],
    })
    assert list(vrsta_vremena(tabela)) == ["suvo", "kisa", "magla", "poledica"]


def lazne_lokacije():
    return pd.DataFrame({
        "lokacija_id": [1, 2],
        "naziv": ["A i B", "C i D"],
        "klasa_puta": ["primary", "tertiary"],
        "broj_traka": [4, 2],
        "ogranicenje_brzine": [60, 50],
        "semafor": [False, True],
        "skola": [True, False],
    })


def lazno_vreme(dana: int = 60):
    sati = pd.date_range("2025-01-01", periods=24 * dana, freq="h")
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "datum_vreme": sati,
        "vreme": rng.choice(formula.VRSTE_VREMENA, size=len(sati)),
    })


def test_rizik_lokacije_prati_osobine():
    lokacije = lazne_lokacije().assign(licni_faktor=1.0)
    rizik = formula.rizik_lokacije(lokacije)
    # primary (1.3) × 2 trake viška (1.4) × bez semafora (1.4) × preko 50 (1.3)
    assert rizik[0] == 1.3 * 1.4 * 1.4 * 1.3
    assert rizik[1] == 1.0


def test_tabela_sati_ukupno_ocekivano_srazmerno_periodu():
    rng = np.random.default_rng(1)
    lokacije = dodaj_licni_faktor(lazne_lokacije(), rng)
    tabela = tabela_sati(lokacije, lazno_vreme(dana=73))  # petina godine
    assert len(tabela) == 2 * 24 * 73
    assert abs(tabela["ocekivano"].sum() - formula.CILJ_NEZGODA_GODISNJE / 5) < 1e-6


def test_kisa_ima_vise_nezgoda_od_suvog():
    rng = np.random.default_rng(2)
    lokacije = dodaj_licni_faktor(lazne_lokacije(), rng)
    tabela = tabela_sati(lokacije, lazno_vreme(dana=365))
    nezgode = izmisli_nezgode(tabela, rng)
    sati = tabela["vreme"].value_counts()
    stopa = nezgode["vreme"].value_counts() / sati
    assert stopa["kisa"] > stopa["suvo"]
    assert stopa["poledica"] > stopa["kisa"]
    assert set(nezgode.columns) == {"nezgoda_id", "datum_vreme", "lokacija_id", "vreme", "vrsta", "tip"}


def test_isto_seme_isti_podaci():
    def napravi():
        rng = np.random.default_rng(42)
        lokacije = dodaj_licni_faktor(lazne_lokacije(), rng)
        return izmisli_nezgode(tabela_sati(lokacije, lazno_vreme()), rng)
    pd.testing.assert_frame_equal(napravi(), napravi())


def test_tabela_vremena_iz_open_meteo_odgovora():
    sirovo = {"hourly": {
        "time": ["2025-01-01T00:00", "2025-01-01T01:00"],
        "temperature_2m": [1.0, -1.0],
        "precipitation": [0.0, 0.4],
        "rain": [0.0, 0.0],
        "snowfall": [0.0, 0.2],
        "relative_humidity_2m": [80, 90],
        "wind_speed_10m": [12, 8],
    }}
    tabela = tabela_vremena(sirovo)
    assert list(tabela["vreme"]) == ["suvo", "poledica"]
