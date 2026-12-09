"""Testovi za brojanje vozila preko linije. Bez videa i bez YOLO-a: samo okviri."""

import pytest

from vid.linija import Brojac, preseca_duz, strana, tacka_na_putu, vozila_na_sat

# Vodoravna linija preko puta, sleva nadesno, na visini 500 px (y raste nadole).
LINIJA = ((100, 500), (900, 500))


def okvir_oko(x: float, y_dno: float, sirina: float = 80, visina: float = 60):
    """Okvir vozila čija je tačka na putu (sredina donje ivice) u (x, y_dno)."""
    return (x - sirina / 2, y_dno - visina, x + sirina / 2, y_dno)


def provezi(brojac: Brojac, id_vozila: int, tacke: list[tuple[float, float]]) -> list:
    """Vozilo prolazi kroz date tačke, kadar po kadar; vraća šta je brojač rekao."""
    return [brojac.azuriraj(id_vozila, okvir_oko(x, y)) for x, y in tacke]


def test_tacka_na_putu_je_sredina_donje_ivice():
    assert tacka_na_putu((100, 200, 300, 400)) == (200, 400)


def test_strana_razlikuje_iznad_ispod_i_na_liniji():
    assert strana((500, 400), LINIJA) < 0  # iznad linije u kadru
    assert strana((500, 600), LINIJA) > 0  # ispod
    assert strana((500, 500), LINIJA) == 0


def test_preseca_samo_duz_a_ne_njen_produzetak():
    assert preseca_duz((500, 450), (500, 550), LINIJA)
    assert not preseca_duz((1200, 450), (1200, 550), LINIJA)  # desno od kraja linije
    assert not preseca_duz((500, 300), (500, 450), LINIJA)  # nije stiglo do linije


def test_vozilo_ka_kameri_se_broji_jednom():
    brojac = Brojac(LINIJA)
    rezultat = provezi(brojac, 1, [(500, 420), (500, 480), (500, 520), (500, 600)])
    assert rezultat == [None, None, "ka kameri", None]
    assert brojac.ukupno == {"ka kameri": 1, "od kamere": 0}


def test_vozilo_od_kamere_drugi_smer():
    brojac = Brojac(LINIJA)
    provezi(brojac, 7, [(300, 650), (300, 540), (300, 460)])
    assert brojac.ukupno == {"ka kameri": 0, "od kamere": 1}


def test_vozilo_koje_ne_predje_liniju_se_ne_broji():
    brojac = Brojac(LINIJA)
    provezi(brojac, 2, [(500, 300), (500, 400), (500, 490)])  # stalo pred linijom
    assert brojac.ukupno == {"ka kameri": 0, "od kamere": 0}


def test_vozilo_koje_se_vrati_preko_linije_ostaje_jedno():
    brojac = Brojac(LINIJA)
    provezi(brojac, 3, [(500, 450), (500, 550), (500, 450), (500, 550)])
    assert brojac.ukupno == {"ka kameri": 1, "od kamere": 0}


def test_drhtanje_na_samoj_liniji_ne_broji_dvaput():
    """Auto stoji na semaforu baš na liniji, a okvir malo skače gore-dole."""
    brojac = Brojac(LINIJA)
    provezi(brojac, 4, [(500, 470), (500, 500), (500, 499), (500, 501), (500, 500), (500, 530)])
    assert brojac.ukupno == {"ka kameri": 1, "od kamere": 0}


def test_vise_vozila_svako_za_sebe():
    brojac = Brojac(LINIJA)
    provezi(brojac, 1, [(200, 450), (200, 550)])
    provezi(brojac, 2, [(600, 450), (600, 550)])
    provezi(brojac, 3, [(800, 560), (800, 440)])
    assert brojac.ukupno == {"ka kameri": 2, "od kamere": 1}


def test_vozilo_van_linije_ne_broji_ni_kad_predje_njen_pravac():
    brojac = Brojac(LINIJA)
    provezi(brojac, 5, [(1300, 450), (1300, 550)])  # druga ulica, desno od linije
    assert brojac.ukupno == {"ka kameri": 0, "od kamere": 0}


def test_kosa_linija_i_svoji_nazivi_smerova():
    # Kao i kod vodoravne linije: sa gornje strane kadra na donju je prvi smer.
    brojac = Brojac(((0, 0), (1000, 1000)), smerovi=("nadole", "nagore"))
    assert brojac.azuriraj(1, okvir_oko(600, 400)) is None  # iznad dijagonale
    assert brojac.azuriraj(1, okvir_oko(400, 600)) == "nadole"
    assert brojac.azuriraj(2, okvir_oko(400, 600)) is None
    assert brojac.azuriraj(2, okvir_oko(600, 400)) == "nagore"


def test_zaboravi_brise_poslednju_poziciju():
    brojac = Brojac(LINIJA)
    brojac.azuriraj(1, okvir_oko(500, 450))
    brojac.zaboravi(1)
    assert brojac.azuriraj(1, okvir_oko(500, 550)) is None  # nema s čim da se poredi


def test_linija_od_jedne_tacke_je_greska():
    with pytest.raises(ValueError):
        Brojac(((5, 5), (5, 5)))


def test_vozila_na_sat():
    assert vozila_na_sat(23, 10) == 23 * 360
    with pytest.raises(ValueError):
        vozila_na_sat(5, 0)


def test_odozgo_koristi_sredinu_okvira():
    """Kamera odozgo: tačka vozila je sredina okvira, ne donja ivica."""
    # Dugačko vozilo (od 400 do 560 po y): donja ivica je već ispod linije (y = 500),
    # a sredina (480) još nije.
    pre, posle = (450, 400, 550, 480), (450, 400, 550, 560)
    koso = Brojac(LINIJA)
    koso.azuriraj(1, pre)
    assert koso.azuriraj(1, posle) == "ka kameri"  # donja ivica je prešla
    odozgo = Brojac(LINIJA, odozgo=True)
    odozgo.azuriraj(1, pre)
    assert odozgo.azuriraj(1, posle) is None  # sredina još nije


def test_smer_po_id_pamti_ko_je_presao_i_kuda():
    brojac = Brojac(LINIJA)
    provezi(brojac, 1, [(200, 450), (200, 550)])
    provezi(brojac, 2, [(600, 550), (600, 450)])
    provezi(brojac, 3, [(700, 300), (700, 400)])  # nije prešlo
    assert brojac.smer_po_id == {1: "ka kameri", 2: "od kamere"}


def test_linije_za_nase_snimke_imaju_i_smerove():
    from vid.linija import LINIJE, SMEROVI_PO_SNIMKU
    assert set(LINIJE) == set(SMEROVI_PO_SNIMKU) == {"snimak_koso.mp4", "snimak_odozgo.mp4"}
    for (a, b) in LINIJE.values():
        assert a != b
