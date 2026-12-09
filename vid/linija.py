"""Brojanje vozila koja pređu zamišljenu liniju preko puta, po smeru.

Samo geometrija: ne zna ništa o videu ni o YOLO-u, pa se lako testira.

    from vid.linija import Brojac
    brojac = Brojac(linija=((300, 800), (1700, 800)))
    for id_vozila, okvir in zip(ids, okviri):      # u svakom kadru
        smer = brojac.azuriraj(id_vozila, okvir)    # "ka kameri", "od kamere" ili None
    print(brojac.ukupno)                            # {"ka kameri": 14, "od kamere": 9}

Linija se zadaje sa dve tačke u pikselima, (x1, y1) i (x2, y2), gde je y nadole.
Smer se računa po tome sa koje strane linije je vozilo došlo:
    smerovi[0]: prešlo sa strane levo od linije (gledano od 1. ka 2. tački) na desnu,
    smerovi[1]: obrnuto.
Za vodoravnu liniju nacrtanu sleva nadesno to znači: smerovi[0] = odozgo nadole
u kadru (kod kamere koja gleda niz ulicu: „ka kameri”), smerovi[1] = odozdo nagore.
"""

from dataclasses import dataclass, field

Tacka = tuple[float, float]
Linija = tuple[Tacka, Tacka]
Okvir = tuple[float, float, float, float]  # x1, y1, x2, y2 (kao YOLO boxes.xyxy)

SMEROVI = ("ka kameri", "od kamere")

# Linija i nazivi smerova za svaki naš snimak (vid/postavi_liniju.py crta liniju na prvom kadru).
LINIJE: dict[str, Linija] = {
    # spreda: vodoravno, odmah ispod pešačkog prelaza, preko svih traka
    "snimak_koso.mp4": ((300, 900), (1900, 900)),
    # odozgo: put ide levo-desno, pa linija stoji uspravno, desno od raskrsnice
    "snimak_odozgo.mp4": ((1300, 370), (1300, 780)),
}
SMEROVI_PO_SNIMKU: dict[str, tuple[str, str]] = {
    "snimak_koso.mp4": SMEROVI,
    # uspravna linija nacrtana odozgo nadole: prvi smer je zdesna nalevo
    "snimak_odozgo.mp4": ("zdesna nalevo", "sleva nadesno"),
}


def tacka_na_putu(okvir: Okvir) -> Tacka:
    """Gde vozilo dodiruje put kad kamera gleda koso: sredina donje ivice okvira."""
    x1, _, x2, y2 = okvir
    return ((x1 + x2) / 2, y2)


def sredina(okvir: Okvir) -> Tacka:
    """Sredina okvira: tačka vozila na putu kad kamera gleda pravo odozgo."""
    x1, y1, x2, y2 = okvir
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def strana(tacka: Tacka, linija: Linija) -> float:
    """Sa koje strane linije je tačka: > 0 jedna strana, < 0 druga, 0 na samoj liniji.

    To je vektorski proizvod (2. tačka − 1. tačka) × (tačka − 1. tačka).
    """
    (x1, y1), (x2, y2) = linija
    x, y = tacka
    return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)


def preseca_duz(od: Tacka, do: Tacka, linija: Linija) -> bool:
    """Da li put vozila od tačke `od` do tačke `do` prelazi baš preko nacrtane duži.

    Linija je duž, ne beskonačna prava: vozilo na drugoj ulici, koje bi prešlo
    produžetak linije, ne treba brojati.
    """
    a, b = linija
    s_od, s_do = strana(od, linija), strana(do, linija)
    s_a, s_b = strana(a, (od, do)), strana(b, (od, do))
    return s_od * s_do < 0 and s_a * s_b <= 0


def vozila_na_sat(broj_vozila: int, trajanje_s: float) -> float:
    """Koliko bi vozila prošlo za sat, ako bi saobraćaj ostao isti kao na snimku."""
    if trajanje_s <= 0:
        raise ValueError("trajanje snimka mora biti veće od nule")
    return broj_vozila * 3600 / trajanje_s


@dataclass
class Brojac:
    """Broji vozila koja pređu liniju; svako vozilo (id) se broji najviše jednom."""

    linija: Linija
    smerovi: tuple[str, str] = SMEROVI
    odozgo: bool = False  # True: tačka vozila je sredina okvira, ne donja ivica
    ukupno: dict[str, int] = field(init=False)
    smer_po_id: dict[int, str] = field(default_factory=dict, init=False)  # ko je prešao i kuda
    _poslednja: dict[int, Tacka] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        (x1, y1), (x2, y2) = self.linija
        if (x1, y1) == (x2, y2):
            raise ValueError("linija mora imati dve različite tačke")
        self.ukupno = {smer: 0 for smer in self.smerovi}

    def azuriraj(self, id_vozila: int, okvir: Okvir) -> str | None:
        """Nova pozicija vozila u ovom kadru. Vraća smer ako je upravo prešlo liniju."""
        tacka = sredina(okvir) if self.odozgo else tacka_na_putu(okvir)
        prethodna = self._poslednja.get(id_vozila)
        # Tačka tačno na liniji ne pomera „poslednju stranu”: čeka se da vozilo pređe.
        if strana(tacka, self.linija) != 0:
            self._poslednja[id_vozila] = tacka
        if prethodna is None or id_vozila in self.smer_po_id:
            return None
        if not preseca_duz(prethodna, tacka, self.linija):
            return None
        smer = self.smerovi[0] if strana(prethodna, self.linija) < 0 else self.smerovi[1]
        self.smer_po_id[id_vozila] = smer
        self.ukupno[smer] += 1
        return smer

    def zaboravi(self, id_vozila: int) -> None:
        """Briše poslednju poziciju vozila (npr. kad dugo nije viđeno)."""
        self._poslednja.pop(id_vozila, None)
