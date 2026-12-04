"""Preuzimanje pravih podataka: raskrsnice (OpenStreetMap) i vreme (Open-Meteo).

Odgovori se čuvaju u data/, pa se internet koristi samo pri prvom pokretanju.
"""

import json
import math
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
CENTAR_NOVOG_SADA = (45.2671, 19.8335)
OKVIR_NOVOG_SADA = (45.22, 19.76, 45.31, 19.91)  # jug, zapad, sever, istok
POCETAK, KRAJ = "2024-01-01", "2025-12-31"  # dve godine, da bude dovoljno poledice

OSM_KES = DATA / "osm_sirovo.json"
VREME_KES = DATA / f"vreme_sirovo_{POCETAK}_{KRAJ}.json"

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
KORISNIK = "saobracajne-nezgode-demo/1.0"

# Parovi ulica čije raskrsnice tražimo. Ako se par ne nađe u OSM-u, preskače se.
PAROVI_ULICA = [
    ("Bulevar oslobođenja", "Futoška"),
    ("Bulevar oslobođenja", "Bulevar cara Lazara"),
    ("Bulevar oslobođenja", "Bulevar kralja Petra I"),
    ("Bulevar oslobođenja", "Bulevar Jaše Tomića"),
    ("Bulevar oslobođenja", "Novosadskog sajma"),
    ("Bulevar oslobođenja", "Maksima Gorkog"),
    ("Bulevar oslobođenja", "Bulevar despota Stefana"),
    ("Bulevar Evrope", "Futoška"),
    ("Bulevar Evrope", "Bulevar cara Lazara"),
    ("Bulevar Evrope", "Hadži Ruvimova"),
    ("Bulevar kneza Miloša", "Bulevar vojvode Stepe"),
    ("Bulevar kneza Miloša", "Futoški put"),
    ("Bulevar Slobodana Jovanovića", "Futoški put"),
    ("Bulevar cara Lazara", "Balzakova"),
    ("Bulevar cara Lazara", "Kej žrtava racije"),
    ("Narodnog fronta", "Balzakova"),
    ("Futoška", "Hajduk Veljkova"),
    ("Bulevar kralja Petra I", "Kisačka"),
    ("Bulevar kralja Petra I", "Rumenačka"),
    ("Bulevar Jaše Tomića", "Kisačka"),
    ("Bulevar Jaše Tomića", "Rumenačka"),
    ("Kisačka", "Temerinska"),
    ("Partizanska", "Temerinska"),
    ("Partizanska", "Rumenačka"),
    ("Bulevar Mihajla Pupina", "Žarka Zrenjanina"),
    ("Bulevar Mihajla Pupina", "Jevrejska"),
]

CIRILICA_U_LATINICU = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ђ": "dj", "е": "e", "ж": "z",
    "з": "z", "и": "i", "ј": "j", "к": "k", "л": "l", "љ": "lj", "м": "m", "н": "n",
    "њ": "nj", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "ћ": "c", "у": "u",
    "ф": "f", "х": "h", "ц": "c", "ч": "c", "џ": "dz", "ш": "s",
}
LATINICA_BEZ_KVACICA = {"č": "c", "ć": "c", "š": "s", "ž": "z", "đ": "dj"}


def normalizuj_ime(ime: str) -> str:
    """Ime ulice svedeno na mala slova, latinicu bez kvačica i bez reči „ulica”."""
    ime = ime.lower()
    ime = "".join(CIRILICA_U_LATINICU.get(z, z) for z in ime)
    ime = "".join(LATINICA_BEZ_KVACICA.get(z, z) for z in ime)
    ime = ime.replace("ulica", "").replace(".", " ")
    return " ".join(ime.split())


def razdaljina_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Približna razdaljina u metrima (dovoljno tačno za razdaljine u gradu)."""
    dy = (lat2 - lat1) * 111_320
    dx = (lon2 - lon1) * 111_320 * math.cos(math.radians((lat1 + lat2) / 2))
    return math.hypot(dx, dy)


def _preuzmi(url: str, podaci: bytes | None = None) -> dict:
    zahtev = urllib.request.Request(url, data=podaci, headers={"User-Agent": KORISNIK})
    with urllib.request.urlopen(zahtev, timeout=180) as odgovor:
        return json.loads(odgovor.read().decode("utf-8"))


def preuzmi_osm() -> dict:
    """Imenovane ulice, semafori i škole u Novom Sadu (sa keširanjem)."""
    if OSM_KES.exists():
        return json.loads(OSM_KES.read_text(encoding="utf-8"))
    j, z, s, i = OKVIR_NOVOG_SADA
    okvir = f"({j},{z},{s},{i})"
    upit = f"""[out:json][timeout:180];
way["highway"]["name"]{okvir}->.ulice;
.ulice out body;
.ulice >;
out skel qt;
node["highway"="traffic_signals"]{okvir};
out qt;
nwr["amenity"="school"]{okvir};
out center qt;"""
    print("Preuzimam ulice, semafore i škole iz OpenStreetMap-a...", flush=True)
    osm = _preuzmi(OVERPASS_URL, urllib.parse.urlencode({"data": upit}).encode())
    DATA.mkdir(exist_ok=True)
    OSM_KES.write_text(json.dumps(osm), encoding="utf-8")
    return osm


def _broj(vrednost: str | None, podrazumevano: int) -> int:
    try:
        return int(str(vrednost).split(";")[0].split()[0])
    except (ValueError, IndexError):
        return podrazumevano


ISTO_MESTO_M = 60  # dve raskrsnice bliže od ovoga su ista raskrsnica
KLASE_PO_VAZNOSTI = ["trunk", "primary", "secondary", "tertiary"]
TRAKE_PO_KLASI = {"trunk": 4, "primary": 4, "secondary": 2, "tertiary": 2}


def nadji_raskrsnice(osm: dict, parovi: list[tuple[str, str]] = PAROVI_ULICA) -> pd.DataFrame:
    """Za svaki par ulica nađe zajedničku tačku i osobine raskrsnice.

    Vraća kolone: lokacija_id, naziv, lat, lon, klasa_puta, broj_traka,
    ogranicenje_brzine, semafor, skola.
    """
    cvorovi: dict[int, tuple[float, float]] = {}
    putevi_po_imenu: dict[str, list[dict]] = {}
    semafori: list[tuple[float, float]] = []
    skole: list[tuple[float, float]] = []

    for el in osm["elements"]:
        oznake = el.get("tags", {})
        if el["type"] == "node":
            cvorovi[el["id"]] = (el["lat"], el["lon"])
            if oznake.get("highway") == "traffic_signals":
                semafori.append((el["lat"], el["lon"]))
        if oznake.get("amenity") == "school":
            centar = el.get("center", el)
            skole.append((centar["lat"], centar["lon"]))
        if el["type"] == "way" and "highway" in oznake and "name" in oznake and "nodes" in el:
            for kljuc in ("name", "name:sr-Latn"):
                if kljuc in oznake:
                    putevi_po_imenu.setdefault(normalizuj_ime(oznake[kljuc]), []).append(el)

    redovi = []
    for ulica_a, ulica_b in parovi:
        putevi_a = putevi_po_imenu.get(normalizuj_ime(ulica_a), [])
        putevi_b = putevi_po_imenu.get(normalizuj_ime(ulica_b), [])
        zajednicki = {n for p in putevi_a for n in p["nodes"]} & {n for p in putevi_b for n in p["nodes"]}
        tacke = [cvorovi[n] for n in zajednicki if n in cvorovi]
        if not tacke:
            print(f"  nije pronađeno: {ulica_a} i {ulica_b}")
            continue
        # Dvosmerni bulevari imaju više zajedničkih tačaka: uzmi one blizu prve.
        prva = tacke[0]
        bliske = [t for t in tacke if razdaljina_m(*prva, *t) < 150]
        lat = sum(t[0] for t in bliske) / len(bliske)
        lon = sum(t[1] for t in bliske) / len(bliske)
        # Ulica se ponekad nastavlja pod drugim imenom (Futoška → Jevrejska),
        # pa dva para mogu biti ista raskrsnica.
        isto_mesto = next((r["naziv"] for r in redovi
                           if razdaljina_m(lat, lon, r["lat"], r["lon"]) < ISTO_MESTO_M), None)
        if isto_mesto:
            print(f"  isto mesto kao „{isto_mesto}”, preskačem: {ulica_a} i {ulica_b}")
            continue

        putevi = putevi_a + putevi_b
        klase = [p["tags"].get("highway", "").removesuffix("_link") for p in putevi]
        klasa = next((k for k in KLASE_PO_VAZNOSTI if k in klase), "ostalo")
        trake = max(_broj(p["tags"].get("lanes"), TRAKE_PO_KLASI.get(klasa, 2)) for p in putevi)
        brzina = max(_broj(p["tags"].get("maxspeed"), 50) for p in putevi)

        redovi.append({
            "naziv": f"{ulica_a} i {ulica_b}",
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "klasa_puta": klasa,
            "broj_traka": trake,
            "ogranicenje_brzine": brzina,
            "semafor": any(razdaljina_m(lat, lon, *s) < 60 for s in semafori),
            "skola": any(razdaljina_m(lat, lon, *s) < 300 for s in skole),
        })

    lokacije = pd.DataFrame(redovi)
    lokacije.insert(0, "lokacija_id", range(1, len(lokacije) + 1))
    return lokacije


def preuzmi_vreme() -> dict:
    """Pravo vreme po satu za Novi Sad od POCETAK do KRAJ (sa keširanjem)."""
    if VREME_KES.exists():
        return json.loads(VREME_KES.read_text(encoding="utf-8"))
    parametri = {
        "latitude": CENTAR_NOVOG_SADA[0],
        "longitude": CENTAR_NOVOG_SADA[1],
        "start_date": POCETAK,
        "end_date": KRAJ,
        "hourly": "temperature_2m,precipitation,rain,snowfall,relative_humidity_2m,wind_speed_10m",
        "timezone": "Europe/Belgrade",
    }
    print("Preuzimam vreme po satu sa Open-Meteo...", flush=True)
    vreme = _preuzmi(f"{OPEN_METEO_URL}?{urllib.parse.urlencode(parametri)}")
    DATA.mkdir(exist_ok=True)
    VREME_KES.write_text(json.dumps(vreme), encoding="utf-8")
    return vreme


def vrsta_vremena(tabela: pd.DataFrame) -> pd.Series:
    """Svaki sat svrstava u: poledica, kisa, magla ili suvo (tim redom prednosti).

    Poledica: temperatura do 1 °C (put je hladniji od vazduha) i sneg ili
    padavine u poslednjih 6 sati. Kiša: bar 0,2 mm kiše.
    Magla: vlažnost od 97 % i slab vetar.
    """
    padavine_6h = tabela["padavine_mm"].rolling(6, min_periods=1).sum()
    poledica = (tabela["temperatura"] <= 1) & ((padavine_6h > 0) | (tabela["sneg_cm"] > 0))
    kisa = tabela["kisa_mm"] >= 0.2
    magla = (tabela["vlaznost"] >= 97) & (tabela["vetar_kmh"] < 10)
    vrsta = pd.Series("suvo", index=tabela.index)
    vrsta[magla] = "magla"
    vrsta[kisa] = "kisa"
    vrsta[poledica] = "poledica"
    return vrsta


def tabela_vremena(sirovo: dict) -> pd.DataFrame:
    """Odgovor Open-Meteo pretvara u tabelu sa vrstom vremena za svaki sat."""
    sat = sirovo["hourly"]
    tabela = pd.DataFrame({
        "datum_vreme": pd.to_datetime(sat["time"]),
        "temperatura": sat["temperature_2m"],
        "padavine_mm": sat["precipitation"],
        "kisa_mm": sat["rain"],
        "sneg_cm": sat["snowfall"],
        "vlaznost": sat["relative_humidity_2m"],
        "vetar_kmh": sat["wind_speed_10m"],
    })
    tabela = tabela.dropna().reset_index(drop=True)
    tabela["vreme"] = vrsta_vremena(tabela)
    return tabela
