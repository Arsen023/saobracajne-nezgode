r"""Korak 3: YOLO na videu, sa praćenjem (tracking).

YOLO u svakom kadru nađe vozila, a tracker (ByteTrack) svakom vozilu da
broj (ID) koji zadržava kroz kadrove. Tako znamo da je auto #7 u kadru 1
isto auto kao #7 u kadru 50.

Pravi: vid\snimak_koso_pracenje.mp4 ili vid\snimak_odozgo_pracenje.mp4 (okviri + "id:7" iznad svakog vozila,
linija i brojevi po smeru) i na kraju ispiše koliko je različitih vozila prošlo
i koliko ih je prešlo liniju u kom smeru (vid/linija.py).

Pokretanje iz foldera projekta:
    .\.venv\Scripts\python vid\proba_video.py
"""

import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

# Skripta se pokreće iz vid/, pa koren projekta dodajemo ručno (zbog uvoza vid.linija).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vid.linija import LINIJE, SMEROVI_PO_SNIMKU, Brojac, vozila_na_sat  # noqa: E402

FOLDER = Path(__file__).parent

SEKUNDE = 10  # za prvu probu samo početak snimka; stavi None za ceo snimak
PRAG = 0.4
# Vozilo se broji tek ako ga vidimo bar ovoliko kadrova (15 = pola sekunde na 30 kadrova/s).
# Kraće su uglavnom „duhovi”: daleko vozilo prepoznato na delić sekunde.
NAJMANJE_KADROVA = 15

# Koji ugao kamere?
#   True  -> snimak iz drona, pravo odozgo: model -obb, treniran na snimcima iz vazduha
#   False -> kamera koso (stub, terasa): obični model, treniran na COCO slikama
ODOZGO = True

if ODOZGO:
    SNIMAK = FOLDER / "snimak_odozgo.mp4"
    MODEL = "yolo26n-obb.pt"  # vraća iskošene okvire (obb = oriented bounding box)
    VOZILA = {"small vehicle": "malo vozilo", "large vehicle": "veliko vozilo"}
else:
    SNIMAK = FOLDER / "snimak_koso.mp4"
    MODEL = "yolo26s.pt"  # s (small): sporiji od n (nano), ali bolje razlikuje kamion i autobus i vidi motore
    VOZILA = {"car": "automobil", "bus": "autobus", "truck": "kamion", "motorcycle": "motor"}

# Izlazni video nosi isto ime kao ulazni, npr. snimak_koso_pracenje.mp4,
# pa se rezultati za dva snimka ne prepisuju.
IZLAZ = FOLDER / f"{SNIMAK.stem}_pracenje.mp4"
if not SNIMAK.exists():
    raise SystemExit(f"Nema snimka: {SNIMAK}")

model = YOLO(MODEL)  # pri prvom pokretanju se sam preuzme
# Brojevi klasa koje nas zanimaju (npr. car = 2), da YOLO traži samo vozila.
klase = [broj for broj, ime in model.names.items() if ime in VOZILA]

# 1) Otvaramo video i čitamo osnovne podatke.
video = cv2.VideoCapture(str(SNIMAK))
fps = video.get(cv2.CAP_PROP_FPS)
sirina = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
visina = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
ukupno = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
koliko = ukupno if SEKUNDE is None else min(ukupno, int(fps * SEKUNDE))
print(f"Video: {sirina}x{visina}, {fps:.0f} kadrova u sekundi, {ukupno} kadrova ({ukupno / fps:.0f} s)")
print(f"Snimak: {SNIMAK.name}, model: {MODEL}")
print(f"Obrađujem prvih {koliko} kadrova ({koliko / fps:.0f} s)...\n")

# 2) Novi video u koji upisujemo kadrove sa okvirima.
pisac = cv2.VideoWriter(str(IZLAZ), cv2.VideoWriter_fourcc(*"mp4v"), fps, (sirina, visina))

# id vozila -> koliko puta je bio koja vrsta, npr. {"truck": 170, "bus": 8}.
# Model u nekim kadrovima pobrka kamion i autobus, pa na kraju uzimamo većinu.
vrste_po_id = defaultdict(Counter)

# Brojanje preko linije (vid/linija.py); linija za ovaj snimak je u LINIJE.
LINIJA = LINIJE[SNIMAK.name]
brojac = Brojac(LINIJA, smerovi=SMEROVI_PO_SNIMKU[SNIMAK.name], odozgo=ODOZGO)
BLJESAK = int(fps / 3)  # koliko kadrova linija ostaje zelena posle prelaska
zeleno_jos = 0


def nacrtaj_liniju_i_brojeve(slika, zelena: bool) -> None:
    """Linija (crvena, a zelena čim je neko pređe) i brojevi po smeru u gornjem levom uglu."""
    boja = (0, 200, 0) if zelena else (0, 0, 255)  # OpenCV boje su plava, zelena, crvena
    cv2.line(slika, *LINIJA, boja, 5)
    redovi = [f"{smer}: {broj}" for smer, broj in brojac.ukupno.items()]
    cv2.rectangle(slika, (20, 20), (560, 40 + 50 * len(redovi)), (0, 0, 0), -1)
    for i, red in enumerate(redovi):
        cv2.putText(slika, red, (35, 70 + 50 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)


pocetak = time.time()

for broj_kadra in range(koliko):
    ok, kadar = video.read()
    if not ok:
        break

    # persist=True: tracker pamti vozila iz prethodnog kadra. Bez toga bi
    # svaki kadar bio nova slika i brojevi bi se stalno menjali.
    rezultat = model.track(kadar, persist=True, conf=PRAG, classes=klase,
                           tracker="bytetrack.yaml", verbose=False)[0]

    # Obični model daje okvire u rezultat.boxes, a -obb model u rezultat.obb.
    okviri = rezultat.obb if ODOZGO else rezultat.boxes

    if okviri is not None and okviri.id is not None:  # u kadru može da ne bude nijednog vozila
        # xyxy = pravougaonik oko vozila (kod -obb modela oko iskošenog okvira)
        for id_vozila, klasa, okvir in zip(okviri.id.tolist(), okviri.cls.tolist(), okviri.xyxy.tolist()):
            vrste_po_id[int(id_vozila)][model.names[int(klasa)]] += 1
            if brojac.azuriraj(int(id_vozila), okvir):  # upravo prešlo liniju
                zeleno_jos = BLJESAK

    slika = rezultat.plot()  # plot() nacrta okvir i "id:7 car 0.82"
    nacrtaj_liniju_i_brojeve(slika, zeleno_jos > 0)
    zeleno_jos = max(0, zeleno_jos - 1)
    pisac.write(slika)

    if broj_kadra % int(fps) == 0:  # otprilike jednom u sekundi snimka
        print(f"  kadar {broj_kadra}/{koliko}, do sada id-jeva: {len(vrste_po_id)}")

video.release()
pisac.release()

# 3) Rezultat.
trajanje = time.time() - pocetak
# Vrsta vozila = ona koju je model najčešće rekao; kratki „duhovi” se ne broje.
vrsta_po_id = {
    id_vozila: vrste.most_common(1)[0][0]
    for id_vozila, vrste in vrste_po_id.items()
    if sum(vrste.values()) >= NAJMANJE_KADROVA
}
po_vrsti = Counter(vrsta_po_id.values())
print(f"\nGotovo za {trajanje:.0f} s ({koliko / trajanje:.1f} kadrova u sekundi).")
print(f"Različitih vozila: {len(vrsta_po_id)} "
      f"(preskočeno {len(vrste_po_id) - len(vrsta_po_id)} viđenih kraće od {NAJMANJE_KADROVA} kadrova)")
for ime, broj in po_vrsti.most_common():
    print(f"  {VOZILA[ime]}: {broj}")

# Brojanje preko linije: smer i vrsta (po većini kadrova) za svako vozilo koje je prešlo.
sekundi_snimka = koliko / fps
print(f"\nPrešlo liniju {LINIJA} za {sekundi_snimka:.0f} s snimka:")
for smer, broj in brojac.ukupno.items():
    vrste = Counter(vrste_po_id[i].most_common(1)[0][0]
                    for i, s in brojac.smer_po_id.items() if s == smer)
    opis = ", ".join(f"{VOZILA[v]}: {b}" for v, b in vrste.most_common())
    print(f"  {smer}: {broj} ({vozila_na_sat(broj, sekundi_snimka):.0f} vozila na sat)"
          + (f" – {opis}" if opis else ""))
print(f"\nVideo sa praćenjem i linijom: {IZLAZ}")
