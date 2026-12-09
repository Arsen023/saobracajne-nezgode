r"""Korak 2: rastojanje između vozila na jednoj slici (u pikselima).

YOLO nađe vozila, a mi običnom matematikom računamo koliko su
blizu jedno drugom. Pikseli još nisu metri (perspektiva!) -
pretvaranje u metre je sledeći korak.

Pokretanje iz foldera projekta:
    .\.venv\Scripts\python vid\rastojanje.py
"""

import math
from itertools import combinations
from pathlib import Path

import cv2  # OpenCV, instaliran zajedno sa ultralytics
from ultralytics import YOLO

FOLDER = Path(__file__).parent
SLIKA = FOLDER / "slika.jpg"
IZLAZ = FOLDER / "rastojanje.jpg"
VOZILA = {"car", "bus", "truck", "motorcycle"}


def tacka(okvir):
    """Sredina donje ivice okvira - mesto gde točkovi dodiruju put."""
    x1, y1, x2, y2 = okvir
    return ((x1 + x2) / 2, y2)


def rastojanje(a, b):
    """Pitagorina teorema: koliko piksela ima između dve tačke."""
    (xa, ya), (xb, yb) = a, b
    return math.sqrt((xa - xb) ** 2 + (ya - yb) ** 2)


model = YOLO("yolo26n.pt")
PRAG = 0.4  # odbaci okvire u koje je model siguran manje od 40%
rezultat = model(SLIKA, conf=PRAG)[0]

# 1) Samo vozila: za svako zapamtimo ime i tačku na putu.
vozila = []
for okvir, klasa in zip(rezultat.boxes.xyxy.tolist(), rezultat.boxes.cls.tolist()):
    ime = model.names[int(klasa)]
    if ime in VOZILA:
        vozila.append((ime, tacka(okvir)))

print(f"\nPronađeno vozila: {len(vozila)}")
if len(vozila) < 2:
    raise SystemExit("Za rastojanje trebaju bar dva vozila.")

# 2) Svaki par vozila (combinations ne ponavlja isti par dva puta).
parovi = []
for (i, (ime_a, a)), (j, (ime_b, b)) in combinations(enumerate(vozila), 2):
    parovi.append((rastojanje(a, b), i, j))
parovi.sort()  # najbliži prvi

print("\nNajbliži parovi (u pikselima):")
for d, i, j in parovi[:5]:
    print(f"  vozilo {i} ({vozila[i][0]}) - vozilo {j} ({vozila[j][0]}): {d:.0f} px")

# 3) Slika: YOLO okviri + brojevi vozila + crvena linija između najbližeg para.
slika = rezultat.plot()
# Slika je ogromna, pa debljinu linije i veličinu slova računamo iz njene širine.
sirina = slika.shape[1]
debljina = max(4, sirina // 150)
velicina_slova = sirina / 800

for broj, (ime, (x, y)) in enumerate(vozila):
    centar = (int(x), int(y))
    cv2.circle(slika, centar, debljina * 2, (0, 0, 255), -1)  # crvena tačka na putu
    natpis = (int(x) + debljina * 2, int(y) - debljina * 2)
    # Prvo debela crna slova, pa tanja bela preko njih: čita se na svakoj pozadini.
    cv2.putText(slika, str(broj), natpis, cv2.FONT_HERSHEY_SIMPLEX, velicina_slova, (0, 0, 0), debljina * 2)
    cv2.putText(slika, str(broj), natpis, cv2.FONT_HERSHEY_SIMPLEX, velicina_slova, (255, 255, 255), debljina)

_, i, j = parovi[0]
a = tuple(int(v) for v in vozila[i][1])
b = tuple(int(v) for v in vozila[j][1])
cv2.line(slika, a, b, (0, 0, 255), debljina)  # boja je u redosledu plava, zelena, crvena
cv2.imwrite(str(IZLAZ), slika)
print(f"\nNajbliži par: vozilo {i} i vozilo {j} (crvena linija)")
print(f"Slika: {IZLAZ}")
