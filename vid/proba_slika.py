r"""Korak 1: YOLO na jednoj slici.

Model pronađe vozila i pešake na slici, ispiše koliko čega ima
i sačuva kopiju slike sa nacrtanim okvirima.

Pokretanje iz foldera projekta:
    .\.venv\Scripts\python vid\proba_slika.py
"""

from collections import Counter
from pathlib import Path

from ultralytics import YOLO

FOLDER = Path(__file__).parent
SLIKA = FOLDER / "slika.jpg"
IZLAZ = FOLDER / "slika_okviri.jpg"

# Šta nas zanima od 80 stvari koje YOLO zna da prepozna, sa srpskim imenima.
ZANIMA_NAS = {
    "car": "automobil",
    "bus": "autobus",
    "truck": "kamion",
    "motorcycle": "motor",
    "bicycle": "bicikl",
    "person": "pešak",
}

# Najmanji model ("n" = nano). Pri prvom pokretanju se sam preuzme (nekoliko MB).
model = YOLO("yolo26n.pt")

rezultat = model(SLIKA)[0]  # jedna slika -> jedan rezultat

# Svaki pronađeni okvir ima broj klase; model.names ga pretvara u ime ("car"...).
imena = [model.names[int(k)] for k in rezultat.boxes.cls]
brojac = Counter(ime for ime in imena if ime in ZANIMA_NAS)

print("\nNa slici:")
for ime, koliko in brojac.most_common():
    print(f"  {ZANIMA_NAS[ime]}: {koliko}")
if not brojac:
    print("  nije pronađeno nijedno vozilo ni pešak")

rezultat.save(filename=str(IZLAZ))
print(f"\nSlika sa okvirima: {IZLAZ}")
