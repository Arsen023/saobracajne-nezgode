r"""Korak 1 za brojanje: gde ide linija.

Izvuče prvi kadar iz snimka, nacrta mrežu sa koordinatama (da lakše
očitaš tačke) i liniju LINIJA, pa sačuva sliku vid\linija_<snimak>.jpg.
Menjaj tačke u LINIJE (vid/linija.py) i pokreći ponovo dok linija ne stoji preko puta.

Pokretanje iz foldera projekta:
    .\.venv\Scripts\python vid\postavi_liniju.py
"""

import sys
from pathlib import Path

import cv2

# Skripta se pokreće iz vid/, pa koren projekta dodajemo ručno (zbog uvoza vid.linija).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vid.linija import LINIJE  # noqa: E402

FOLDER = Path(__file__).parent
SNIMAK = FOLDER / "snimak_koso.mp4"  # ili "snimak_odozgo.mp4"

# Svaki snimak ima SVOJU liniju, jer je put na svakom snimku na drugom mestu.
# Linije su u vid/linija.py (LINIJE), da ih isto koriste i ova skripta i proba_video.py.
# Linija = dve tačke (x, y) u pikselima. (0, 0) je gornji levi ugao, y raste nadole.
LINIJA = LINIJE[SNIMAK.name]

KORAK_MREZE = 100  # razmak između linija mreže, u pikselima

# 1) Prvi kadar iz snimka.
video = cv2.VideoCapture(str(SNIMAK))
ok, kadar = video.read()
video.release()
if not ok:
    raise SystemExit(f"Ne mogu da pročitam snimak: {SNIMAK}")
visina, sirina = kadar.shape[:2]
print(f"Snimak: {SNIMAK.name}, veličina {sirina}x{visina}")

# 2) Mreža sa brojevima: svakih 100 px tanka siva linija, na ivici koordinata.
for x in range(0, sirina, KORAK_MREZE):
    cv2.line(kadar, (x, 0), (x, visina), (200, 200, 200), 1)
    cv2.putText(kadar, str(x), (x + 3, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
for y in range(0, visina, KORAK_MREZE):
    cv2.line(kadar, (0, y), (sirina, y), (200, 200, 200), 1)
    cv2.putText(kadar, str(y), (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

# 3) Naša linija: debela crvena, sa krugovima na krajevima.
a, b = LINIJA
cv2.line(kadar, a, b, (0, 0, 255), 4)  # boja je u redosledu plava, zelena, crvena
for tacka in (a, b):
    cv2.circle(kadar, tacka, 10, (0, 0, 255), -1)

izlaz = FOLDER / f"linija_{SNIMAK.stem}.jpg"
cv2.imwrite(str(izlaz), kadar)
print(f"Linija {LINIJA} nacrtana na: {izlaz}")
