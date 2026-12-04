"""Proba: govor u tekst sa Whisper-om, lokalno (bez interneta, posle prvog preuzimanja).

Pokretanje (iz korena projekta):
    .venv\\Scripts\\python audio\\proba_whisper.py          # model small
    .venv\\Scripts\\python audio\\proba_whisper.py base     # druga veličina
"""

import sys
import time
from pathlib import Path

import av
import numpy as np
from faster_whisper import WhisperModel

SNIMAK = Path(__file__).resolve().parent / "pitanje.m4a"
VELICINA = sys.argv[1] if len(sys.argv) > 1 else "small"

# Kratak tekst „u stilu“ onoga što očekujemo: model tako lakše pogađa imena ulica
# i piše latinicom (bez ovoga srpski često piše ćirilicom).
NAGOVESTAJ = "Pitanje o riziku od saobraćajnih nezgoda u Novom Sadu, Bulevar oslobođenja, Futoška."


def ucitaj_zvuk(putanja: Path, uzorkovanje: int = 16000) -> np.ndarray:
    """Pročita snimak (m4a, mp3, wav…) i vrati ga kao niz brojeva koji Whisper razume:
    jedan kanal (mono), 16.000 uzoraka u sekundi, vrednosti od -1 do 1.

    Ovo radimo sami jer faster-whisper čita fajl na način koji novi paket `av` više ne podržava.
    """
    pretvarac = av.AudioResampler(format="s16", layout="mono", rate=uzorkovanje)
    delovi = []
    with av.open(str(putanja)) as fajl:
        for okvir in fajl.decode(audio=0):
            for o in pretvarac.resample(okvir):
                delovi.append(o.to_ndarray())
    for o in pretvarac.resample(None):  # ostatak koji je pretvarač čuvao
        delovi.append(o.to_ndarray())
    return np.concatenate(delovi, axis=1).flatten().astype(np.float32) / 32768.0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")

    pocetak = time.perf_counter()
    # Prvi put se model preuzima sa Hugging Face-a (treba internet), posle radi offline.
    # int8 = težine u 8 bita: manje memorije i brže na običnom procesoru.
    model = WhisperModel(VELICINA, device="cpu", compute_type="int8")
    ucitavanje = time.perf_counter() - pocetak

    pocetak = time.perf_counter()
    zvuk = ucitaj_zvuk(SNIMAK)
    delovi, info = model.transcribe(zvuk, language="sr", initial_prompt=NAGOVESTAJ)
    tekst = " ".join(deo.text.strip() for deo in delovi)  # prepoznavanje se dešava ovde
    prepoznavanje = time.perf_counter() - pocetak

    print(tekst)
    print(f"\nmodel: {VELICINA} | snimak: {info.duration:.1f} s | "
          f"učitavanje: {ucitavanje:.1f} s | prepoznavanje: {prepoznavanje:.1f} s")


if __name__ == "__main__":
    main()
