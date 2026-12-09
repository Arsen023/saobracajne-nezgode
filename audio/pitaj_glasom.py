"""Glasovno pitanje → odgovor: Whisper pretvori govor u tekst, lokalni LLM odgovori.

Za sada su uslovi fiksni (sutra, 8 h, kiša); u sledećem koraku ih model sam izvlači iz pitanja.

Pokretanje (iz korena projekta):
    .venv\\Scripts\\python audio\\pitaj_glasom.py
"""

import gc
import sys
import time
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ollama  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

from audio.proba_whisper import NAGOVESTAJ, SNIMAK, ucitaj_zvuk  # noqa: E402
from llm.pisac import opisi_podatke  # noqa: E402
from model.predvidi import predvidi_rizik  # noqa: E402

LLM_MODEL = "qwen3:1.7b"  # mali model: staje u memoriju posle Whisper-a na laptopu sa 8 GB RAM-a
DANI = ["ponedeljak", "utorak", "sreda", "četvrtak", "petak", "subota", "nedelja"]

# Uslovi za sada fiksni (korak B: model ih izvlači iz pitanja).
SAT = 8
VREME = "kisa"
SUTRA = (date.today() + timedelta(days=1)).weekday()  # 0 = ponedeljak


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")

    # 1. Govor → tekst
    print("Slušam snimak...", flush=True)
    whisper = WhisperModel("small", device="cpu", compute_type="int8")
    delovi, _ = whisper.transcribe(ucitaj_zvuk(SNIMAK), language="sr", initial_prompt=NAGOVESTAJ)
    pitanje = " ".join(deo.text.strip() for deo in delovi)
    print(f"\nPitanje: {pitanje}\n")

    # Whisper više ne treba: izbacimo ga iz memorije, da bi se LLM mogao učitati
    # (na laptopu sa 8 GB RAM-a oba modela zajedno ne staju).
    del whisper, delovi
    gc.collect()

    # 2. Rizik iz Lukinog modela
    rizici = predvidi_rizik(sat=SAT, dan=SUTRA, vreme=VREME)
    prognoza = f"kiša oko {SAT} h"
    podaci = opisi_podatke(rizici, prognoza)
    print(f"Uslovi: {DANI[SUTRA]} (sutra), {SAT} h, kiša\n")

    # 3. Pitanje + tačni podaci → lokalni LLM
    uputstvo = (
        "Ti si asistent Grada Novog Sada za bezbednost saobraćaja. "
        "Odgovori građaninu kratko (2 do 4 rečenice), na srpskom jeziku, latinicom. "
        "Koristi samo brojeve iz podataka i ništa ne izmišljaj."
    )
    poruka = f"Pitanje građanina: {pitanje}\n\nPodaci modela rizika:\n{podaci}"

    print(f"Odgovor ({LLM_MODEL}):", flush=True)
    pocetak = time.perf_counter()
    for deo in ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": uputstvo}, {"role": "user", "content": poruka}],
        stream=True,
        think=False,  # qwen3:1.7b inače prvo „razmišlja“, pa je sporiji
        options={"temperature": 0.3, "num_predict": 400},
    ):
        print(deo.message.content, end="", flush=True)  # reč po reč
    print(f"\n\n[odgovor za {time.perf_counter() - pocetak:.1f} s]")


if __name__ == "__main__":
    main()
