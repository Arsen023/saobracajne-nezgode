"""Poređenje lokalnih modela različitih veličina na istom zadatku.

Svaki model dobija isto pitanje: da napiše upozorenje za građane na osnovu
(izmišljenih) rezultata modela rizika. Za svaki model merimo koliko traje
učitavanje, koliko je tokena u pitanju i odgovoru, kojom brzinom se
generiše tekst i koliko memorije model zauzima.

Pokretanje:
    .venv\\Scripts\\python llm\\test_modela.py
    .venv\\Scripts\\python llm\\test_modela.py --think
    .venv\\Scripts\\python llm\\test_modela.py --modeli qwen3:1.7b qwen3:4b
"""

import argparse
import sys
import time

import ollama

MODELI = ["qwen3:1.7b", "qwen3:4b", "qwen3:8b"]

# Podaci su izmišljeni. Kasnije će ih praviti model rizika.
PODACI = """\
Prognoza za sutra: kiša od 6 do 10 h, ukupno 12 mm.
Najrizičnije lokacije u tom periodu:
1. Bulevar oslobođenja i Futoška: rizik 3,1 puta veći od prosečnog (kiša, jutarnji špic)
2. Bulevar cara Lazara i Balzakova: rizik 2,4 puta veći od prosečnog (kiša, blizina škole)
3. Temerinska i Kać put: rizik 2,0 puta veći od prosečnog (kiša, veća brzina vozila)"""

PITANJE = f"""Ti si asistent Grada Novog Sada za bezbednost saobraćaja.
Na osnovu podataka ispod napiši kratko upozorenje za građane (3 do 5 rečenica),
na srpskom jeziku, latinicom. Koristi samo brojeve iz podataka i ništa ne izmišljaj.

{PODACI}"""

NS = 1e9  # Ollama vraća vremena u nanosekundama


def memorija_modela(model: str) -> float | None:
    """Koliko GB zauzima model dok je učitan (prema `ollama ps`)."""
    for m in ollama.ps().models:
        if m.model == model:
            return m.size / 1024**3
    return None


def isprazni_memoriju(model: str) -> None:
    """Izbaci model iz memorije, da sledeći model krene od nule."""
    ollama.generate(model=model, prompt="", keep_alive=0)


def testiraj(model: str, think: bool) -> dict:
    print(f"\n{'=' * 70}\n{model}\n{'=' * 70}")
    pocetak = time.perf_counter()
    odgovor = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": PITANJE}],
        think=think,
        options={"temperature": 0.3},
    )
    ukupno = time.perf_counter() - pocetak
    ram = memorija_modela(model)

    if think and odgovor.message.thinking:
        print("--- razmišljanje ---")
        print(odgovor.message.thinking.strip())
        print("--- odgovor ---")
    print(odgovor.message.content.strip())

    rezultat = {
        "model": model,
        "ucitavanje_s": (odgovor.load_duration or 0) / NS,
        "tokeni_pitanje": odgovor.prompt_eval_count or 0,
        "tokeni_odgovor": odgovor.eval_count or 0,
        "brzina": (odgovor.eval_count or 0) / ((odgovor.eval_duration or 1) / NS),
        "ukupno_s": ukupno,
        "ram_gb": ram,
    }
    isprazni_memoriju(model)
    return rezultat


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Poređenje lokalnih modela")
    parser.add_argument("--modeli", nargs="+", default=MODELI)
    parser.add_argument("--think", action="store_true", help="uključi razmišljanje")
    args = parser.parse_args()

    rezultati = [testiraj(m, args.think) for m in args.modeli]

    print(f"\n{'=' * 70}\nPOD HAUBOM (razmišljanje: {'da' if args.think else 'ne'})\n{'=' * 70}")
    print(f"{'model':<12}{'učitavanje':>12}{'tok. pitanje':>14}{'tok. odgovor':>14}"
          f"{'brzina':>12}{'ukupno':>10}{'memorija':>11}")
    for r in rezultati:
        ram = f"{r['ram_gb']:.1f} GB" if r["ram_gb"] else "?"
        print(f"{r['model']:<12}{r['ucitavanje_s']:>10.1f} s{r['tokeni_pitanje']:>14}"
              f"{r['tokeni_odgovor']:>14}{r['brzina']:>8.1f} t/s{r['ukupno_s']:>8.1f} s{ram:>11}")


if __name__ == "__main__":
    main()
