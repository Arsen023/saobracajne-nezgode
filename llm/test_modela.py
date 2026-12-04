"""Poređenje lokalnih modela različitih veličina na istom zadatku.

Svaki model dobija isto pitanje: da napiše upozorenje za građane na osnovu
(izmišljenih) rezultata modela rizika iz app/primer_rizika.csv. Za svaki model
merimo koliko traje učitavanje, koliko je tokena u pitanju i odgovoru, kojom
brzinom se generiše tekst, koliko memorije model zauzima i da li je u
odgovoru napisao neki broj kog nema u podacima (izmišljen broj).

Pokretanje (iz korena projekta):
    .venv\\Scripts\\python llm\\test_modela.py
    .venv\\Scripts\\python llm\\test_modela.py --think
    .venv\\Scripts\\python llm\\test_modela.py --modeli qwen3:1.7b
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llm.pisac import MODELI, _ollama_klijent, isprazni_sve, napisi_upozorenje  # noqa: E402

PRIMER = Path(__file__).resolve().parent.parent / "app" / "primer_rizika.csv"
PROGNOZA = "kiša od 6 do 10 h, ukupno 12 mm"


def testiraj(model: str, rizici: pd.DataFrame, think: bool) -> dict:
    print(f"\n{'=' * 70}\n{model}\n{'=' * 70}", flush=True)
    pisanje = napisi_upozorenje(model, rizici, PROGNOZA, think=think)
    for token in pisanje:  # tekst stiže token po token, pa se vidi kako model piše
        print(token, end="", flush=True)
    print(flush=True)
    m = pisanje.merenja
    if pisanje.razmisljanje_u_odgovoru:
        print("[razmišljanje je procurelo u odgovor; odvojeno i ne računa se u tekst]")
    if pisanje.razmisljanje:
        print(f"[model je pre odgovora razmišljao: {len(pisanje.razmisljanje)} znakova]")
    if m.prekinuto:
        print(f"[prekinuto: dostignuta granica od {m.tokeni_odgovor} tokena]")
    if pisanje.izmisljeno:
        print(f"[izmišljeni brojevi: {', '.join(pisanje.izmisljeno)}]")
    return {"merenja": m, "izmisljeno": pisanje.izmisljeno}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Poređenje lokalnih modela")
    parser.add_argument("--modeli", nargs="+", default=MODELI)
    parser.add_argument("--think", action="store_true", help="uključi razmišljanje")
    args = parser.parse_args()

    rizici = pd.read_csv(PRIMER)
    # Pošteno poređenje: niko ne kreće sa već učitanim modelom (npr. posle ručnog `ollama run`).
    izbaceni = isprazni_sve(_ollama_klijent())
    if izbaceni:
        print(f"[iz memorije izbačeni: {', '.join(izbaceni)}]")
    rezultati = [testiraj(m, rizici, args.think) for m in args.modeli]

    print(f"\n{'=' * 70}\nPOD HAUBOM (razmišljanje: {'da' if args.think else 'ne'})\n{'=' * 70}")
    print(f"{'model':<50}{'učitavanje':>12}{'tok. pitanje':>14}{'tok. odgovor':>14}"
          f"{'brzina':>12}{'ukupno':>10}{'memorija':>11}{'izmišljeno':>12}")
    for r in rezultati:
        m = r["merenja"]
        ram = f"{m.ram_gb:.1f} GB" if m.ram_gb else "?"
        print(f"{m.model:<50}{m.ucitavanje_s:>10.1f} s{m.tokeni_pitanje:>14}"
              f"{m.tokeni_odgovor:>14}{m.brzina_tps:>8.1f} t/s{m.ukupno_s:>8.1f} s{ram:>11}"
              f"{len(r['izmisljeno']):>12}")


if __name__ == "__main__":
    main()
