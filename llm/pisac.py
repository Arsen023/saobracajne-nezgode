"""LLM kao „pisac“: od rezultata modela rizika pravi upozorenje za građane.

Brojeve (rizik, prognozu) računa model rizika. LLM ih samo opisuje rečima
i ne sme ništa da izmisli. Zato modelu dajemo tačne podatke u pitanju, a posle
proveravamo da li je u odgovoru napisao neki broj kog nema u podacima.

Primer (aplikacija):
    pisanje = napisi_upozorenje("qwen3:1.7b", rizici, "kiša od 6 do 10 h, ukupno 12 mm")
    for token in pisanje:          # tekst stiže token po token
        print(token, end="")
    print(pisanje.merenja)         # učitavanje, tokeni, brzina, memorija
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import pandas as pd

# Tri modela po veličini (1.7B → 3B → 4B) i dve porodice (Qwen, Llama).
# qwen3:4b u Ollami uvek razmišlja (ne može se isključiti), pa koristimo
# varijantu "instruct" koja nikad ne razmišlja.
# Llama 3.2 3B je preuzeta direktno sa Hugging Face-a (GGUF, 4 bita).
# qwen3:8b ne koristimo: na laptopu sa 8 GB RAM-a ne staje u memoriju.
MODELI = [
    "qwen3:1.7b",
    "hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M",
    "qwen3:4b-instruct-2507-q4_K_M",
]

# Dogovoreni format (PODELA_RADA.md): predvidi_rizik() i app/primer_rizika.csv.
KOLONE_RIZIKA = ["lokacija_id", "naziv", "lat", "lon", "rizik", "faktori"]

NS = 1e9  # Ollama vraća vremena u nanosekundama
MAKS_TOKENA = 400  # dovoljno za upozorenje od 3 do 5 rečenica
MAKS_TOKENA_RAZMISLJANJE = 2000  # razmišljanje troši mnogo više tokena
TEMPERATURA = 0.3


@dataclass
class Merenja:
    """Šta se dešavalo „pod haubom“ tokom jednog poziva modela."""

    model: str
    ucitavanje_s: float  # učitavanje težina u memoriju
    tokeni_pitanje: int
    tokeni_odgovor: int
    brzina_tps: float  # generisani tokeni u sekundi
    ukupno_s: float  # od slanja pitanja do poslednjeg tokena
    ram_gb: float | None  # koliko model zauzima dok je učitan (None = nepoznato)
    prekinuto: bool  # odgovor je presečen na granici MAKS_TOKENA


# ─── Podaci za pitanje ──────────────────────────────────────────────────────


def proveri_rizike(rizici: pd.DataFrame) -> pd.DataFrame:
    """Proverava dogovoreni format i vraća lokacije sortirane od najrizičnije.

    Baca ValueError ako fali kolona, tabela je prazna ili rizik nije broj ≥ 0.
    """
    nedostaju = [k for k in KOLONE_RIZIKA if k not in rizici.columns]
    if nedostaju:
        raise ValueError(f"U tabeli rizika nedostaju kolone: {', '.join(nedostaju)}")
    if rizici.empty:
        raise ValueError("Tabela rizika je prazna")
    rizik = pd.to_numeric(rizici["rizik"], errors="coerce")
    if rizik.isna().any() or (rizik < 0).any():
        raise ValueError("Kolona 'rizik' mora da sadrži brojeve veće ili jednake 0")
    return rizici.assign(rizik=rizik).sort_values("rizik", ascending=False).reset_index(drop=True)


def broj_sr(x: float) -> str:
    """3.1 → '3,1' (srpski zarez; jedna decimala)."""
    return f"{x:.1f}".replace(".", ",")


def opisi_podatke(rizici: pd.DataFrame, prognoza: str, broj_lokacija: int = 3) -> str:
    """Tekst sa podacima koji model dobija u pitanju (samo najrizičnije lokacije)."""
    tabela = proveri_rizike(rizici).head(broj_lokacija)
    redovi = [
        f"{i}. {r.naziv}: rizik {broj_sr(r.rizik)} puta veći od prosečnog ({r.faktori})"
        for i, r in enumerate(tabela.itertuples(), start=1)
    ]
    return f"Prognoza za sutra: {prognoza}.\nNajrizičnije lokacije u tom periodu:\n" + "\n".join(redovi)


def napravi_pitanje(podaci: str) -> str:
    return f"""Ti si asistent Grada Novog Sada za bezbednost saobraćaja.
Na osnovu podataka ispod napiši kratko upozorenje za građane (3 do 5 rečenica),
na srpskom jeziku, latinicom. Koristi samo brojeve iz podataka i ništa ne izmišljaj.

{podaci}"""


# ─── Provera odgovora ───────────────────────────────────────────────────────

_BROJ = re.compile(r"\d+(?:[.,]\d+)?")


def _brojevi(tekst: str) -> set[str]:
    """Svi brojevi iz teksta, svedeni na isti oblik („3,1“ i „3.1“ → „3.1“)."""
    return {b.replace(",", ".") for b in _BROJ.findall(tekst)}


def izmisljeni_brojevi(odgovor: str, podaci: str) -> list[str]:
    """Brojevi iz odgovora kojih NEMA u podacima, tj. koje je model izmislio.

    Prazna lista = model nije izmislio nijedan broj. Ovo je jedna od mera
    za poređenje malih i većih modela.
    """
    dozvoljeni = _brojevi(podaci)
    return sorted(b for b in _brojevi(odgovor) if b not in dozvoljeni)


# ─── Poziv modela ───────────────────────────────────────────────────────────


def _ollama_klijent() -> Any:
    import ollama  # učitava se tek ovde, da testovi rade i bez Ollame

    return ollama.Client()


def isto_ime(a: str, b: str) -> bool:
    """Ollama ime bez oznake ':latest' („hf.co/x/y“ i „hf.co/x/y:latest“ su isti model)."""
    skini = lambda ime: ime[: -len(":latest")] if ime.endswith(":latest") else ime  # noqa: E731
    return skini(a) == skini(b)


def memorija_modela(klijent: Any, model: str) -> float | None:
    """Koliko GB zauzima model dok je učitan (prema `ollama ps`)."""
    for m in klijent.ps().models:
        if isto_ime(m.model, model):
            return m.size / 1024**3
    return None


def isprazni_memoriju(klijent: Any, model: str) -> None:
    """Izbaci model iz memorije, da sledeći model krene od nule."""
    klijent.generate(model=model, prompt="", keep_alive=0)


def isprazni_sve(klijent: Any) -> list[str]:
    """Izbaci iz memorije sve trenutno učitane modele (npr. ostatak ručnog `ollama run`),
    da poređenje bude pošteno: svaki model kreće od nule. Vraća imena izbačenih."""
    imena = [m.model for m in klijent.ps().models]
    for ime in imena:
        isprazni_memoriju(klijent, ime)
    return imena


_KRAJ_RAZMISLJANJA = "</think>"


def odvoji_razmisljanje(tekst: str) -> tuple[str, str]:
    """Neki modeli (npr. Qwen3 GGUF sa Hugging Face-a, bez Ollamine podrške za razmišljanje)
    pišu razmišljanje u sam odgovor i završavaju ga sa </think>. Vraća (razmišljanje, odgovor)."""
    if _KRAJ_RAZMISLJANJA not in tekst:
        return "", tekst
    razmisljanje, _, odgovor = tekst.rpartition(_KRAJ_RAZMISLJANJA)
    return razmisljanje.replace("<think>", "").strip(), odgovor.strip()


@dataclass
class Pisanje:
    """Jedno pisanje upozorenja. Iteracija daje tekst token po token;
    posle poslednjeg tokena popunjeni su `tekst`, `razmisljanje` i `merenja`."""

    model: str
    pitanje: str
    podaci: str
    think: bool
    klijent: Any
    oslobodi_memoriju: bool = True
    tekst: str = ""
    razmisljanje: str = ""
    # True ako je model razmišljanje napisao u sam odgovor (vidi odvoji_razmisljanje)
    razmisljanje_u_odgovoru: bool = False
    merenja: Merenja | None = None
    _delovi_teksta: list[str] = field(default_factory=list, repr=False)

    def __iter__(self) -> Iterator[str]:
        pocetak = time.perf_counter()
        delovi = self.klijent.chat(
            model=self.model,
            messages=[{"role": "user", "content": self.pitanje}],
            think=self.think,
            stream=True,
            options={
                "temperature": TEMPERATURA,
                # Gornja granica dužine odgovora, da se model ne zaglavi u petlji.
                "num_predict": MAKS_TOKENA_RAZMISLJANJE if self.think else MAKS_TOKENA,
            },
        )
        poslednji = None
        razmisljanje: list[str] = []
        for deo in delovi:
            if getattr(deo.message, "thinking", None):
                razmisljanje.append(deo.message.thinking)
            if deo.message.content:
                self._delovi_teksta.append(deo.message.content)
                yield deo.message.content
            if deo.done:
                poslednji = deo  # poslednji deo nosi merenja
        ukupno = time.perf_counter() - pocetak

        procurelo, self.tekst = odvoji_razmisljanje("".join(self._delovi_teksta))
        self.razmisljanje = "".join(razmisljanje) + procurelo
        self.razmisljanje_u_odgovoru = bool(procurelo)
        if poslednji is None:
            raise RuntimeError(f"Model {self.model} nije završio odgovor")
        tokeni_odgovor = poslednji.eval_count or 0
        self.merenja = Merenja(
            model=self.model,
            ucitavanje_s=(poslednji.load_duration or 0) / NS,
            tokeni_pitanje=poslednji.prompt_eval_count or 0,
            tokeni_odgovor=tokeni_odgovor,
            brzina_tps=tokeni_odgovor / ((poslednji.eval_duration or 1) / NS),
            ukupno_s=ukupno,
            ram_gb=memorija_modela(self.klijent, self.model),
            prekinuto=poslednji.done_reason == "length",
        )
        if self.oslobodi_memoriju:
            isprazni_memoriju(self.klijent, self.model)

    @property
    def izmisljeno(self) -> list[str]:
        """Brojevi iz odgovora kojih nema u podacima (popunjeno posle pisanja)."""
        return izmisljeni_brojevi(self.tekst, self.podaci)


def napisi_upozorenje(
    model: str,
    rizici: pd.DataFrame,
    prognoza: str,
    *,
    think: bool = False,
    klijent: Any = None,
    oslobodi_memoriju: bool = True,
) -> Pisanje:
    """Pravi pisanje upozorenja; tekst se dobija iteracijom (token po token).

    `klijent` je Ollama klijent; u testovima se šalje lažni.
    `oslobodi_memoriju=False` ostavlja model u memoriji (brže sledeće pisanje).
    """
    podaci = opisi_podatke(rizici, prognoza)
    return Pisanje(
        model=model,
        pitanje=napravi_pitanje(podaci),
        podaci=podaci,
        think=think,
        klijent=klijent if klijent is not None else _ollama_klijent(),
        oslobodi_memoriju=oslobodi_memoriju,
    )
