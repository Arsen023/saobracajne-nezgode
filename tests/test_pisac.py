"""Testovi za llm/pisac.py. Rade bez Ollame (lažni klijent iz lazni_ollama.py)."""

from pathlib import Path

import pandas as pd
import pytest

from llm.pisac import (
    KOLONE_RIZIKA,
    MAKS_TOKENA,
    MAKS_TOKENA_RAZMISLJANJE,
    MODELI,
    broj_sr,
    isprazni_sve,
    isto_ime,
    odvoji_razmisljanje,
    izmisljeni_brojevi,
    napisi_upozorenje,
    opisi_podatke,
    proveri_rizike,
)
from tests.lazni_ollama import LazniOllama

PRIMER = Path(__file__).resolve().parent.parent / "app" / "primer_rizika.csv"
PROGNOZA = "kiša od 6 do 10 h, ukupno 12 mm"


def rizici():
    return pd.read_csv(PRIMER)


# ─── Dogovoreni format ──────────────────────────────────────────────────────


def test_primer_ima_dogovorene_kolone():
    assert list(rizici().columns) == KOLONE_RIZIKA


def test_fali_kolona_greska():
    with pytest.raises(ValueError, match="faktori"):
        proveri_rizike(rizici().drop(columns=["faktori"]))


def test_prazna_tabela_greska():
    with pytest.raises(ValueError, match="prazna"):
        proveri_rizike(rizici().iloc[0:0])


@pytest.mark.parametrize("los_rizik", ["abc", -1])
def test_rizik_mora_biti_broj_veci_ili_jednak_nuli(los_rizik):
    t = rizici().astype({"rizik": object})
    t.loc[0, "rizik"] = los_rizik
    with pytest.raises(ValueError, match="rizik"):
        proveri_rizike(t)


def test_sortira_od_najrizicnije():
    izmesano = rizici().iloc[[2, 0, 1]]
    assert list(proveri_rizike(izmesano)["lokacija_id"]) == [1, 2, 3]


# ─── Podaci u pitanju ───────────────────────────────────────────────────────


def test_broj_sa_zarezom():
    assert broj_sr(3.1) == "3,1"
    assert broj_sr(2) == "2,0"


def test_podaci_imaju_prognozu_i_lokacije_sa_rizikom():
    podaci = opisi_podatke(rizici(), PROGNOZA)
    assert "Prognoza za sutra: kiša od 6 do 10 h, ukupno 12 mm." in podaci
    assert "1. Bulevar oslobođenja i Futoška: rizik 3,1 puta veći od prosečnog (kiša, jutarnji špic)" in podaci
    assert "3. Temerinska i Kać put: rizik 2,0 puta" in podaci


def test_podaci_samo_najrizicnije_lokacije():
    podaci = opisi_podatke(rizici(), PROGNOZA, broj_lokacija=1)
    assert "Futoška" in podaci
    assert "Balzakova" not in podaci


# ─── Izmišljeni brojevi ─────────────────────────────────────────────────────


def test_tacan_odgovor_nema_izmisljenih_brojeva():
    podaci = opisi_podatke(rizici(), PROGNOZA)
    odgovor = "Sutra pada kiša od 6 do 10 h (12 mm). Na Futoškoj je rizik 3,1 puta veći, a na Kać putu 2.0 puta."
    assert izmisljeni_brojevi(odgovor, podaci) == []


def test_izmisljen_broj_se_prijavljuje():
    podaci = opisi_podatke(rizici(), PROGNOZA)
    odgovor = "Rizik je 4,5 puta veći, a kiša pada do 11 h."
    assert izmisljeni_brojevi(odgovor, podaci) == ["11", "4.5"]


# ─── Pisanje upozorenja ─────────────────────────────────────────────────────


def test_tekst_stize_token_po_token_i_merenja_na_kraju():
    klijent = LazniOllama(["Sutra ", "pada ", "kiša."])
    pisanje = napisi_upozorenje(MODELI[0], rizici(), PROGNOZA, klijent=klijent)

    assert list(pisanje) == ["Sutra ", "pada ", "kiša."]
    assert pisanje.tekst == "Sutra pada kiša."
    m = pisanje.merenja
    assert m.model == MODELI[0]
    assert m.ucitavanje_s == pytest.approx(1.5)
    assert m.tokeni_pitanje == 120
    assert m.tokeni_odgovor == 40
    assert m.brzina_tps == pytest.approx(20.0)
    assert m.ram_gb == pytest.approx(2.0)
    assert m.prekinuto is False
    assert m.ukupno_s >= 0


def test_pitanje_sadrzi_podatke_i_pravilo_bez_izmisljanja():
    klijent = LazniOllama(["ok"])
    list(napisi_upozorenje(MODELI[0], rizici(), PROGNOZA, klijent=klijent))
    poziv = klijent.chat_pozivi[0]
    pitanje = poziv["messages"][0]["content"]
    assert "ništa ne izmišljaj" in pitanje
    assert "Bulevar oslobođenja i Futoška" in pitanje
    assert poziv["stream"] is True
    assert poziv["think"] is False
    assert poziv["options"]["num_predict"] == MAKS_TOKENA


def test_razmisljanje_vise_tokena_i_ne_ulazi_u_tekst():
    klijent = LazniOllama(["Odgovor."], razmisljanje=["Hmm, ", "kiša..."])
    pisanje = napisi_upozorenje(MODELI[0], rizici(), PROGNOZA, think=True, klijent=klijent)
    assert list(pisanje) == ["Odgovor."]
    assert pisanje.razmisljanje == "Hmm, kiša..."
    assert klijent.chat_pozivi[0]["options"]["num_predict"] == MAKS_TOKENA_RAZMISLJANJE


def test_prekinut_odgovor_se_oznacava():
    klijent = LazniOllama(["Sutra..."], done_reason="length")
    pisanje = napisi_upozorenje(MODELI[0], rizici(), PROGNOZA, klijent=klijent)
    list(pisanje)
    assert pisanje.merenja.prekinuto is True


def test_model_se_izbacuje_iz_memorije_posle_pisanja():
    klijent = LazniOllama(["ok"])
    list(napisi_upozorenje(MODELI[0], rizici(), PROGNOZA, klijent=klijent))
    assert klijent.generate_pozivi == [{"model": MODELI[0], "prompt": "", "keep_alive": 0}]


def test_model_ostaje_u_memoriji_kad_se_trazi():
    klijent = LazniOllama(["ok"])
    list(napisi_upozorenje(MODELI[0], rizici(), PROGNOZA, klijent=klijent, oslobodi_memoriju=False))
    assert klijent.generate_pozivi == []


def test_nepoznata_memorija_je_none():
    klijent = LazniOllama(["ok"], ram_gb=None)
    pisanje = napisi_upozorenje(MODELI[0], rizici(), PROGNOZA, klijent=klijent)
    list(pisanje)
    assert pisanje.merenja.ram_gb is None


def test_izmisljeno_posle_pisanja():
    klijent = LazniOllama(["Rizik je ", "5,5 puta veći."])
    pisanje = napisi_upozorenje(MODELI[0], rizici(), PROGNOZA, klijent=klijent)
    list(pisanje)
    assert pisanje.izmisljeno == ["5.5"]


def test_modeli_bez_8b():
    assert "qwen3:8b" not in MODELI
    assert "qwen3:4b" not in MODELI  # uvek razmišlja; koristi se instruct varijanta


def test_isto_ime_bez_latest():
    assert isto_ime("hf.co/ggml-org/Qwen3-1.7B-GGUF:latest", "hf.co/ggml-org/Qwen3-1.7B-GGUF")
    assert isto_ime("qwen3:1.7b", "qwen3:1.7b")
    assert not isto_ime("qwen3:1.7b", "qwen3:4b-instruct-2507-q4_K_M")


def test_memorija_za_model_sa_hugging_face():
    ime = "hf.co/ggml-org/Qwen3-1.7B-GGUF"
    klijent = LazniOllama(["ok"], model=ime + ":latest", ram_gb=1.5)
    pisanje = napisi_upozorenje(ime, rizici(), PROGNOZA, klijent=klijent)
    list(pisanje)
    assert pisanje.merenja.ram_gb == pytest.approx(1.5)


def test_odvoji_razmisljanje_koje_je_procurelo():
    razm, odg = odvoji_razmisljanje("Okay, the user wants 3-5 sentences.\n</think>\n\nSutra pada kiša.")
    assert razm == "Okay, the user wants 3-5 sentences."
    assert odg == "Sutra pada kiša."
    assert odvoji_razmisljanje("Sutra pada kiša.") == ("", "Sutra pada kiša.")


def test_procurelo_razmisljanje_ne_ulazi_u_tekst_ni_u_izmisljene_brojeve():
    klijent = LazniOllama(["Keep it to 3-5 sentences.", "</think>", "\n\nRizik je 3,1 puta veći."])
    pisanje = napisi_upozorenje(MODELI[0], rizici(), PROGNOZA, klijent=klijent)
    list(pisanje)
    assert pisanje.tekst == "Rizik je 3,1 puta veći."
    assert pisanje.razmisljanje_u_odgovoru is True
    assert "3-5" in pisanje.razmisljanje
    assert pisanje.izmisljeno == []


def test_isprazni_sve_izbacuje_ucitane_modele():
    klijent = LazniOllama(["ok"], model="hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M")
    assert isprazni_sve(klijent) == ["hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M"]
    assert klijent.generate_pozivi[0]["keep_alive"] == 0
