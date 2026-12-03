---
name: llm-pisac
description: Izmene u llm/pisac.py – pitanje (prompt) za model, podaci koje model dobija, provera izmišljenih brojeva, merenja (učitavanje, tokeni, brzina, memorija) i korišćenje napisi_upozorenje() iz aplikacije. Koristi pre svake izmene prompta ili logike pozivanja Ollame.
---

# LLM pisac (`llm/pisac.py`)

## Kako radi
```
predvidi_rizik() ─► proveri_rizike() ─► opisi_podatke() ─► napravi_pitanje() ─► Ollama (stream)
                                                                    │
           Pisanje: tekst token po token ─► merenja + izmisljeno ◄──┘
```
- `opisi_podatke(rizici, prognoza, broj_lokacija=3)`: tačni brojevi za model (rizik sa zarezom, npr. `3,1`).
- `napisi_upozorenje(model, rizici, prognoza, think=False, klijent=None, oslobodi_memoriju=True)` vraća `Pisanje`:
  - `for token in pisanje:` → tekst kako stiže,
  - posle toga: `pisanje.tekst`, `pisanje.razmisljanje`, `pisanje.merenja` (`Merenja`), `pisanje.izmisljeno`.

## Korišćenje u Streamlit-u
```python
pisanje = napisi_upozorenje(model, rizici, prognoza)
st.write_stream(pisanje)          # tekst token po token
st.session_state.pozivi.append(pisanje.merenja)  # za karticu „Pod haubom“
if pisanje.izmisljeno:
    st.warning(f"Izmišljeni brojevi: {', '.join(pisanje.izmisljeno)}")
```

## Pravila za izmene prompta
1. Model dobija **samo podatke iz modela rizika**; nikad ga ne pitaj da sam proceni rizik.
2. U pitanju uvek ostaje „Koristi samo brojeve iz podataka i ništa ne izmišljaj“.
3. Kratko i konkretno: mali modeli lošije prate duga uputstva. Jedna uloga, jedan zadatak, format odgovora (3–5 rečenica, srpski, latinica).
4. Ista izmena važi za **sve** modele (pošteno poređenje).
5. Posle izmene:
   - `.\.venv\Scripts\python.exe -m pytest`
   - `.\.venv\Scripts\python.exe llm\test_modela.py` i uporedi sa prethodnim rezultatom (kolona „izmišljeno“, razlozi po lokaciji).

## Testovi
- Lažni klijent: `tests/lazni_ollama.py` (`LazniOllama(tokeni, razmisljanje=..., done_reason=..., ram_gb=...)`).
- Svaka nova funkcija → test u `tests/test_pisac.py`. Nikad prava Ollama u testovima.

## Česte zamke
- `qwen3:4b` uvek razmišlja → koristi `qwen3:4b-instruct-2507-q4_K_M`.
- Uz `think=True` granica je `MAKS_TOKENA_RAZMISLJANJE` (2000); bez nje `MAKS_TOKENA` (400).
- `done_reason == "length"` → odgovor je presečen (`merenja.prekinuto`).
- `izmisljeni_brojevi` gleda samo brojeve; netačne reči (pogrešan razlog) proverava čovek.
