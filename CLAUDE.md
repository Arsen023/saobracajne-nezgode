# CLAUDE.md – Rizik od saobraćajnih nezgoda u Novom Sadu (demo)

Mali demo za praksu u DunavNET-u (mentor: Srđan Krčo). Tim: Sara Živanović, Luka Arsenov.
Cilj: pokazati da razumemo **lokalne LLM-ove**: kako rade, i po čemu se mali i veći razlikuju
(kvalitet teksta, brzina, memorija). Mapa i model rizika su samo okvir oko toga.

Sve radi **na jednom računaru, bez interneta** (Ollama + open-weight modeli). Nema cloud API-ja
(Gemini, OpenAI, Groq) bez izričitog dogovora sa mentorom.

Podaci o nezgodama su **izmišljeni (sintetički)**. Mapa (OpenStreetMap) i vreme (Open-Meteo) su pravi.

## Komande (Windows + PowerShell, iz korena projekta)

```powershell
python -m venv .venv                                     # jednom
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest                     # testovi (bez Ollame)
.\.venv\Scripts\python.exe llm\test_modela.py            # poređenje modela (treba Ollama)
.\.venv\Scripts\python.exe llm\test_modela.py --modeli qwen3:1.7b
.\.venv\Scripts\python.exe -m podaci.napravi_podatke     # podaci u data/ (prvi put treba internet)
.\.venv\Scripts\python.exe -m model.treniraj             # model rizika u data/model_rizika.txt
ollama list                                              # preuzeti modeli
ollama ps                                                # šta je učitano i koliko memorije
```

Komande koje predlažeš moraju da rade u PowerShell-u (putanje sa `.\`).

## Struktura i vlasništvo

| Folder | Vlasnik | Šta je tu |
|---|---|---|
| `llm/` | Sara | `pisac.py` (LLM piše upozorenje + merenja), `test_modela.py` (poređenje modela) |
| `app/` | Sara | Streamlit aplikacija (`app.py`, u izradi), `primer_rizika.csv` |
| `audio/` | Sara | Whisper (govor u tekst) + odgovor lokalnog LLM-a; lični snimci nisu u git-u |
| `vid/` | Sara | YOLO: vozila na slici, rastojanje između vozila; slike i snimci nisu u git-u |
| `podaci/`, `data/` | Luka | izmišljene nezgode, raskrsnice (OSM), vreme (Open-Meteo) |
| `model/` | Luka | LightGBM + SHAP, `predvidi_rizik()` |
| `tests/` | oboje | pytest; `lazni_ollama.py` je lažni Ollama klijent |

Detaljna podela: `PODELA_RADA.md`. Ne menjaj tuđe foldere bez dogovora.

## Dogovoreni format (veza model rizika → aplikacija/LLM)

`predvidi_rizik(sat, dan, vreme)` i `app/primer_rizika.csv` imaju kolone:
`lokacija_id, naziv, lat, lon, rizik, faktori`
(`rizik` = koliko puta veći od proseka). Proverava ga `llm.pisac.proveri_rizike`.
Format se menja samo uz dogovor Sare i Luke.

## Pravila koja se ne krše

1. **Brojeve računa model rizika, LLM ih samo opisuje.** LLM dobija tačne podatke u pitanju
   (`opisi_podatke`) i ne sme da izmišlja brojeve. `izmisljeni_brojevi()` to proverava; ta mera
   se prikazuje u poređenju modela.
2. **Modeli:** `qwen3:1.7b`, `hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M` (sa Hugging Face-a)
   i `qwen3:4b-instruct-2507-q4_K_M` (lista `MODELI` u `llm/pisac.py`).
   Ne `qwen3:4b` (uvek razmišlja, presporo na procesoru), ne `qwen3:8b` (ne staje u 8 GB RAM-a).
3. **Poređenje mora biti pošteno:** isto pitanje, ista `temperature` (0.3), isti `num_predict`
   i isti režim razmišljanja (`think`) za sve modele. Posle svakog modela memorija se oslobađa
   (`keep_alive=0`), da sledeći krene od nule; pre poređenja se izbacuju i svi već učitani
   modeli (`isprazni_sve`). Qwen3 GGUF sa Hugging Face-a piše razmišljanje u odgovor
   (`</think>`); `odvoji_razmisljanje` ga izdvaja.
4. **Testovi nikad ne zovu pravu Ollamu.** Koristi `tests/lazni_ollama.py`.
5. Tekst za korisnika: srpski, latinica, ekavica. Imena u kodu na srpskom bez dijakritika.
6. Bez novih paketa bez razloga; novi paket ide na **kraj** `requirements.txt`.

## Stil koda

- Python 3.12, type hints, male funkcije, docstring na srpskom.
- `ollama` se uvozi tek kad zatreba (`_ollama_klijent`), da testovi rade i bez nje.
- Vremena iz Ollame su u nanosekundama (`NS = 1e9`).

## Testovi

- `pytest` iz korena projekta (`pytest.ini` podešava putanje).
- Svaka nova funkcija u `llm/` i `app/` (osim samog Streamlit ekrana) dobija test.
- Pre nego što kažeš da je gotovo: `.\.venv\Scripts\python.exe -m pytest` mora da prođe.
- CI (`.github/workflows/ci.yml`) na GitHub-u pokreće iste testove posle svakog push-a i PR-a.

## Git (iz PODELA_RADA.md)

- Pre rada `git pull`; posle rada `git add <fajlovi>`, `git commit -m "kratak opis"`, `git push`.
- Mali, česti commit-ovi. Ne commit-uj `.venv/`, `__pycache__/`, `data/*.csv`.

## Skillovi (`.claude/skills/`)

- `poredjenje-modela`: pokretanje i tumačenje poređenja (za prezentaciju)
- `llm-pisac`: izmene pitanja/promptova i `llm/pisac.py`
- `format-rizika`: rad sa dogovorenim formatom i spajanje sa modelom rizika
- `pokretanje-i-problemi`: priprema okruženja i česte greške na Windows-u
