# Rizik od saobraćajnih nezgoda u Novom Sadu (demo)

Mali demo projekat koji pokazuje kako lokalni jezički modeli (LLM) različitih veličina
pišu upozorenja i izveštaje o riziku od saobraćajnih nezgoda.

> **Napomena:** podaci o nezgodama u ovom projektu su **izmišljeni (sintetički)**.
> Mapa ulica (OpenStreetMap) i vremenski podaci (Open-Meteo) su pravi.

## Delovi sistema

| Deo | Alat | Status |
|---|---|---|
| Poređenje lokalnih modela | Ollama + Qwen3 (1.7b, 4b instruct) + Llama 3.2 3B (Hugging Face) | ✅ `llm/test_modela.py` |
| Izmišljeni podaci o nezgodama | Python, pandas, OpenStreetMap, Open-Meteo | ✅ `podaci/napravi_podatke.py` |
| Model rizika | LightGBM + SHAP | ✅ `model/treniraj.py`, `model/predvidi.py` |
| Mapa i aplikacija | Streamlit + folium | ⏳ |
| Pitanje glasom | faster-whisper (small) + Qwen3 1.7B | ✅ `audio/pitaj_glasom.py` |
| Prepoznavanje vozila i rastojanje | Ultralytics YOLO26 nano | ✅ `vid/proba_slika.py`, `vid/rastojanje.py` |

## Priprema (jednom)

1. Instalirati [Ollamu](https://ollama.com) i preuzeti modele:

   ```powershell
   ollama pull qwen3:1.7b
   ollama pull qwen3:4b-instruct-2507-q4_K_M
   ollama pull hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M
   ```

   Llama 3.2 3B se preuzima direktno sa Hugging Face-a (GGUF, 4 bita, ≈ 2 GB).

   Ne koristiti `qwen3:4b`: pod tim imenom Ollama daje model koji uvek razmišlja
   (ne može se isključiti), pa na procesoru odgovara veoma sporo.

   Ne koristimo ni `qwen3:8b` (≈ 5,5 GB): na laptopu sa 8 GB RAM-a ne staje
   u memoriju pored Windows-a i ostalih programa.

2. Napraviti virtuelno okruženje i instalirati biblioteke:

   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

## Pokretanje poređenja modela

```powershell
.venv\Scripts\python llm\test_modela.py
```

Opcije:

- `--think` uključuje režim razmišljanja (sporije, ali pažljivije); radi samo
  sa `qwen3:1.7b`, jer 4b instruct nema razmišljanje
- `--modeli qwen3:1.7b` bira koje modele pokrenuti

Za svaki model skripta ispisuje odgovor i meri:

- **učitavanje**: koliko traje učitavanje težina u memoriju,
- **tokeni**: koliko tokena ima pitanje, a koliko odgovor,
- **brzina**: koliko tokena u sekundi računar generiše,
- **memorija**: koliko memorije model zauzima dok je učitan.

## Pravljenje podataka

```powershell
.\.venv\Scripts\python.exe -m podaci.napravi_podatke
```

Prvi put preuzima ulice, semafore i škole iz OpenStreetMap-a i vreme po satu
sa Open-Meteo (za 2024. i 2025.) i čuva ih u `data/`. Posle toga radi bez interneta.
Isto seme daje iste podatke na svakom računaru.

| Fajl u `data/` | Šta je |
|---|---|
| `lokacije.csv` | 26 pravih raskrsnica sa osobinama (klasa puta, trake, ograničenje, semafor, škola) |
| `vreme.csv` | pravo vreme po satu i vrsta vremena: `suvo`, `kisa`, `magla`, `poledica` |
| `nezgode.csv` | **izmišljene** nezgode (≈ 1.000 godišnje) |
| `istina_lokacije.csv` | izmišljeni rizik svake lokacije, samo za proveru modela |

Nezgode nastaju iz formule u `podaci/formula.py`: rizik mesta × saobraćaj u tom
satu × vreme × mrak, uz dva skrivena efekta (škola u vreme dolaska i odlaska
đaka, noćni izlasci petkom i subotom). Pošto znamo formulu, možemo proveriti
šta je model rizika otkrio.

## Model rizika

```powershell
.\.venv\Scripts\python.exe -m model.treniraj
```

Uči LightGBM (Poasonov cilj: broji se koliko nezgoda) na tabeli lokacija × sat
i čuva ga u `data/model_rizika.txt` (ne ide na GitHub, svako ga napravi sam, za
oko 15 sekundi). Model vidi samo ono što bi grad stvarno znao: raskrsnicu i njene
osobine, sat, dan, mesec, mrak i vreme. Formulu i `istina_lokacije.csv` ne vidi.

Korišćenje (format je dogovoren sa aplikacijom i LLM-om):

```python
from model.predvidi import predvidi_rizik
rizici = predvidi_rizik(sat=8, dan=0, vreme="kisa")  # dan 0 = ponedeljak
```

`rizik` kaže koliko je puta očekivani broj nezgoda veći od proseka, a `faktori`
rečima (bez brojeva) opisuju šta najviše povećava rizik. Faktori dolaze iz SHAP
vrednosti koje LightGBM sam računa (`pred_contrib=True`).

Skripta na kraju proverava model: uči na 2024. i meri na 2025, i upoređuje šta je
model otkrio sa izmišljenom formulom. Jake efekte (vreme, mesto) nalazi dobro, a
slabe skrivene (škola, noćni izlazak) ne vidi, jer je nezgoda premalo (≈ 1.000 godišnje).

## Prepoznavanje vozila (YOLO)

U folder `vid/` stavite fotografiju ulice kao `slika.jpg` (slike i snimci nisu na GitHub-u),
pa iz foldera projekta:

```powershell
.\.venv\Scripts\python vid\proba_slika.py   # koliko vozila i pešaka, vid\slika_okviri.jpg
.\.venv\Scripts\python vid\rastojanje.py    # najbliži parovi vozila, vid\rastojanje.jpg
```

Model `yolo26n.pt` (≈ 5 MB) se sam preuzme pri prvom pokretanju. Rastojanje je u pikselima,
ne u metrima: kamera gleda koso, pa ista razdaljina u pikselima u daljini znači više metara.

## Testovi

Testovi rade bez Ollame (koriste lažni klijent iz `tests/lazni_ollama.py`):

```powershell
.venv\Scripts\python -m pytest
```

Za rad sa Claude Code-om: uputstvo za projekat je u `CLAUDE.md`, a postupci
(poređenje modela, LLM pisac, format rizika, česti problemi) u `.claude/skills/`.
