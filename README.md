# Rizik od saobraćajnih nezgoda u Novom Sadu (demo)

Mali demo projekat koji pokazuje kako lokalni jezički modeli (LLM) različitih veličina
pišu upozorenja i izveštaje o riziku od saobraćajnih nezgoda.

> **Napomena:** podaci o nezgodama u ovom projektu su **izmišljeni (sintetički)**.
> Mapa ulica (OpenStreetMap) i vremenski podaci (Open-Meteo) su pravi.

## Delovi sistema

| Deo | Alat | Status |
|---|---|---|
| Poređenje lokalnih modela | Ollama + Qwen3 (1.7b, 4b instruct) + Llama 3.2 3B (Hugging Face) | ✅ `llm/test_modela.py` |
| Izmišljeni podaci o nezgodama | Python, pandas | ⏳ |
| Model rizika | LightGBM + SHAP | ⏳ |
| Mapa i aplikacija | Streamlit + folium | ⏳ |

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

## Testovi

Testovi rade bez Ollame (koriste lažni klijent iz `tests/lazni_ollama.py`):

```powershell
.venv\Scripts\python -m pytest
```

Za rad sa Claude Code-om: uputstvo za projekat je u `CLAUDE.md`, a postupci
(poređenje modela, LLM pisac, format rizika, česti problemi) u `.claude/skills/`.
