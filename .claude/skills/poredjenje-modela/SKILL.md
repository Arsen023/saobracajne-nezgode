---
name: poredjenje-modela
description: Pokretanje i tumačenje poređenja lokalnih LLM-ova (qwen3 1.7b i 4b instruct) preko llm/test_modela.py – brzina, tokeni, memorija, izmišljeni brojevi, kvalitet teksta. Koristi kad treba uporediti modele, dodati novi model u poređenje ili pripremiti rezultate za prezentaciju.
---

# Poređenje lokalnih modela

## Pre pokretanja
1. Ollama radi: `curl.exe http://localhost:11434` → `Ollama is running`.
2. Modeli su preuzeti: `ollama list` mora da sadrži sve iz `MODELI` u `llm/pisac.py`.
3. Zatvoriti teške programe (Chrome sa mnogo kartica): laptop ima 8 GB RAM-a.

## Pokretanje
```powershell
.\.venv\Scripts\python.exe llm\test_modela.py              # svi modeli, bez razmišljanja
.\.venv\Scripts\python.exe llm\test_modela.py --think      # razmišljanje (samo 1.7b ga ima)
.\.venv\Scripts\python.exe llm\test_modela.py --modeli qwen3:1.7b
```
Ne prekidati sa Ctrl+C dok model „ćuti“: prvo učitavanje može trajati i minut (`KeyboardInterrupt` u ispisu znači da je korisnik prekinuo, nije greška u kodu).

## Šta se meri (tabela „POD HAUBOM“)
| Kolona | Značenje | Šta očekujemo |
|---|---|---|
| učitavanje | težine sa diska u RAM (`load_duration`) | veći model → duže |
| tok. pitanje / odgovor | broj tokena ulaza/izlaza | slično za sve modele |
| brzina | tokeni u sekundi (`eval_count / eval_duration`) | veći model → sporiji |
| memorija | `ollama ps` dok je model učitan | ≈ parametri × 4 bita ÷ 8 + kontekst |
| izmišljeno | brojevi iz odgovora kojih nema u podacima | cilj je 0 |

## Kako oceniti tekst (ručno, za prezentaciju)
Za svaki model zabeleži:
1. Da li su **svi brojevi tačni** (kolona „izmišljeno“ + pogled).
2. Da li je uz svaku lokaciju **tačan razlog** (npr. „brzina“ važi samo za Temerinsku – greška je ako ga model pripiše svim lokacijama).
3. **Gramatika** srpskog (mali modeli češće greše).
4. Da li je poštovana dužina (3–5 rečenica) i da li je odgovor presečen (`[prekinuto…]`).

Pokreni bar 3 puta po modelu (temperatura 0.3 daje malo drugačiji tekst) i navedi tipičan rezultat, ne najbolji.

## Dodavanje modela
1. `ollama pull <ime>`; proveri da staje u memoriju (`ollama ps` posle probe).
2. Dodaj ime u `MODELI` u `llm/pisac.py` i u `README.md` (spisak modela).
3. Ako model uvek razmišlja (npr. `qwen3:4b`), traži „instruct“ varijantu ili ga pokreći samo sa `--think`.
4. `.\.venv\Scripts\python.exe -m pytest` (test `test_modeli_bez_8b` čuva da se ne vrate 8B i `qwen3:4b`).

## Pravila poštenog poređenja
Isto pitanje, ista `temperature`, isti `num_predict`, isti `think` za sve modele; memorija se oslobađa posle svakog modela. Ne menjaj ovo samo za jedan model.
