---
name: pokretanje-i-problemi
description: Priprema okruženja (Python venv, requirements, Ollama, modeli) i rešavanje čestih problema na Windows-u – pogrešan folder, .venv ne postoji, ExecutionPolicy, KeyboardInterrupt, spor ili prevelik model, Ollama ne radi, demo bez interneta. Koristi kad nešto ne radi pri pokretanju.
---

# Pokretanje i česti problemi (Windows + PowerShell)

## Priprema (jednom)
```powershell
cd C:\Users\KORISNIK\Desktop\Saobracajne-nezgode\saobracajne-nezgode   # koren repoa (tu je .git)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen3:1.7b
ollama pull qwen3:4b-instruct-2507-q4_K_M
.\.venv\Scripts\python.exe -m pytest
```

## Problemi
| Simptom | Uzrok | Rešenje |
|---|---|---|
| `The module '.venv' could not be loaded` | nedostaje `.\` ili `.venv` ne postoji | `.\.venv\Scripts\python.exe ...`; ako fali, `python -m venv .venv` |
| `No such file or directory: 'requirements.txt'` / `not a git repository` | pogrešan folder (jedan iznad repoa) | `cd` u folder gde je `.git` (`git status` mora da radi) |
| `Activate.ps1 cannot be loaded` | ExecutionPolicy | `Set-ExecutionPolicy -Scope Process RemoteSigned` ili ne aktiviraj, pozivaj `.\.venv\Scripts\python.exe` direktno |
| `KeyboardInterrupt` | korisnik pritisnuo Ctrl+C | nije greška; sačekati učitavanje modela |
| model dugo „ćuti“ pa računar koči | model ne staje u RAM | `ollama ps`; koristiti manji model; ne 8B na 8 GB |
| `ConnectionError` / 11434 | Ollama ne radi | pokreni Ollamu (ikonica lame), `curl.exe http://localhost:11434` |
| `model ... not found` | model nije preuzet | `ollama pull <ime>` |
| U meniju `ollama` piše „no matches“ | kucano u meni umesto u terminal | Esc, pa `ollama pull <ime>` kao komanda |

## Demo bez interneta (za prezentaciju)
1. Dan ranije: `ollama list` (svi modeli tu), pokrenuti aplikaciju jednom.
2. Pre demo-a: jednom pokrenuti svaki model (da se fajlovi zagreju u kešu diska).
3. Isključiti Wi-Fi, pa generisati upozorenje: dokaz da sve radi lokalno.
4. Mapa (folium) koristi OSM pločice sa interneta: bez interneta mapa ostaje prazna, a krugovi rizika se i dalje vide. Ako mentor želi i podlogu bez interneta, unapred sačuvati sliku ili pločice.
