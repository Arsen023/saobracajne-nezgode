# Podela rada

Cilj: mali demo koji pokazuje mapu rizika od nezgoda u Novom Sadu i lokalne
LLM-ove različitih veličina koji pišu upozorenja za građane.

Radimo paralelno, svako u **svojim folderima**, da ne bude konflikata na GitHub-u.
Na kraju spajamo delove preko dogovorenog formata podataka (vidi dole).

| | Luka | Sara |
|---|---|---|
| Deo sistema | podaci i model rizika | aplikacija i LLM |
| Folderi | `podaci/`, `model/`, `data/` | `app/`, `llm/` |

---

## Sara: aplikacija i LLM

### 0. Priprema
1. Klonirati repo:
   ```powershell
   git clone https://github.com/Arsen023/saobracajne-nezgode.git
   ```
2. U folderu projekta napraviti okruženje i instalirati biblioteke:
   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
3. Instalirati [Ollamu](https://ollama.com) i preuzeti modele (spisak je u `README.md`).
4. Proveriti da sve radi:
   ```powershell
   .venv\Scripts\python llm\test_modela.py
   ```

### 1. LLM kao funkcija (`llm/pisac.py`)
Iz `llm/test_modela.py` izdvojiti poziv modela u funkciju koju aplikacija može da koristi:

```python
def napisi_upozorenje(model: str, rizici: pandas.DataFrame, prognoza: str):
    """Vraća tekst upozorenja (token po token) i na kraju merenja:
    učitavanje, tokeni, brzina, memorija."""
```

`test_modela.py` posle toga samo poziva ovu funkciju za oba modela.

Koristimo samo `qwen3:1.7b` i `qwen3:4b-instruct-2507-q4_K_M`. Model 8B ne staje
u 8 GB RAM-a, pa ga izbacujemo iz projekta.

### 2. Streamlit aplikacija (`app/app.py`)
Tri kartice (`st.tabs`):

1. **Mapa rizika**: mapa Novog Sada (folium + streamlit-folium), centar
   otprilike `45.2671, 19.8335`. Klizači za sat i dan u nedelji i izbor vremena
   (suvo / kiša / magla / poledica). Na mapi krugovi po lokacijama: što je rizik
   veći, krug je veći i crveniji.
2. **AI upozorenje**: izbor modela (1.7B / 4B), dugme „Napiši upozorenje”,
   tekst se pojavljuje token po token.
3. **Pod haubom**: merenja poslednjeg poziva (učitavanje, tokeni, brzina,
   memorija) i tabela svih dosadašnjih poziva, da se modeli mogu porediti.

Dok model rizika ne bude gotov, aplikacija čita **primer** podataka iz
`app/primer_rizika.csv` (format je ispod).

Nove biblioteke: `streamlit`, `folium`, `streamlit-folium` (dodati u `requirements.txt`).

---

## Luka: podaci i model rizika

### 1. Podaci (`podaci/napravi_podatke.py`)
- 25 pravih raskrsnica u Novom Sadu (OpenStreetMap) sa osobinama: broj traka,
  semafor, ograničenje brzine, škola u blizini.
- Pravo vreme po satu za 2025. godinu (Open-Meteo).
- **Izmišljene** nezgode po našoj formuli rizika.
- Izlaz: `data/lokacije.csv`, `data/vreme.csv`, `data/nezgode.csv`.

### 2. Model rizika (`model/`)
- `model/treniraj.py`: LightGBM uči iz podataka, SHAP objašnjava faktore.
- `model/predvidi.py`: funkcija koju poziva aplikacija:

```python
def predvidi_rizik(sat: int, dan: int, vreme: str) -> pandas.DataFrame:
    """Rizik za svaku lokaciju, u formatu ispod."""
```

Nove biblioteke: `pandas`, `requests`, `osmnx`, `lightgbm`, `shap`.

---

## Dogovoreni format (veza između delova)

`predvidi_rizik()` vraća tabelu sa ovim kolonama, a `app/primer_rizika.csv`
ima iste kolone:

| kolona | tip | primer |
|---|---|---|
| `lokacija_id` | broj | `1` |
| `naziv` | tekst | `Bulevar oslobođenja i Futoška` |
| `lat` | broj | `45.2551` |
| `lon` | broj | `19.8335` |
| `rizik` | broj (koliko puta veći od proseka) | `3.1` |
| `faktori` | tekst | `kiša, jutarnji špic` |

Primer `app/primer_rizika.csv` (koordinate su približne):

```csv
lokacija_id,naziv,lat,lon,rizik,faktori
1,Bulevar oslobođenja i Futoška,45.2551,19.8335,3.1,"kiša, jutarnji špic"
2,Bulevar cara Lazara i Balzakova,45.2468,19.8432,2.4,"kiša, blizina škole"
3,Temerinska i Kać put,45.2722,19.8524,2.0,"kiša, veća brzina vozila"
```

Ako neko od nas želi da promeni format, prvo javlja drugom.

---

## Pravila za Git

- **Pre rada:** `git pull`
- **Posle rada:** `git add`, `git commit -m "kratak opis"`, `git push`
- Svako menja samo **svoje foldere**. Zajednički fajlovi (`README.md`,
  `requirements.txt`): pre izmene `git pull`, a nove linije dodati na kraj.
- Mali, česti commit-ovi su bolji od jednog ogromnog.

## Na kraju zajedno
1. Aplikacija umesto `primer_rizika.csv` poziva `predvidi_rizik()`.
2. Probni demo uživo, uz isključen internet.
3. Snimci ekrana i merenja za prezentaciju.
