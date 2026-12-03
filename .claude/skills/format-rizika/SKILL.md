---
name: format-rizika
description: Dogovoreni format tabele rizika (lokacija_id, naziv, lat, lon, rizik, faktori) između Lukinog modela rizika (predvidi_rizik) i Sarine aplikacije/LLM-a, primer app/primer_rizika.csv i spajanje delova. Koristi kad se dira format, primer ili kad aplikacija prelazi sa primera na pravi model.
---

# Format rizika (veza Luka ↔ Sara)

## Format
| kolona | tip | primer |
|---|---|---|
| `lokacija_id` | broj | `1` |
| `naziv` | tekst | `Bulevar oslobođenja i Futoška` |
| `lat`, `lon` | broj | `45.2551`, `19.8335` |
| `rizik` | broj ≥ 0, koliko puta veći od proseka | `3.1` |
| `faktori` | tekst, zarezom odvojeni | `kiša, jutarnji špic` |

Izvor istine: `PODELA_RADA.md` i `KOLONE_RIZIKA` u `llm/pisac.py`. Provera: `proveri_rizike()` (baca `ValueError` ako fali kolona, tabela je prazna ili rizik nije broj ≥ 0; vraća tabelu sortiranu od najrizičnije lokacije).

## Pravila
1. Format se **ne menja** bez dogovora Sare i Luke (javiti pre izmene).
2. Ako se menja: istovremeno `PODELA_RADA.md`, `KOLONE_RIZIKA`, `app/primer_rizika.csv` i test `test_primer_ima_dogovorene_kolone`.
3. Brojevi u `faktori` se ne pišu (npr. „kiša 12 mm“ ide u prognozu, ne u faktore), da provera izmišljenih brojeva ostane jasna.

## Prelazak sa primera na pravi model
1. Kad postoji `model/predvidi.py`: u aplikaciji zameni `pd.read_csv("app/primer_rizika.csv")` sa `predvidi_rizik(sat, dan, vreme)`.
2. Rezultat uvek pusti kroz `proveri_rizike()` pre prikaza i pre slanja LLM-u.
3. Dodaj test koji proverava da `predvidi_rizik()` vraća dogovorene kolone (ako model nije spreman, test preskoči sa `pytest.importorskip`).
